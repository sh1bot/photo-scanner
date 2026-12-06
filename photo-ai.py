#!/usr/bin/env python3
"""photo-ai.py — AI enrichment stage for canonical photo sidecars.

Fills the `ai` section the scanner reserves: per-term coverage, centrality,
confidence and derived role, plus a caption. Writes one JSONL line per
photo, to be merged by the scanner (which regenerates `search_text`):

  python3 photo-ai.py /path/to/photos --out ai-results.jsonl
  python3 photo-scan.py /path/to/photos --merge-ai ai-results.jsonl

By design it runs only on group KEEPERS (variant members inherit the
keeper's tags — a resized copy shows the same scene, and tagging it again
wastes GPU and can only disagree). Use --all to tag every photo.

How a term gets its numbers (the clouds rule, made concrete):
  - the detector returns boxes per vocabulary term;
  - coverage   = box area / frame area (largest box for the term);
  - centrality = 1 - distance of the box centre from the frame centre,
                 normalised so 1.0 is dead-centre, 0.0 is a corner;
  - role       = "subject"     if coverage >= 0.35, or
                                 coverage >= 0.15 and centrality >= 0.70
                 "prominent"   if coverage >= 0.08
                 "incidental"  otherwise.
  Raw coverage/centrality/confidence are stored in the sidecar, so the
  role thresholds can be retuned later without re-running any model.

Backends (--detector):
  grounding-dino  (default) IDEA-Research/grounding-dino-base, open-vocab
                  detection against --vocab terms; caption from
                  Salesforce/blip-image-captioning-base. Runs in BF16 on
                  CUDA (fits the 24GB 3090 with room to spare), FP32 on CPU.
                  Requires: pip install torch transformers
  stub          deterministic fake detector/captioner, for testing the
                  pipeline end-to-end without any model download. The stub
                  pretends "clouds" fills the top 55% of the frame and
                  "wires" is a thin strip — it exists only to exercise the
                  plumbing (keeper filtering, role math, JSONL, merge).

Vocabulary: the default list covers the user's library (clouds, sky,
trees, water, buildings, people, wires, ...). Override with --vocab
terms.txt (one term per line) or --terms "clouds, trees, ..." — the
vocabulary is a tuning knob, and re-running with a new one only redoes
this stage (the scanner's --merge-ai overwrites the ai section).

Incremental: photos whose sidecar already has ai.model == this run's
model id are skipped unless --force.

Resumable: the output file is the resume state. Unless --force, an
existing --out is read back at startup: photos already recorded under
this run's model id are skipped, a torn trailing record (a ^C that
landed mid-write) is truncated away, and new records are appended.
A run can therefore be stopped and restarted with the same command;
only photos neither merged nor already recorded are redone. --force
starts the output file fresh.

Streaming: the sidecar walk runs on its own thread and tagging starts
on its first finds, overlapping the walk and the detector load; the
skip census (non-keeper / already tagged / undecodable) is therefore
reported at the end of the run instead of up front. The walk reports
its own progress every 5s (sidecars scanned, jobs queued, skipped so
far), so the run is visibly alive while the detector loads — the walk
over a network mount can take minutes, and it used to print nothing
at all in that window.
"""
import argparse, json, math, os, sys, threading, warnings

class ProgressLine:
    """In-place progress reporting.

    tick(text) re-renders the progress line in place — carriage return,
    flushed, no linefeed — when stdout is a terminal; when piped it
    falls back to ordinary lines, so logs stay readable. event(text)
    prints a notable event on its own line: if a progress line is live
    it is first finalised (the current progress text, terminated with
    a linefeed), anchoring the event to the state it happened at.
    finish() finalises a live line without printing anything else; it
    runs at phase ends and from a top-level finally, so ^C or any
    exception still leaves the terminal with the last progress state
    on a completed line. finish() never raises."""

    def __init__(self):
        self.tty = sys.stdout.isatty()
        self.text = None
        self.live = False
        # The walk thread and the main thread both write progress, so
        # every write is serialised. RLock because event() calls
        # finish() while holding it.
        self.lock = threading.RLock()

    def tick(self, text):
        with self.lock:
            self.text = text
            if self.tty:
                sys.stdout.write("\r" + text + "\x1b[K")
                sys.stdout.flush()
                self.live = True
            else:
                print(text, flush=True)

    def finish(self):
        with self.lock:
            try:
                if self.live:
                    sys.stdout.write("\r" + (self.text or "") + "\x1b[K\n")
                    sys.stdout.flush()
                    self.live = False
            except Exception:
                pass

    def event(self, text):
        with self.lock:
            self.finish()
            print(text, flush=True)


PROG = ProgressLine()

TOOL = "photo-ai.py/1.5"
MODEL_ID = "grounding-dino-base+blip-base/1"
DEFAULT_VOCAB = """clouds sky sun moon stars trees grass flowers water sea lake river
mountains hills buildings houses roof windows doors road street bridge
cars people faces hands dogs cats birds wires poles fence sign text
food table chair bed lamp window curtains snow rain fog smoke fire
boats planes trains bicycle beach sand rocks field forest garden""".split()

def role_for(coverage, centrality):
    if coverage >= 0.35 or (coverage >= 0.15 and centrality >= 0.70):
        return "subject"
    if coverage >= 0.08:
        return "prominent"
    return "incidental"

def box_metrics(box, w, h):
    """box: (x0, y0, x1, y1) in pixels. Returns (coverage, centrality)."""
    x0, y0, x1, y1 = box
    coverage = max(0.0, (x1 - x0) * (y1 - y0) / (w * h))
    cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
    dist = math.hypot(cx - 0.5, cy - 0.5) / math.hypot(0.5, 0.5)
    return coverage, max(0.0, 1.0 - dist)

def subjects_from_boxes(detections, w, h):
    """detections: list of {term, box, score}. Best (largest) box per term."""
    best = {}
    for d in detections:
        term = d["term"].lower()
        cov, cen = box_metrics(d["box"], w, h)
        if term not in best or cov > best[term]["coverage"]:
            best[term] = {"term": term, "coverage": round(cov, 3),
                          "centrality": round(cen, 3),
                          "confidence": round(float(d["score"]), 3)}
    out = []
    for s in best.values():
        s["role"] = role_for(s["coverage"], s["centrality"])
        out.append(s)
    return sorted(out, key=lambda s: -s["coverage"])

# ---------------- detectors ----------------

class StubDetector:
    """Fake detector: clouds top 55% of frame, wires a thin strip."""
    def detect(self, image, terms):
        w, h = image.size
        out = []
        if "clouds" in terms:
            out.append({"term": "clouds", "box": (0, 0, w, int(h * 0.55)),
                        "score": 0.91})
        if "wires" in terms:
            out.append({"term": "wires", "box": (0, int(h * 0.2), w, int(h * 0.22)),
                        "score": 0.72})
        return out
    def caption(self, image):
        return "stub caption: clouds over a field"

class GroundingDinoDetector:
    def __init__(self):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, \
            AutoProcessor, BlipProcessor, BlipForConditionalGeneration
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(
            "IDEA-Research/grounding-dino-base")
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            "IDEA-Research/grounding-dino-base", dtype=self.dtype).to(self.device)
        self.cap_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base")
        self.cap_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base",
            dtype=self.dtype).to(self.device)

    def _prep(self, inputs, model):
        """Move processor inputs to the model's device AND dtype.
        The processors emit float32 pixel values; with the model in
        BF16 that fails deep inside torch with 'Input type (float) and
        bias type (c10::BFloat16) should be the same'. Cast every
        floating tensor to the model's actual parameter dtype."""
        dtype = next(model.parameters()).dtype
        out = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                out[k] = v.to(self.device, dtype) \
                    if v.is_floating_point() else v.to(self.device)
            else:
                out[k] = v
        return out

    def detect(self, image, terms):
        raw = self.processor(images=image, text=". ".join(terms) + ".",
                             return_tensors="pt")
        input_ids = raw["input_ids"]  # _prep returns a plain dict, and
        inputs = self._prep(raw, self.model)  # post-processing needs this
        with self.torch.no_grad():
            out = self.model(**inputs)
        # transformers renamed box_threshold -> threshold in newer
        # versions; pass whichever the installed version accepts.
        import inspect
        params = inspect.signature(
            self.processor.post_process_grounded_object_detection).parameters
        kwargs = {}
        if "box_threshold" in params:
            kwargs["box_threshold"] = 0.35
        elif "threshold" in params:
            kwargs["threshold"] = 0.35
        if "text_threshold" in params:
            kwargs["text_threshold"] = 0.25
        if "target_sizes" in params:
            kwargs["target_sizes"] = [image.size[::-1]]
        results = self.processor.post_process_grounded_object_detection(
            out, input_ids, **kwargs)[0]
        # transformers >= 4.51 deprecates "labels" (it will return integer
        # ids in future); "text_labels" carries the string names.
        labels = results["text_labels"] if "text_labels" in results \
            else results["labels"]
        dets = []
        for score, label, box in zip(results["scores"], labels,
                                     results["boxes"]):
            dets.append({"term": label, "box": tuple(float(v) for v in box),
                         "score": float(score)})
        return dets

    def caption(self, image):
        inputs = self._prep(self.cap_processor(
            images=image, return_tensors="pt"), self.cap_model)
        with self.torch.no_grad():
            ids = self.cap_model.generate(**inputs, max_length=40)
        return self.cap_processor.decode(ids[0], skip_special_tokens=True)

# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", choices=["grounding-dino", "stub"],
                    default="grounding-dino")
    ap.add_argument("--vocab")
    ap.add_argument("--terms")
    ap.add_argument("--all", action="store_true",
                    help="tag every photo, not just group keepers")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    # Same benign Pillow warning the scanner suppresses: malformed extra
    # EXIF/TIFF tags in some files. The image still opens and tags fine.
    warnings.filterwarnings("ignore", message="Metadata Warning.*",
                            category=UserWarning)

    if args.terms:
        vocab = [t.strip().lower() for t in args.terms.split(",") if t.strip()]
    elif args.vocab:
        vocab = [l.strip().lower() for l in open(args.vocab)
                 if l.strip() and not l.startswith("#")]
    else:
        vocab = DEFAULT_VOCAB

    from PIL import Image, ImageOps
    try:
        import pillow_heif; pillow_heif.register_heif_opener()
    except ImportError:
        pass
    import queue, threading, time
    model_id = MODEL_ID if args.detector == "grounding-dino" else "stub/1"
    # Resume state: records already in the output file under this
    # run's model id. Unless --force, those photos are skipped and new
    # records are appended, so a stopped run restarts where it left
    # off. A torn trailing record (interrupted mid-write) is cut back
    # to the last complete line.
    resume = set()
    resuming = False
    if not args.force and os.path.exists(args.out):
        resuming = True
        data = open(args.out, "rb").read()
        n_prior = 0
        valid_len = 0
        for raw in data.splitlines(keepends=True):
            line = raw.strip()
            if line:
                try:
                    rec = json.loads(line)
                    if not isinstance(rec, dict) or "file" not in rec:
                        raise ValueError("not a record")
                except Exception:
                    break
                n_prior += 1
                if rec.get("model") == model_id:
                    resume.add(rec["file"])
            valid_len += len(raw)
        dropped = len(data) - valid_len
        if dropped:
            with open(args.out, "r+b") as fh:
                fh.truncate(valid_len)
        if n_prior or dropped:
            PROG.event(f"Resuming from {args.out}: {n_prior} records "
                       f"already written, {len(resume)} of them for "
                       f"this model (those photos are skipped)"
                       + (f"; dropped {dropped} bytes of a partial "
                          f"trailing record" if dropped else ""))

    jobs_q = queue.Queue()
    walk = {"n_sidecars": 0, "n_keeper": 0, "n_tagged": 0, "n_decode": 0,
            "n_resumed": 0,
            "decode_errors": {}, "queued": 0, "done": False,
            "stopped_early": False, "error": None}

    def walk_sidecars():
        """Producer: walk sidecars, apply the skip filters, queue jobs.

        Runs on its own thread so tagging starts on the first finds
        instead of waiting for a full census; the detector load on the
        main thread overlaps the walk too. A job queued here is final:
        every filter is a per-sidecar decision, so nothing later in the
        walk can revoke it."""
        t_last = time.monotonic()
        try:
            for dirpath, _d, files in os.walk(args.root):
                _d[:] = [d for d in _d if d != ".sidecar-purgatory"]
                for f in sorted(files):
                    if not f.endswith(".meta.json"):
                        continue
                    walk["n_sidecars"] += 1
                    # The walk is the only thing running while the
                    # detector loads, and over a network mount it can
                    # take minutes — report it, or the run looks dead.
                    t_now = time.monotonic()
                    if t_now - t_last >= 5:
                        t_last = t_now
                        n_skip = (walk["n_keeper"] + walk["n_tagged"]
                                  + walk["n_decode"])
                        PROG.tick(f"  walk: {walk['n_sidecars']} sidecars "
                                  f"scanned, {walk['queued']} jobs queued, "
                                  f"{n_skip} skipped…")
                    sp = os.path.join(dirpath, f)
                    try: sc = json.load(open(sp, encoding="utf-8"))
                    except Exception: continue
                    if not args.all:
                        cr = sc.get("crossrefs", {})
                        if "variant_group" in cr and not cr.get("is_keeper"):
                            walk["n_keeper"] += 1; continue
                    if not args.force and \
                            (sc.get("ai") or {}).get("model") == model_id:
                        walk["n_tagged"] += 1; continue
                    err = sc.get("image", {}).get("decode_error")
                    if err:
                        walk["n_decode"] += 1
                        key = err.split(":")[0]
                        de = walk["decode_errors"]
                        de[key] = de.get(key, 0) + 1
                        continue
                    if resume and os.path.relpath(
                            sp[:-len(".meta.json")], args.root) in resume:
                        walk["n_resumed"] += 1; continue
                    if args.limit and walk["queued"] >= args.limit:
                        walk["stopped_early"] = True
                        return
                    jobs_q.put((sp[:-len(".meta.json")], sc))
                    walk["queued"] += 1
        except Exception as e:
            walk["error"] = e
        finally:
            walk["done"] = True
            jobs_q.put(None)

    PROG.event(f"Scanning sidecars under {args.root} — tagging starts "
               f"as jobs are found…")
    walker = threading.Thread(target=walk_sidecars, daemon=True)
    walker.start()
    t_boot = time.monotonic()
    PROG.event(f"Loading detector ({args.detector}) — model "
               f"download/load can take a while on first run…")
    detector = (StubDetector() if args.detector == "stub"
                else GroundingDinoDetector())
    PROG.event(f"Detector ready in {time.monotonic() - t_boot:.0f}s "
               f"({args.detector}, model {model_id})")

    n = 0
    done = 0
    errors = {}
    import time
    t_start = time.monotonic()
    state = {"t_last": t_start}
    def fd(s):
        s = int(max(0, s)); h, r = divmod(s, 3600)
        m, s2 = divmod(r, 60)
        return f"{h}:{m:02d}:{s2:02d}" if h else f"{m}:{s2:02d}"
    def progress(final=False):
        t_now = time.monotonic()
        if not final and t_now - state["t_last"] < 5:
            return
        state["t_last"] = t_now
        elapsed = t_now - t_start
        rate = done / elapsed if elapsed else 0
        n_err = sum(errors.values())
        found = (f"{walk['queued']} found" if walk["done"] else
                 f"{walk['queued']} found so far, walk in progress")
        eta = (f" · ETA {fd((walk['queued'] - done) / rate)}"
               if walk["done"] and rate else "")
        PROG.tick(f"  {done} attempted ({found})"
                  f" · {n} tagged, {n_err} skipped"
                  f" · {rate:.1f} photos/s · elapsed {fd(elapsed)}{eta}")
    with open(args.out, "a" if resuming else "w",
              encoding="utf-8") as fh:
        while True:
            item = jobs_q.get()
            if item is None:
                break
            photo, sc = item
            try:
                with Image.open(photo) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    w, h = img.size
                    dets = detector.detect(img, vocab)
                    cap = detector.caption(img)
            except Exception as e:
                key = str(e)[:250]
                errors[key] = errors.get(key, 0) + 1
                if errors[key] <= 3:
                    PROG.event(f"  skip {photo}: {e}")
                done += 1
                progress()
                continue
            rel = os.path.relpath(photo, args.root)
            rec = {"file": rel, "model": model_id,
                   "subjects": subjects_from_boxes(dets, w, h),
                   "caption": cap}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
            done += 1
            progress()
    progress(final=True)
    walker.join()
    PROG.event(f"Sidecars found: {walk['n_sidecars']} · skipped: "
               f"{walk['n_keeper']} non-keeper, "
               f"{walk['n_tagged']} already tagged by this model, "
               f"{walk['n_decode']} undecodable"
               + (f", {walk['n_resumed']} already in output file"
                  if walk["n_resumed"] else "")
               + (" (walk stopped early: --limit reached)"
                  if walk["stopped_early"] else ""))
    if walk["decode_errors"]:
        PROG.event("  decode errors: " + ", ".join(
            f"{k} ×{v}" for k, v in
            sorted(walk["decode_errors"].items())))
        PROG.event("  (HEIC/RAW usually means the decoder is missing on "
                   "this machine: pip install pillow-heif, then re-run "
                   "the scanner with --redo decode)")
    if errors:
        PROG.event("Skipped with errors:")
        for k, v in sorted(errors.items(), key=lambda kv: -kv[1]):
            PROG.event(f"  ×{v}  {k}")
    PROG.event(f"AI stage: wrote {n} records to {args.out}; "
               f"merge with: python3 photo-scan.py {args.root} "
               f"--merge-ai {args.out}")
    if walk["error"] is not None:
        sys.exit(f"sidecar walk failed partway: {walk['error']} "
                 f"(the records written above are valid but incomplete)")

if __name__ == "__main__":
    try:
        main()
    finally:
        PROG.finish()
