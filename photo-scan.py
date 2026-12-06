#!/usr/bin/env python3
"""photo-scan.py — build and maintain canonical per-photo sidecars.

Sidecars (<photo>.meta.json) are maintained INCREMENTALLY, stage by stage.
Re-running the tool never redoes work whose inputs have not changed, and
new metadata sources can be merged in without re-evaluating anything else.

Stages (each records {version, done_at, signature} in sidecar["stages"]):
  file    SHA-256 of the file bytes. Skipped while size+mtime are unchanged.
  decode  dimensions, decoded-pixel SHA-256, DCT phash. Depends on file.
  exif    raw EXIF harvest, stored verbatim under sources.exif.
  google  raw Google Takeout JSON harvest, stored under sources.google.
          Redone automatically if the Google JSON's mtime changes.
  resolve chosen capture time / geo / description / people, derived from
          ALL stored sources by precedence. Pure computation over the
          sidecar itself — no file reads — so it is always safe to redo.

Raw harvests live under sidecar["sources"][<name>] and are never thrown
away; `resolve` can be re-run any time precedence rules change. External
tools/databases join as new sources without touching the image stages:

  python3 photo-scan.py ROOT --merge-source exiftool results.jsonl
      # each line: {"file": "rel/path.jpg", "data": {...}} — stored as
      # sources.exiftool, then resolve is re-run for those photos only.
      # Recognised data keys: geo {lat,lon,alt}, taken_at, description,
      # people, camera, lens, exposure. Precedence for geo/capture:
      # exif > exiftool > any other merged source > google.

  python3 photo-scan.py ROOT --merge-ai ai-results.jsonl   (as before)

Selective re-runs:
  --redo google        redo only the google stage (+ resolve) everywhere
  --redo decode        redo decode (+ resolve) — e.g. after a phash fix
  --redo all           full re-evaluation (old --force)
  --only exif          run just that stage where it is missing/stale

If the file's bytes change, file/decode/exif are invalidated automatically;
if the decoded pixels change, the ai section is kept but flagged stale.
Unknown sections in a sidecar are always preserved.

Renames, deletions, and duplicates — purgatory + the live index:
  Every run first sweeps sidecars whose photo has vanished into
  <root>/.sidecar-purgatory/, stored under the photo's file SHA-256
  (<hash>.meta.json) with their original path recorded. It also builds
  a live index of every sidecar still attached to an existing photo,
  keyed by that photo's file hash. When the scan meets a photo it has
  no (or mismatched) sidecar for, it hashes the file and checks BOTH:
  a hash match against a live sidecar means the file was duplicated —
  the duplicate adopts that sidecar's work; a match in purgatory means
  a rename or a resurrection — same adoption. Decode, exif, google and
  AI work carry over untouched; only the file section is re-stamped,
  and if the new location has its own Google JSON, the google stage
  re-runs from it (local sources win). Adoption copies, never moves:
  a live source sidecar is left completely untouched, and a purgatory
  entry stays (stamped with where it was adopted to), so a photo that
  vanishes again re-enters purgatory with its freshest sidecar, and
  several identical files can each adopt — including duplicates first
  seen in the same run (the index grows as sidecars are written).
  Nothing in purgatory is ever deleted by the tool; empty it by hand
  when you're sure. Disable with --no-purgatory (the live index is
  still used); relocate purgatory with --purgatory DIR.

Requires: Pillow (pip install pillow). Optional: pillow-heif for HEIC.
Originals and Google JSONs are never modified. Videos are skipped in v1.
"""
import argparse, collections, contextlib, datetime, hashlib, json, math, \
    os, re, sys, tempfile, time, warnings

def fmt_dur(seconds):
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"

@contextlib.contextmanager
def quiet_pillow_metadata():
    """Silence Pillow's 'Metadata Warning' UserWarnings (malformed extra
    tags in some files' EXIF/TIFF metadata). The harvest is best-effort
    by design; the warning is noise, not a failure."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Metadata Warning.*",
                                category=UserWarning)
        yield

try:
    from PIL import Image, ImageOps
except ImportError:
    sys.exit("Pillow is required:  pip install pillow")
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except ImportError:
    pass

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

    def tick(self, text):
        self.text = text
        if self.tty:
            sys.stdout.write("\r" + text + "\x1b[K")
            sys.stdout.flush()
            self.live = True
        else:
            print(text, flush=True)

    def finish(self):
        try:
            if self.live:
                sys.stdout.write("\r" + (self.text or "") + "\x1b[K\n")
                sys.stdout.flush()
                self.live = False
        except Exception:
            pass

    def event(self, text):
        self.finish()
        print(text, flush=True)


PROG = ProgressLine()

TOOL = "photo-scan.py/1.11"
SCHEMA = "photo-sidecar/1"
STAGE_VERSIONS = {"file": 1, "decode": 1, "exif": 1, "google": 1, "resolve": 1}
STAGE_ORDER = ["file", "decode", "exif", "google", "resolve"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif",
              ".tiff", ".dng", ".nef", ".cr2", ".cr3", ".arw", ".raf",
              ".rw2", ".orf", ".pef", ".bmp", ".gif", ".avif"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".3gp",
              ".mts", ".m2ts"}
FORMAT_QUALITY = {".dng": 5, ".nef": 5, ".cr2": 5, ".cr3": 5, ".arw": 5,
                  ".raf": 5, ".rw2": 5, ".orf": 5, ".pef": 5, ".heic": 4,
                  ".heif": 4, ".tif": 4, ".tiff": 4, ".jpg": 3, ".jpeg": 3,
                  ".png": 2, ".webp": 2, ".avif": 2, ".bmp": 1, ".gif": 1}

def copy_name_penalty(name):
    """1 if the filename carries a duplicate-download/copy suffix
    ('foo (1).jpg', 'foo - Copy.jpg', 'foo copy.jpg', 'foo_copy.jpg'),
    else 0. Used as a keeper-ranking tiebreak: between otherwise equal
    variants the clean name is canonical, not whichever sorts first
    (a space sorts before '.', so ' (1)' used to win by accident)."""
    stem = os.path.splitext(name)[0]
    return 1 if re.search(r"( \(\d+\)| - copy| copy|_copy)$", stem,
                          re.IGNORECASE) else 0

def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

# ---------------- hashes & fingerprint ----------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

_COS = [[math.cos((2 * x + 1) * u * math.pi / 64.0) for x in range(32)]
        for u in range(32)]

def phash64(gray32):
    tmp = [[sum(gray32[y][x] * _COS[u][x] for x in range(32)) for u in range(32)]
           for y in range(32)]
    dct = [[sum(tmp[y][u] * _COS[v][y] for y in range(32)) for v in range(8)]
           for u in range(8)]
    flat = [dct[u][v] for u in range(8) for v in range(8)]
    med = sorted(flat[1:])[len(flat[1:]) // 2]
    bits = 0
    for i, val in enumerate(flat):
        if i and val > med:
            bits |= 1 << (64 - i)
    return f"{bits:016x}"

def hamming_hex(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")

# ---------------- EXIF harvest (Pillow) ----------------

def _rat(x):
    try: return float(x)
    except Exception:
        try: return x[0] / x[1]
        except Exception: return 0.0

def _dms(vals, ref, neg):
    if not vals or len(vals) < 3: return None
    v = _rat(vals[0]) + _rat(vals[1]) / 60.0 + _rat(vals[2]) / 3600.0
    return -v if ref in neg else v

def harvest_exif(img):
    out = {}
    try:
        ex = img.getexif()
        if not ex: return out
        base = dict(ex)
        try: exif_ifd = dict(ex.get_ifd(0x8769))
        except Exception: exif_ifd = {}
        try: gps_ifd = dict(ex.get_ifd(0x8825))
        except Exception: gps_ifd = {}
        def g(d, tag):
            v = d.get(tag)
            return v.decode("utf-8", "replace").strip("\x00 ").strip() \
                if isinstance(v, bytes) else v
        cam = " ".join(s for s in [g(base, 0x010F), g(base, 0x0110)] if s)
        if cam: out["camera"] = cam
        lens = g(exif_ifd, 0xA434)
        if lens: out["lens"] = lens
        dt = g(exif_ifd, 0x9003) or g(base, 0x0132)
        if dt: out["taken_raw"] = dt
        exp = {}
        if 0x829A in exif_ifd: exp["shutter_s"] = _rat(exif_ifd[0x829A])
        if 0x829D in exif_ifd: exp["fnumber"] = _rat(exif_ifd[0x829D])
        if 0x8827 in exif_ifd: exp["iso"] = int(_rat(exif_ifd[0x8827]))
        if 0x920A in exif_ifd: exp["focal_mm"] = _rat(exif_ifd[0x920A])
        if exp: out["exposure"] = exp
        if gps_ifd:
            lat = _dms(gps_ifd.get(2), gps_ifd.get(1), ("S",))
            lon = _dms(gps_ifd.get(4), gps_ifd.get(3), ("W",))
            if lat is not None and lon is not None and (lat or lon):
                geo = {"lat": round(lat, 7), "lon": round(lon, 7)}
                if 6 in gps_ifd: geo["alt"] = _rat(gps_ifd[6])
                out["geo"] = geo
    except Exception as e:
        out["error"] = str(e)
    return out

# ---------------- Google Takeout harvest ----------------

def load_dir_jsons(dirpath, names):
    by_title, by_name = {}, {}
    for n in names:
        ln = n.lower()
        if not ln.endswith(".json") or ln == "metadata.json" \
                or ln.endswith(".meta.json"):
            continue
        try: d = json.load(open(os.path.join(dirpath, n), encoding="utf-8"))
        except Exception: continue
        if not isinstance(d, dict) or "title" not in d: continue
        by_name[n] = d
        by_title[d["title"]] = (n, d)
    return by_title, by_name

def find_google(fname, dir_jsons):
    by_title, by_name = dir_jsons
    if fname in by_title: return by_title[fname]
    for cand in (fname + ".json", fname + ".supplemental-metadata.json",
                 os.path.splitext(fname)[0] + ".json"):
        if cand in by_name: return cand, by_name[cand]
    return None, None

def google_fields(d):
    out = {}
    if not d: return out
    if (d.get("description") or "").strip():
        out["description"] = d["description"].strip()
    tt = (d.get("photoTakenTime") or {}).get("timestamp")
    if tt:
        out["taken_epoch"] = int(tt)
        out["taken_iso"] = datetime.datetime.fromtimestamp(
            int(tt), datetime.timezone.utc).isoformat()
    g = d.get("geoData") or {}
    if g.get("latitude") or g.get("longitude"):
        out["geo"] = {"lat": g["latitude"], "lon": g["longitude"],
                      "alt": g.get("altitude")}
    if d.get("people"):
        out["people"] = [p.get("name") for p in d["people"] if p.get("name")]
    if d.get("favorited"): out["favorited"] = True
    return out

# ---------------- sidecar helpers ----------------

def sidecar_path(photo_path): return photo_path + ".meta.json"

def write_json_atomic(path, obj):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)

def load_sidecar(path):
    try: return json.load(open(path, encoding="utf-8"))
    except Exception: return {}

def search_text(sc):
    toks = []
    for s in (sc.get("ai") or {}).get("subjects", []):
        role = {"subject": "subject", "prominent": "prominent",
                "incidental": "incidental"}.get(s.get("role"), "present")
        toks.append(f"{role}:{s['term'].lower().replace(' ', '-')}")
    return " ".join(sorted(toks))

# ---------------- purgatory (orphan sweep + adoption) ----------------

PURGATORY_NAME = ".sidecar-purgatory"

def _richness(sc):
    """How much work a sidecar represents — used if two orphans collide."""
    return (1 if (sc.get("ai") or {}).get("subjects") else 0,
            len(sc.get("stages", {})),
            len(sc.get("sources", {})),
            sc.get("provenance", {}).get("updated_at", ""))

def sweep_orphans(root, pdir, dry_run):
    """Move sidecars whose photo is gone into purgatory, keyed by hash."""
    PROG.event("Sweeping for orphaned sidecars…")
    moved = 0
    checked = 0
    t_last = time.monotonic()
    for dirpath, dirs, files in os.walk(root):
        if os.path.abspath(dirpath) == os.path.abspath(pdir):
            dirs[:] = []; continue
        for f in files:
            if not f.endswith(".meta.json"):
                continue
            checked += 1
            t_now = time.monotonic()
            if t_now - t_last >= 5:
                t_last = t_now
                PROG.tick(f"  sweep: {checked} sidecars checked…")
            sp = os.path.join(dirpath, f)
            photo = sp[:-len(".meta.json")]
            if os.path.exists(photo):
                continue
            sc = load_sidecar(sp)
            key = (sc.get("file", {}).get("sha256")
                   or sc.get("image", {}).get("pixel_sha256")
                   or hashlib.sha256(sp.encode()).hexdigest())
            dest = os.path.join(pdir, key + ".meta.json")
            rel = os.path.relpath(photo, root)
            if dry_run:
                PROG.event(f"would move orphan {sp} -> {dest}")
                moved += 1; continue
            os.makedirs(pdir, exist_ok=True)
            sc.setdefault("provenance", {})["detached_from"] = rel
            sc["provenance"]["detached_at"] = now_iso()
            if os.path.exists(dest):
                old = load_sidecar(dest)
                if _richness(old) > _richness(sc):
                    os.remove(sp); moved += 1; continue
            write_json_atomic(dest, sc)
            os.remove(sp)
            moved += 1
    return moved

def purgatory_lookup(pdir, digest):
    """Return (path, sidecar) for a file hash, or (None, None)."""
    if not pdir or not digest:
        return None, None
    p = os.path.join(pdir, digest + ".meta.json")
    if os.path.exists(p):
        return p, load_sidecar(p)
    return None, None

def build_live_index(root, pdir):
    """Map file SHA-256 -> sidecar path for every sidecar still attached
    to an existing photo (richest sidecar wins per hash)."""
    PROG.event("Building live index of existing sidecars…")
    index = {}
    checked = 0
    t_last = time.monotonic()
    for dirpath, dirs, files in os.walk(root):
        if pdir and os.path.abspath(dirpath) == os.path.abspath(pdir):
            dirs[:] = []; continue
        for f in files:
            if not f.endswith(".meta.json"):
                continue
            checked += 1
            t_now = time.monotonic()
            if t_now - t_last >= 5:
                t_last = t_now
                PROG.tick(f"  index: {checked} sidecars read…")
            sp = os.path.join(dirpath, f)
            if not os.path.exists(sp[:-len(".meta.json")]):
                continue  # orphan; the sweep's business, not the index's
            sc = load_sidecar(sp)
            digest = sc.get("file", {}).get("sha256")
            if not digest:
                continue
            if digest not in index or \
                    _richness(sc) > _richness(load_sidecar(index[digest])):
                index[digest] = sp
    return index

def adoption_candidate(pdir, index, digest, own_sp, root):
    """Find the best sidecar to adopt for this file hash: a live one
    (file duplicated) or a purgatory one (file renamed/resurrected).
    Returns (kind, source_sidecar_path, sidecar, from_label) or Nones."""
    cands = []
    if index and digest in index and index[digest] != own_sp:
        src = index[digest]
        sc = load_sidecar(src)
        if sc.get("file", {}).get("sha256") == digest:
            label = os.path.relpath(src[:-len(".meta.json")], root) \
                if root else src
            cands.append(("live", src, sc, label))
    ppath, psc = purgatory_lookup(pdir, digest)
    if psc and psc.get("file", {}).get("sha256") == digest:
        cands.append(("purgatory", ppath, psc,
                      psc.get("provenance", {}).get("detached_from")))
    if not cands:
        return None, None, None, None
    cands.sort(key=lambda c: _richness(c[2]), reverse=True)
    return cands[0]

# ---------------- resolve (pure, over stored sources) ----------------

def resolve(sc, album_title=None):
    """Derive chosen capture/geo/description/people from stored sources.
    Reads only the sidecar dict; never touches the image file."""
    src = sc.get("sources", {})
    ordered = []
    if "exif" in src: ordered.append(("exif", src["exif"]))
    if "exiftool" in src: ordered.append(("exiftool", src["exiftool"]))
    for name, data in src.items():
        if name not in ("exif", "exiftool", "google"):
            ordered.append((name, data))
    if "google" in src: ordered.append(("google-json", src["google"]))
    # capture
    cap, alts = {}, []
    for name, d in ordered:
        val = d.get("taken_raw") or d.get("taken_at") or d.get("taken_iso")
        if not val: continue
        item = {"value": val.replace(":", "-", 2)
                if d.get("taken_raw") else val, "source": name}
        if not cap:
            cap = {"taken_at": item["value"], "source": name,
                   "tz": "UTC" if name == "google-json" else None}
        else:
            alts.append(item)
    if cap:
        if alts: cap["alternatives"] = alts
        sc["capture"] = cap
    # geo
    geo, galts = {}, []
    for name, d in ordered:
        gval = d.get("geo")
        if not gval or not (gval.get("lat") or gval.get("lon")): continue
        if not geo:
            geo = dict(gval, source=name)
        elif abs(gval["lat"] - geo["lat"]) > 1e-6 \
                or abs(gval["lon"] - geo["lon"]) > 1e-6:
            galts.append(dict(gval, source=name))
    if geo:
        if galts: geo["alternatives"] = galts
        sc["geo"] = geo
    # description / people / camera: first source that has them
    for name, d in ordered:
        if d.get("description") and "description" not in sc:
            sc["description"] = {"text": d["description"], "source": name}
        if d.get("people") and "people" not in sc:
            sc["people"] = d["people"]
    exif = src.get("exif", {})
    for k in ("camera", "lens", "exposure"):
        if k in exif: sc.setdefault("image", {})[k] = exif[k]
    if album_title:
        sc.setdefault("crossrefs", {})["albums"] = [album_title]
    gname = src.get("google", {}).get("_sidecar")
    if gname:
        sc.setdefault("crossrefs", {})["google_sidecar"] = gname

# ---------------- per-photo staged scan ----------------

def scan_one(path, dir_jsons, album_title, redo, only, pdir=None,
             root=None, index=None):
    """Returns (status, decode_error_key): status is 'skip', 'write' or
    'adopted'; decode_error_key is the exception class name if the photo
    currently carries a decode error (whether written this run or not),
    else None. redo/only are sets or None."""
    sp = sidecar_path(path)
    sc = load_sidecar(sp)
    fresh = not sc
    if fresh:
        sc = {"schema": SCHEMA, "file": {}, "image": {}, "capture": {},
              "geo": {}, "fingerprint": {}, "crossrefs": {}, "sources": {},
              "ai": {}, "search_text": "",
              "provenance": {"tool": TOOL}}
    stages = sc.setdefault("stages", {})
    sc.setdefault("sources", {})
    st = os.stat(path)
    fname = os.path.basename(path)

    def stage_stale(name):
        rec = stages.get(name)
        return rec is None or rec.get("version") != STAGE_VERSIONS[name]

    def wanted(name):
        if only is not None:
            return name in only
        if redo and name in redo: return True
        return stage_stale(name)

    ran = []

    # --- file stage (cheap change detection first) ---
    file_changed = False
    fsec = sc.get("file", {})
    same_stamp = (fsec.get("size") == st.st_size
                  and fsec.get("mtime") == int(st.st_mtime))
    if wanted("file") or not same_stamp:
        old_hash = fsec.get("sha256")
        if same_stamp and old_hash and not (redo and "file" in redo) \
                and not fresh:
            digest = old_hash  # stamp unchanged: trust the stored hash
        else:
            digest = sha256_file(path)
        file_changed = (old_hash is not None and digest != old_hash)
        sc["file"] = {"name": fname, "size": st.st_size,
                      "mtime": int(st.st_mtime), "sha256": digest}
        stages["file"] = {"version": STAGE_VERSIONS["file"],
                          "done_at": now_iso(),
                          "signature": f"{st.st_size}:{int(st.st_mtime)}"}
        ran.append("file")
    if file_changed:
        for dep in ("decode", "exif"):
            stages.pop(dep, None)  # invalidate dependents of the bytes

    # --- adoption: same bytes already have a sidecar somewhere ---
    adopted = False
    if fresh or file_changed:
        kind, src_path, psc, from_label = adoption_candidate(
            pdir, index, sc["file"].get("sha256"), sp, root)
        if psc is not None:
            keep_file = sc["file"]
            keep_prov = sc.get("provenance", {})
            sc = psc
            sc["file"] = keep_file
            stages = sc.setdefault("stages", {})
            stages["file"] = {"version": STAGE_VERSIONS["file"],
                              "done_at": now_iso(),
                              "signature": f"{st.st_size}:{int(st.st_mtime)}"}
            # path-dependent cross-references are rebuilt by grouping
            for k in ("variant_group", "variant_rank", "is_keeper",
                      "variants"):
                sc.get("crossrefs", {}).pop(k, None)
            if from_label and root and \
                    os.path.dirname(from_label) != \
                    os.path.dirname(os.path.relpath(path, root)):
                sc.get("crossrefs", {}).pop("albums", None)
            sc.setdefault("provenance", {}).update(keep_prov)
            sc["provenance"]["adopted_from"] = from_label
            sc["provenance"]["adopted_from_kind"] = kind
            sc["provenance"]["adopted_at"] = now_iso()
            adopted = True
            if kind == "purgatory":
                # stamp the entry (copy semantics: it stays). A live
                # source sidecar is left completely untouched.
                psc2 = load_sidecar(src_path)
                psc2.setdefault("provenance", {})["last_adopted_to"] = \
                    os.path.relpath(path, root) if root else path
                psc2["provenance"]["last_adopted_at"] = now_iso()
                write_json_atomic(src_path, psc2)

    # --- decode stage ---
    if wanted("decode") or stage_stale("decode"):
        old_pixel = sc.get("image", {}).get("pixel_sha256")
        try:
            with quiet_pillow_metadata(), Image.open(path) as img:
                rgb = ImageOps.exif_transpose(img).convert("RGB")
                fmt = img.format
            w, h = rgb.size
            ph = hashlib.sha256()
            ph.update(f"{w}x{h}\n".encode()); ph.update(rgb.tobytes())
            gray = rgb.convert("L").resize((32, 32), Image.BILINEAR)
            px = list(gray.tobytes())  # mode L: 1 byte/pixel, row-major
            gray32 = [px[i * 32:(i + 1) * 32] for i in range(32)]
            keep = {k: sc["image"][k] for k in
                    ("camera", "lens", "exposure") if k in sc.get("image", {})}
            sc["image"] = dict(keep, format=fmt, width=w, height=h,
                               megapixels=round(w * h / 1e6, 3),
                               pixel_sha256=ph.hexdigest())
            sc["fingerprint"] = {"phash": phash64(gray32),
                                 "algorithm": "dct-phash-64/1"}
            if old_pixel and old_pixel != ph.hexdigest() and sc.get("ai"):
                sc["ai"]["stale"] = True  # pixels changed under the AI work
        except Exception as e:
            sc["image"] = {"decode_error": f"{type(e).__name__}: {e}"}
            sc["fingerprint"] = {}
        stages["decode"] = {"version": STAGE_VERSIONS["decode"],
                            "done_at": now_iso(),
                            "signature": sc["file"].get("sha256", "")[:16]}
        ran.append("decode")

    # --- exif stage ---
    if wanted("exif") or stage_stale("exif"):
        try:
            with quiet_pillow_metadata(), Image.open(path) as img:
                sc["sources"]["exif"] = harvest_exif(img)
        except Exception as e:
            sc["sources"]["exif"] = {"error": str(e)}
        stages["exif"] = {"version": STAGE_VERSIONS["exif"],
                          "done_at": now_iso(),
                          "signature": sc["file"].get("sha256", "")[:16]}
        ran.append("exif")

    # --- google stage (auto-redo when the JSON itself changes) ---
    gname, gdoc = find_google(fname, dir_jsons)
    gsig = None
    if gname:
        gp = os.path.join(os.path.dirname(path), gname)
        gst = os.stat(gp)
        gsig = f"{gst.st_size}:{int(gst.st_mtime)}"
    # Redo when a JSON is present and changed, or the stage is missing/
    # outdated/requested. If the JSON has vanished (e.g. the photo was
    # renamed away from it), the stored harvest is KEPT, never wiped.
    google_stale = stage_stale("google") or \
        (gsig is not None
         and stages.get("google", {}).get("signature") != gsig)
    if wanted("google") or google_stale:
        if gdoc is not None:
            gf = google_fields(gdoc)
            gf["_sidecar"] = gname
            sc["sources"]["google"] = gf
            stages["google"] = {"version": STAGE_VERSIONS["google"],
                                "done_at": now_iso(), "signature": gsig}
        elif not sc["sources"].get("google"):
            sc["sources"]["google"] = {}
            stages["google"] = {"version": STAGE_VERSIONS["google"],
                                "done_at": now_iso(), "signature": None}
        ran.append("google")

    # --- resolve: re-run whenever any input stage ran ---
    if ran or wanted("resolve") or stage_stale("resolve"):
        for k in ("description", "people"):
            sc.pop(k, None)  # resolve owns these; rebuild from sources
        resolve(sc, album_title)
        stages["resolve"] = {"version": STAGE_VERSIONS["resolve"],
                             "done_at": now_iso(), "signature": "sources"}
        ran.append("resolve")

    derr = (sc.get("image", {}).get("decode_error") or "")
    derr = derr.split(":")[0] if derr else None
    if not ran and same_stamp:
        return "skip", derr
    sc["provenance"] = {"tool": TOOL, "updated_at": now_iso(),
                        **{k: v for k, v in sc.get("provenance", {}).items()
                           if k not in ("tool", "updated_at")}}
    write_json_atomic(sp, sc)
    return ("adopted" if adopted else "write"), derr

# ---------------- grouping pass (sidecars only; preserves all else) -----

class DSU:
    def __init__(self): self.p = {}
    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb: self.p[ra] = rb

def group_pass(root, pdir=None):
    # Lean two-pass grouping. Pass 1 keeps only a small record per
    # photo (hashes, phash, dimensions, name, size) — enough for every
    # grouping/ranking decision. Full sidecars are loaded in pass 2,
    # only for photos that actually land in a group. The previous
    # implementation held every parsed sidecar, plus a set of all
    # candidate pairs, in memory at once; at library scale that is
    # what got the process OOM-killed mid-grouping.
    PROG.event("Grouping: scanning sidecars (light pass)…")
    light = []
    t_last = time.monotonic()
    for dirpath, _d, files in os.walk(root):
        if pdir and os.path.abspath(dirpath) == os.path.abspath(pdir):
            continue  # detached sidecars are not group members
        for f in files:
            if not f.endswith(".meta.json"):
                continue
            p = os.path.join(dirpath, f)
            try:
                sc = json.load(open(p, encoding="utf-8"))
            except Exception:
                continue
            im = sc.get("image", {}); fl = sc.get("file", {})
            light.append({
                "sp": p,
                "pixel": im.get("pixel_sha256"),
                "phash": (sc.get("fingerprint") or {}).get("phash"),
                "w": im.get("width"), "h": im.get("height"),
                "mp": im.get("megapixels") or 0,
                "camera": 1 if im.get("camera") else 0,
                "name": fl.get("name")
                        or os.path.basename(p)[:-len(".meta.json")],
                "size": fl.get("size") or 0})
            t_now = time.monotonic()
            if t_now - t_last >= 5:
                t_last = t_now
                PROG.tick(f"  grouping: {len(light)} sidecars scanned…")
    PROG.event(f"Grouping: {len(light)} sidecars scanned; "
               f"comparing fingerprints…")
    dsu = DSU()
    by_pixel = {}
    for i, L in enumerate(light):
        if L["pixel"]:
            j = by_pixel.setdefault(L["pixel"], i)
            if j != i:
                dsu.union(j, i)
    bands = collections.defaultdict(list)
    for i, L in enumerate(light):
        fp = L["phash"]
        if fp:
            for b in range(16):
                bands[(b, fp[b])].append(i)
    n_pairs = 0
    t_last = time.monotonic()
    for ks in bands.values():
        for a in range(len(ks)):
            for b in range(a + 1, len(ks)):
                i, j = ks[a], ks[b]
                n_pairs += 1
                if n_pairs & 4095 == 0:
                    t_now = time.monotonic()
                    if t_now - t_last >= 5:
                        t_last = t_now
                        PROG.tick(f"  grouping: {n_pairs} candidate "
                                  f"pairs checked…")
                # Already in one group (exact-pixel union, or an
                # earlier band): no need to measure again. This
                # replaces the old all-pairs seen-set, which grew
                # without bound.
                if dsu.find(i) == dsu.find(j):
                    continue
                ia, ib = light[i], light[j]
                if not ia["w"] or not ib["w"]:
                    continue
                ra = ia["w"] / ia["h"]; rb = ib["w"] / ib["h"]
                if abs(ra - rb) / max(ra, rb) > 0.02:
                    continue
                if hamming_hex(ia["phash"], ib["phash"]) <= 10:
                    dsu.union(i, j)
    groups = collections.defaultdict(list)
    for i in range(len(light)):
        groups[dsu.find(i)].append(i)
    multi = [sorted(v) for v in groups.values() if len(v) > 1]
    multi.sort(key=lambda v: v[0])

    def rank_key(i):
        L = light[i]
        ext = os.path.splitext(L["name"])[1].lower()
        return (-L["mp"], -FORMAT_QUALITY.get(ext, 0),
                0 if L["camera"] else 1,
                copy_name_penalty(L["name"]), -L["size"])

    changed = 0
    inherited = 0
    meta_inherited = 0
    PROG.event(f"Grouping: writing {len(multi)} variant groups…")
    t_last = time.monotonic()
    for idx, members in enumerate(multi, 1):
        t_now = time.monotonic()
        if t_now - t_last >= 5:
            t_last = t_now
            PROG.tick(f"  grouping: {idx - 1}/{len(multi)} groups "
                      f"written…")
        gid = f"vg-{idx:05d}"
        ranked = sorted(members, key=rank_key)
        # Pass 2: full sidecars for this group's members only.
        full = {}
        for i in ranked:
            try:
                full[i] = json.load(open(light[i]["sp"],
                                         encoding="utf-8"))
            except Exception:
                full[i] = None
        keeper_sc = full[ranked[0]]
        if keeper_sc is not None:
            # If the keeper has no AI tags but a sibling does
            # (typically the previous keeper, after a ranking change),
            # hand the tags over: the group shows one scene, so the
            # work transfers rather than being redone. The donor keeps
            # its copy; nothing is removed.
            if not keeper_sc.get("ai"):
                for donor_i in ranked[1:]:
                    donor = full[donor_i]
                    if donor and donor.get("ai"):
                        keeper_sc["ai"] = json.loads(
                            json.dumps(donor["ai"]))
                        keeper_sc["search_text"] = search_text(keeper_sc)
                        keeper_sc.setdefault("stages", {})["ai"] = {
                            "tool": donor["ai"].get("model", "unknown"),
                            "done_at": now_iso(),
                            "inherited_from": os.path.relpath(
                                light[donor_i]["sp"][:-len(".meta.json")],
                                root)}
                        inherited += 1
                        break
            # Variant metadata inheritance: if the keeper's own
            # sources yielded no geo (or no capture time) — e.g. an
            # editor stripped the GPS from the copy that won the
            # ranking — borrow the best sibling's harvest as an extra
            # source named "variant:<file>" and re-resolve. Provenance
            # is preserved: the value's source names the sibling, and
            # a conflicting keeper value would keep the sibling's as
            # an alternative instead. Idempotent: the injected source
            # is stable across re-runs.
            need_geo = not (keeper_sc.get("geo") or {}).get("lat")
            need_taken = not (keeper_sc.get("capture")
                              or {}).get("taken_at")
            if need_geo or need_taken:
                injected = {}
                for donor_i in ranked[1:]:
                    if not (need_geo or need_taken):
                        break
                    donor = full[donor_i]
                    if not donor:
                        continue
                    rel = os.path.relpath(
                        light[donor_i]["sp"][:-len(".meta.json")], root)
                    for kind in ("exif", "google"):
                        srcd = (donor.get("sources") or {}).get(kind)
                        if not srcd:
                            continue
                        harvest = injected.setdefault(f"variant:{rel}",
                                                      {"_kind": kind})
                        if need_geo and srcd.get("geo"):
                            harvest["geo"] = json.loads(
                                json.dumps(srcd["geo"]))
                            need_geo = False
                        if need_taken and (srcd.get("taken_raw")
                                           or srcd.get("taken_at")
                                           or srcd.get("taken_iso")):
                            for tk in ("taken_raw", "taken_at",
                                       "taken_iso"):
                                if srcd.get(tk):
                                    harvest[tk] = srcd[tk]
                            need_taken = False
                        for extra in ("description", "people"):
                            if srcd.get(extra) and extra not in harvest:
                                harvest[extra] = json.loads(
                                    json.dumps(srcd[extra]))
                injected = {k: v for k, v in injected.items()
                            if len(v) > 1}
                if injected:
                    keeper_sc.setdefault("sources", {}).update(injected)
                    resolve(keeper_sc)
                    keeper_sc.setdefault("stages", {})["resolve"] = {
                        "version": STAGE_VERSIONS["resolve"],
                        "done_at": now_iso(), "signature": "sources"}
                    meta_inherited += 1
        for rank, i in enumerate(ranked):
            sc = full[i]
            if sc is None:
                continue
            others = [os.path.relpath(light[o]["sp"][:-len(".meta.json")],
                                      root)
                      for o in ranked if o != i]
            sc.setdefault("crossrefs", {}).update(
                {"variant_group": gid, "variant_rank": rank,
                 "is_keeper": rank == 0, "variants": others})
            write_json_atomic(light[i]["sp"], sc); changed += 1
    PROG.event(f"Grouping: {len(multi)} variant groups, "
               f"{sum(len(m) for m in multi)} photos grouped, "
               f"{changed} sidecars updated (other sections untouched)"
               + (f"; AI tags inherited by {inherited} new keeper(s)"
                  if inherited else "")
               + (f"; geo/time inherited by {meta_inherited} keeper(s)"
                  if meta_inherited else ""))

# ---------------- merges ----------------

def merge_ai(root, ai_file):
    with open(ai_file, encoding="utf-8") as fh:
        total = sum(1 for line in fh if line.strip())
    PROG.event(f"{TOOL} — merging {total} AI records from {ai_file} "
               f"into {root}…")
    n = 0
    n_rec = 0
    n_bad = 0
    missing = []
    t_last = time.monotonic()
    for line in open(ai_file, encoding="utf-8"):
        line = line.strip()
        if not line: continue
        try:
            rec = json.loads(line)
        except Exception:
            n_bad += 1; continue  # e.g. a record truncated mid-write
        n_rec += 1
        t_now = time.monotonic()
        if (t_now - t_last >= 5 or n_rec % 1000 == 0) and n_rec != total:
            t_last = t_now
            PROG.tick(f"  merge: {n_rec}/{total} records processed, "
                      f"{n} sidecars updated…")
        sp = sidecar_path(os.path.join(root, rec["file"]))
        if not os.path.exists(sp):
            missing.append(rec["file"]); continue
        sc = load_sidecar(sp)
        sc["ai"] = {k: rec[k] for k in
                    ("subjects", "caption", "scene", "model") if k in rec}
        sc["search_text"] = search_text(sc)
        sc.setdefault("stages", {})["ai"] = {
            "tool": rec.get("model", "unknown"), "done_at": now_iso()}
        write_json_atomic(sp, sc); n += 1
    PROG.event(f"AI merge: {n} sidecars updated (all other stages "
               f"untouched)")
    if n_bad:
        PROG.event(f"  {n_bad} malformed record(s) skipped — a "
                   f"truncated entry from an interrupted photo-ai run "
                   f"is the usual cause; re-running photo-ai resumes "
                   f"and redoes that photo")
    if n_rec == 0:
        PROG.event("  the AI results file contains no records — the "
                   "photo-ai run that produced it tagged nothing "
                   "(check its output)")
    elif missing:
        PROG.event(f"  {len(missing)} of {n_rec} records matched no "
                   f"sidecar under {root} — the merge root must be the "
                   f"same folder you gave photo-ai as its root. "
                   f"First unmatched:")
        for f in missing[:3]:
            PROG.event(f"    {f}")

def merge_source(root, name, src_file):
    with open(src_file, encoding="utf-8") as fh:
        total = sum(1 for line in fh if line.strip())
    PROG.event(f"{TOOL} — merging {total} '{name}' source records "
               f"from {src_file} into {root}…")
    n = 0
    n_rec = 0
    n_bad = 0
    t_last = time.monotonic()
    for line in open(src_file, encoding="utf-8"):
        line = line.strip()
        if not line: continue
        try:
            rec = json.loads(line)
        except Exception:
            n_bad += 1; continue  # e.g. a record truncated mid-write
        n_rec += 1
        t_now = time.monotonic()
        if (t_now - t_last >= 5 or n_rec % 1000 == 0) and n_rec != total:
            t_last = t_now
            PROG.tick(f"  merge: {n_rec}/{total} records processed, "
                      f"{n} sidecars updated…")
        sp = sidecar_path(os.path.join(root, rec["file"]))
        if not os.path.exists(sp): continue
        sc = load_sidecar(sp)
        sc.setdefault("sources", {})[name] = rec["data"]
        sc.setdefault("stages", {})[f"source:{name}"] = {
            "done_at": now_iso(), "signature": src_file}
        for k in ("description", "people"):
            sc.pop(k, None)
        resolve(sc)  # cheap: sidecar-only, no image reads
        sc["stages"]["resolve"] = {"version": STAGE_VERSIONS["resolve"],
                                   "done_at": now_iso(),
                                   "signature": "sources"}
        write_json_atomic(sp, sc); n += 1
    PROG.event(f"Source merge '{name}': {n} sidecars updated, resolve "
               f"re-run for those photos only; no image stage was "
               f"touched")
    if n_bad:
        PROG.event(f"  {n_bad} malformed record(s) skipped (truncated "
                   f"entry?)")

# ---------------- main ----------------

def parse_stage_list(s):
    if s is None: return None
    if s.strip() == "all": return set(STAGE_ORDER)
    out = {x.strip() for x in s.split(",") if x.strip()}
    bad = out - set(STAGE_ORDER)
    if bad: sys.exit(f"unknown stage(s): {', '.join(sorted(bad))} "
                     f"(choose from {', '.join(STAGE_ORDER)} or 'all')")
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", action="version", version=TOOL)
    ap.add_argument("root")
    ap.add_argument("--group", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="alias for --redo all")
    ap.add_argument("--redo", help="comma list of stages to redo, or 'all'")
    ap.add_argument("--only", help="comma list of stages to run")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--merge-ai")
    ap.add_argument("--merge-source", nargs=2,
                    metavar=("NAME", "FILE"))
    ap.add_argument("--purgatory",
                    help="purgatory directory (default <root>/"
                         + PURGATORY_NAME + ")")
    ap.add_argument("--no-purgatory", action="store_true",
                    help="disable orphan sweep and adoption")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    if args.merge_ai:
        merge_ai(root, args.merge_ai); return
    if args.merge_source:
        merge_source(root, args.merge_source[0], args.merge_source[1]); return
    redo = parse_stage_list("all" if args.force else args.redo)
    only = parse_stage_list(args.only)
    pdir = None
    if not args.no_purgatory:
        pdir = os.path.abspath(args.purgatory) if args.purgatory \
            else os.path.join(root, PURGATORY_NAME)
        n_orphan = sweep_orphans(root, pdir, args.dry_run)
        if n_orphan:
            PROG.event(f"Purgatory: {n_orphan} orphaned sidecar(s) "
                       f"swept to {pdir}")
    index = {} if args.dry_run else build_live_index(root, pdir)
    if index:
        PROG.event(f"Live index: {len(index)} hashed sidecars available "
                   f"for adoption")
    # Counting pass (names only, no file reads) so progress has a total.
    PROG.event("Counting photos…")
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        if pdir and os.path.abspath(dirpath) == pdir:
            _dirs[:] = []; continue
        total += sum(1 for f in files
                     if os.path.splitext(f)[1].lower() in IMAGE_EXTS)
    PROG.event(f"Scanning {total} photos under {root} …")
    n_write = n_skip = n_video = n_adopt = 0
    decode_errors = {}
    n_done = 0
    t_start = time.monotonic()
    t_last = t_start
    for dirpath, _dirs, files in os.walk(root):
        if pdir and os.path.abspath(dirpath) == pdir:
            _dirs[:] = []; continue
        dir_jsons = load_dir_jsons(dirpath, files)
        album_title = None
        if "metadata.json" in files:
            try:
                md = json.load(open(os.path.join(dirpath, "metadata.json"),
                                    encoding="utf-8"))
                album_title = md.get("title")
            except Exception: pass
        for f in sorted(files):
            ext = os.path.splitext(f)[1].lower()
            path = os.path.join(dirpath, f)
            if ext in VIDEO_EXTS:
                n_video += 1; continue
            if ext not in IMAGE_EXTS or f.endswith(".meta.json"):
                continue
            if args.dry_run:
                PROG.event(f"would scan {path}"); n_write += 1; continue
            r, derr = scan_one(path, dir_jsons, album_title, redo, only,
                               pdir=pdir, root=root, index=index)
            if derr:
                decode_errors[derr] = decode_errors.get(derr, 0) + 1
            if r == "skip": n_skip += 1
            else:
                n_write += 1
                if r == "adopted": n_adopt += 1
                sc = load_sidecar(sidecar_path(path))
                digest = sc.get("file", {}).get("sha256")
                if digest and digest not in index:
                    index[digest] = sidecar_path(path)  # same-run adoption
            n_done += 1
            t_now = time.monotonic()
            if t_now - t_last >= 5 or n_done == total:
                elapsed = t_now - t_start
                rate = n_done / elapsed if elapsed else 0
                eta = (total - n_done) / rate if rate else 0
                PROG.tick(f"  {n_done}/{total} "
                          f"({100.0 * n_done / total:.1f}%)"
                          f" · {n_write} updated, {n_skip} skipped"
                          f" · {rate:.0f} photos/s"
                          f" · elapsed {fmt_dur(elapsed)}"
                          f" · ETA {fmt_dur(eta)}")
                t_last = t_now
    n_err = sum(decode_errors.values())
    PROG.event(f"Scan: {n_write} sidecars updated ({n_adopt} adopted by "
               f"hash), {n_skip} unchanged/skipped, "
               f"{n_err} undecodable, {n_video} videos skipped")
    if decode_errors:
        PROG.event("  decode failures: " + ", ".join(
            f"{k} ×{v}" for k, v in sorted(decode_errors.items())))
        if "UnidentifiedImageError" in decode_errors:
            PROG.event("  UnidentifiedImageError usually means a missing "
                       "codec (HEIC): pip install pillow-heif, then "
                       "re-run with --redo decode")
    if args.group and not args.dry_run:
        group_pass(root, pdir)

if __name__ == "__main__":
    try:
        main()
    finally:
        PROG.finish()
