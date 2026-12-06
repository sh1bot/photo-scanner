#!/usr/bin/env python3
"""Project canonical photo sidecars (.meta.json) onto files in MEGA.

Usage:
  python3 sidecar-to-mega.py LOCAL_ROOT --mega-root "/Camera Uploads"
  python3 sidecar-to-mega.py LOCAL_ROOT --mega-root "/Camera Uploads" --apply
  python3 sidecar-to-mega.py LOCAL_ROOT --mega-root "/Mega" \
      --attrs keywords,phash --mega-attr /path/to/mega-attr --force

LOCAL_ROOT is the local (synced/mounted) folder that corresponds to the
MEGA folder named by --mega-root. A photo at LOCAL_ROOT/2019/x.jpg maps
to the remote path "/Camera Uploads/2019/x.jpg".

Each photo's sidecar is projected to MEGA node attributes via MEGAcmd's
mega-attr (verified syntax: `mega-attr <remotepath> -s <name> <value>`
sets, `-d <name>` removes, bare `mega-attr <remotepath>` lists):

  keywords <- sidecar search_text          (e.g. "subject:clouds ...")
  caption  <- ai.caption, else description.text
  geo      <- geo.lat,geo.lon              ("37.3548444,-122.0564722")
  taken    <- capture.taken_at
  phash    <- fingerprint.phash
  sha256   <- file.sha256

Custom attribute names are allowed by MEGA (stored internally with a
"_" prefix). Attributes with empty values are skipped.

Default mode is a DRY RUN: the mega-attr commands that would be run are
printed, shell-quoted, one per line, and nothing is executed or written.
With --apply the commands are executed (argv list, no shell) and, per
photo, the export is recorded back into the sidecar under:

  "exports": {"mega": {"signature": <sha256 of the sorted desired
                        name=value pairs>, "exported_at": <ISO UTC>,
                        "remote_path": "/Camera Uploads/..."}}

Later runs skip photos whose recorded signature (and remote path) still
match the desired set, unless --force. The sidecar record is updated
only after every attribute for that photo was set successfully, and is
written atomically (temp file + rename, same as photo-scan.py). No
other sidecar section is touched. The .sidecar-purgatory directory is
skipped: detached sidecars have no live photo to tag.

Deliberately NOT done: reading attributes back from MEGA to verify.
mega-attr's listing format is a human-oriented display, not a stable
machine interface, and parsing it would couple this tool to MEGAcmd's
output wording. The recorded signature in the sidecar is the source of
truth for "already exported"; if attributes are changed or deleted on
the MEGA side by hand, re-run with --force.

Stdlib only, no installs. Requires MEGAcmd (mega-attr) only for --apply.
"""
import argparse, datetime, hashlib, json, os, shlex, subprocess, sys, \
    tempfile

TOOL = "sidecar-to-mega.py/1.0"
ALL_ATTRS = ["keywords", "caption", "geo", "taken", "phash", "sha256"]

def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def clean(value):
    """Attribute values must be single-line strings; '' means skip."""
    if value is None:
        return ""
    return str(value).replace("\r", " ").replace("\n", " ").strip()

def desired_attrs(sc, wanted):
    """The {attribute: value} projection of one sidecar, in canonical
    order, restricted to `wanted`, with empty values dropped."""
    ai = sc.get("ai") or {}
    desc = sc.get("description") or {}
    geo = sc.get("geo") or {}
    cap = sc.get("capture") or {}
    raw = {
        "keywords": sc.get("search_text"),
        "caption": ai.get("caption") or desc.get("text"),
        "geo": (f"{geo['lat']},{geo['lon']}"
                if geo.get("lat") is not None
                and geo.get("lon") is not None else None),
        "taken": cap.get("taken_at"),
        "phash": (sc.get("fingerprint") or {}).get("phash"),
        "sha256": (sc.get("file") or {}).get("sha256"),
    }
    out = {}
    for name in ALL_ATTRS:
        if name in wanted:
            v = clean(raw.get(name))
            if v:
                out[name] = v
    return out

def signature(attrs):
    payload = "\n".join(f"{k}={attrs[k]}" for k in sorted(attrs))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def write_json_atomic(path, obj):
    """Same convention as photo-scan.py: temp file in place + rename."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)

def load_sidecar(path):
    try:
        return json.load(open(path, encoding="utf-8"))
    except Exception:
        return None

def remote_path_for(local_root, mega_root, photo_path):
    rel = os.path.relpath(photo_path, local_root)
    return mega_root.rstrip("/") + "/" + rel.replace(os.sep, "/")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("local_root",
                    help="local folder corresponding to --mega-root")
    ap.add_argument("--mega-root", required=True,
                    help='MEGA folder the local root maps to, '
                         'e.g. "/Camera Uploads"')
    ap.add_argument("--apply", action="store_true",
                    help="actually run mega-attr (default: dry-run, "
                         "print the commands only)")
    ap.add_argument("--attrs", default=",".join(ALL_ATTRS),
                    help="comma list of attributes to export "
                         f"(default: {','.join(ALL_ATTRS)})")
    ap.add_argument("--mega-attr", default="mega-attr",
                    help="mega-attr executable (default: mega-attr)")
    ap.add_argument("--force", action="store_true",
                    help="re-export even if the recorded signature "
                         "matches")
    args = ap.parse_args()

    wanted = {a.strip() for a in args.attrs.split(",") if a.strip()}
    bad = wanted - set(ALL_ATTRS)
    if bad:
        sys.exit(f"unknown attribute(s): {', '.join(sorted(bad))} "
                 f"(choose from {', '.join(ALL_ATTRS)})")
    root = os.path.abspath(args.local_root)
    if not os.path.isdir(root):
        sys.exit(f"not a directory: {root}")

    n_export = n_cmds = n_skip = n_noattrs = n_err = 0
    err_tally = {}
    n_seen = 0
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d != ".sidecar-purgatory"]
        for f in sorted(files):
            if not f.endswith(".meta.json"):
                continue
            sp = os.path.join(dirpath, f)
            sc = load_sidecar(sp)
            if sc is None:
                n_err += 1
                err_tally["unreadable sidecar"] = \
                    err_tally.get("unreadable sidecar", 0) + 1
                continue
            n_seen += 1
            attrs = desired_attrs(sc, wanted)
            if not attrs:
                n_noattrs += 1
                continue
            remote = remote_path_for(root, args.mega_root,
                                     sp[:-len(".meta.json")])
            sig = signature(attrs)
            rec = (sc.get("exports") or {}).get("mega") or {}
            if not args.force and rec.get("signature") == sig \
                    and rec.get("remote_path") == remote:
                n_skip += 1
                continue
            if not args.apply:
                for name in ALL_ATTRS:
                    if name in attrs:
                        print(shlex.join([args.mega_attr, remote,
                                          "-s", name, attrs[name]]))
                        n_cmds += 1
                n_export += 1
                continue
            # --apply: set each attribute; argv list, never a shell.
            failed = None
            for name in ALL_ATTRS:
                if name not in attrs:
                    continue
                r = subprocess.run(
                    [args.mega_attr, remote, "-s", name, attrs[name]],
                    capture_output=True, text=True)
                if r.returncode != 0:
                    failed = (r.stderr or r.stdout or
                              f"exit {r.returncode}").strip()[:120]
                    break
                n_cmds += 1
            if failed is not None:
                n_err += 1
                err_tally[failed] = err_tally.get(failed, 0) + 1
                print(f"  error {remote}: {failed}")
                continue
            sc.setdefault("exports", {})["mega"] = {
                "signature": sig, "exported_at": now_iso(),
                "remote_path": remote}
            write_json_atomic(sp, sc)
            n_export += 1
            if n_export % 200 == 0:
                print(f"  …{n_export} exported")

    mode = "applied" if args.apply else "dry-run"
    print(f"MEGA export ({mode}): {n_export} photos "
          f"{'exported' if args.apply else 'to export'} "
          f"({n_cmds} mega-attr commands), "
          f"{n_skip} skipped (already up to date), "
          f"{n_noattrs} with no attributes, "
          f"{n_err} errors, out of {n_seen} sidecars")
    if err_tally:
        print("Errors:")
        for k, v in sorted(err_tally.items(), key=lambda kv: -kv[1]):
            print(f"  ×{v}  {k}")

if __name__ == "__main__":
    main()
