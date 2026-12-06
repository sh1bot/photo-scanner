#!/usr/bin/env python3
"""non-keeper-report.py — summarise variant-group non-keepers from sidecars.

Reads the .meta.json sidecars under a root (written by photo-scan.py's
grouping pass) and reports the photos that lost their group ranking:
how many there are, how much space they occupy, and which keeper each
one defers to. Read-only; changes nothing.

  python3 non-keeper-report.py /path/to/photos [--csv out.csv] [--top N]

Without --csv it prints a summary plus the N largest groups by
reclaimable bytes. With --csv it also writes one row per non-keeper:
group, keeper, variant, variant_size, variant_megapixels.
"""
import argparse, csv, json, os, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--csv")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    groups = {}   # gid -> {"keeper": rec, "members": [rec, ...]}
    n_sidecars = 0
    for dirpath, dirs, files in os.walk(args.root):
        dirs[:] = [d for d in dirs if d != ".sidecar-purgatory"]
        for f in sorted(files):
            if not f.endswith(".meta.json"):
                continue
            n_sidecars += 1
            sp = os.path.join(dirpath, f)
            try:
                sc = json.load(open(sp, encoding="utf-8"))
            except Exception:
                continue
            sc["_path"] = sp[:-len(".meta.json")]
            sc["_rel"] = os.path.relpath(sc["_path"], args.root)
            cr = sc.get("crossrefs", {})
            gid = cr.get("variant_group")
            if not gid:
                continue
            g = groups.setdefault(gid, {"keeper": None, "members": []})
            if cr.get("is_keeper"):
                g["keeper"] = sc
            else:
                g["members"].append(sc)

    rows = []
    total_bytes = 0
    per_group = []
    for gid, g in sorted(groups.items()):
        keeper_rel = g["keeper"]["_rel"] if g["keeper"] else "?"
        gbytes = 0
        for m in g["members"]:
            size = m.get("file", {}).get("size") or 0
            gbytes += size
            total_bytes += size
            rows.append({
                "group": gid, "keeper": keeper_rel, "variant": m["_rel"],
                "variant_size": size,
                "variant_megapixels": m.get("image", {}).get("megapixels"),
            })
        per_group.append((gbytes, gid, keeper_rel, len(g["members"])))

    n_non = len(rows)
    print(f"Sidecars read: {n_sidecars}")
    print(f"Variant groups: {len(groups)} · non-keepers: {n_non} · "
          f"space they occupy: {total_bytes / 1e9:.2f} GB")
    if per_group:
        print(f"\nLargest groups by non-keeper bytes (top {args.top}):")
        for gbytes, gid, keeper_rel, nmem in \
                sorted(per_group, reverse=True)[:args.top]:
            print(f"  {gid}  {gbytes / 1e6:8.1f} MB in {nmem} "
                  f"variant(s) of {keeper_rel}")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=[
                "group", "keeper", "variant", "variant_size",
                "variant_megapixels"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nWrote {n_non} rows to {args.csv}")

if __name__ == "__main__":
    main()
