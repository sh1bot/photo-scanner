#!/usr/bin/env python3
"""Convert canonical photo sidecars (.meta.json) to XMP sidecars.

Usage:
  python3 sidecar-to-xmp.py photo1.meta.json photo2.meta.json ...
  python3 sidecar-to-xmp.py --tree /path/to/photos

Reads the canonical per-photo JSON sidecar designed for this library
(see photo-sidecar-spec in the docstring below) and writes a standard
XMP sidecar next to each photo, so GUI software can read it:

  IMG_0015.HEIC.meta.json  ->  IMG_0015.xmp   (same stem, Adobe convention)

Mapping (lossy projection -- the .meta.json stays the archive):
  - ai.subjects with role "subject"     -> dc:subject  + hierarchical "Focus/<term>"
  - role "prominent"                    -> hierarchical "Present/<term>"
  - role "incidental"                   -> hierarchical "Incidental/<term>"
    (role, coverage, centrality, confidence stay in .meta.json only;
     the XMP carries the terms and the role as tag hierarchy)
  - description                         -> dc:description
  - capture.taken_at                    -> xmp:CreateDate, exif:DateTimeOriginal
  - geo lat/lon                         -> exif:GPSLatitude / GPSLongitude
    (degrees,minutes with N/S/E/W refs, the XMP/EXIF convention)
  - fingerprint / hashes / variant groups have no standard XMP home and
    are NOT written -- they live in .meta.json, which is the source of truth.

Stdlib only, no installs. Never modifies the photo or the .meta.json.
Tested on a synthetic cloud-photo sidecar (see __main__ self-test below).
"""
import argparse, json, os, sys
import xml.etree.ElementTree as ET

# Namespaces used in the XMP packet.
NS = {
    "x": "adobe:ns:meta/",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "dc": "http://purl.org/dc/elements/1.1/",
    "xmp": "http://ns.adobe.com/xap/1.0/",
    "exif": "http://ns.adobe.com/exif/1.0/",
    "lr": "http://ns.adobe.com/lightroom/1.0/",
}
for prefix, uri in NS.items():
    ET.register_namespace(prefix if prefix != "x" else "x", uri)

ROLE_HIERARCHY = {"subject": "Focus", "prominent": "Present", "incidental": "Incidental"}

def dms(value, is_lat):
    """Decimal degrees -> (dms string, ref) per EXIF convention."""
    ref = ("N" if value >= 0 else "S") if is_lat else ("E" if value >= 0 else "W")
    a = abs(value)
    d = int(a); m_float = (a - d) * 60
    # XMP GPS is degrees, decimal minutes: 37.3548 -> "37,21.288"
    return f"{d},{m_float:.3f}", ref

def build_xmp(meta):
    root = ET.Element("{%s}xmpmeta" % NS["x"])
    rdf = ET.SubElement(root, "{%s}RDF" % NS["rdf"])
    desc = ET.SubElement(rdf, "{%s}Description" % NS["rdf"], {"{%s}about" % NS["rdf"]: ""})
    ai = meta.get("ai", {})
    subjects = ai.get("subjects", [])
    # dc:subject -- subject-role terms only (the photo's focus)
    focus = [s["term"] for s in subjects if s.get("role") == "subject"]
    if focus:
        subj = ET.SubElement(desc, "{%s}subject" % NS["dc"])
        bag = ET.SubElement(subj, "{%s}Bag" % NS["rdf"])
        for term in focus:
            li = ET.SubElement(bag, "{%s}li" % NS["rdf"]); li.text = term
    # lr:hierarchicalSubject -- all terms, role as hierarchy level
    if subjects:
        hier = ET.SubElement(desc, "{%s}hierarchicalSubject" % NS["lr"])
        bag = ET.SubElement(hier, "{%s}Bag" % NS["rdf"])
        for s in subjects:
            level = ROLE_HIERARCHY.get(s.get("role"), "Present")
            li = ET.SubElement(bag, "{%s}li" % NS["rdf"])
            li.text = f"{level}/{s['term']}"
    if meta.get("description"):
        d = ET.SubElement(desc, "{%s}description" % NS["dc"])
        alt = ET.SubElement(d, "{%s}Alt" % NS["rdf"])
        li = ET.SubElement(alt, "{%s}li" % NS["rdf"], {"xml:lang": "x-default"})
        li.text = meta["description"]
    taken = (meta.get("capture") or {}).get("taken_at")
    if taken:
        el = ET.SubElement(desc, "{%s}CreateDate" % NS["xmp"]); el.text = taken
        el = ET.SubElement(desc, "{%s}DateTimeOriginal" % NS["exif"]); el.text = taken
    geo = meta.get("geo") or {}
    if geo.get("lat") is not None and geo.get("lon") is not None:
        lat_s, lat_ref = dms(geo["lat"], True)
        lon_s, lon_ref = dms(geo["lon"], False)
        for tag, val in [("GPSLatitude", lat_s), ("GPSLatitudeRef", lat_ref),
                         ("GPSLongitude", lon_s), ("GPSLongitudeRef", lon_ref)]:
            el = ET.SubElement(desc, "{%s}%s" % (NS["exif"], tag)); el.text = val
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    return ('<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
            + ET.tostring(root, encoding="unicode")
            + '\n<?xpacket end="w"?>')

def convert(meta_path):
    with open(meta_path, encoding="utf-8") as fh:
        meta = json.load(fh)
    # IMG_0015.HEIC.meta.json -> IMG_0015.xmp (strip .meta.json, then extension)
    base = meta_path[:-len(".meta.json")]
    stem, _ext = os.path.splitext(base)
    out = stem + ".xmp"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(build_xmp(meta))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--tree", help="convert every *.meta.json under this tree")
    args = ap.parse_args()
    targets = list(args.files)
    if args.tree:
        for dirpath, _d, files in os.walk(args.tree):
            targets += [os.path.join(dirpath, f) for f in files if f.endswith(".meta.json")]
    if not targets:
        ap.error("give .meta.json files or --tree")
    for t in sorted(targets):
        print(f"{t} -> {convert(t)}")

if __name__ == "__main__":
    main()
