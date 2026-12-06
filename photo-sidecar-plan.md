# Photo sidecar plan — v1

Goal: a per-file canonical sidecar for every image in the NAS library, in a
format we own, that (a) grep can search today, (b) the existing XMP exporter
can project into GUI software later, and (c) no future tool choice can strand.

## Sidecar file

- Name: `<full photo filename>.meta.json` beside the photo
  (e.g. `IMG_0015.HEIC.meta.json`). Full-name suffix = unambiguous pairing,
  distinct from Google's `.json` and from `.xmp`.
- Plain JSON, one object. Never edits the photo. Sections carry their own
  provenance so a later stage can update its section without clobbering others.
- `search_text` is a single derived line of role-prefixed tokens
  (`subject:clouds prominent:trees incidental:wires`) so plain grep answers
  both "any clouds" and "focuses on clouds".

## Schema (photo-sidecar/1)

- `file` — name, size, mtime, **sha256 of the file bytes**.
- `image` — format, width, height, megapixels, mode, camera/lens/exposure
  where EXIF provides them, and **pixel_sha256**: SHA-256 of the decoded,
  orientation-corrected RGB raster (with dimensions in the hashed header).
  Survives metadata edits and container changes; changes only if pixels do.
- `capture` — chosen taken-at instant + `source`, plus `alternatives[]`
  (every other candidate value with its source). Conflicts are recorded,
  never silently resolved.
- `geo` — chosen lat/lon/alt + `source` + `alternatives[]`. Precedence:
  EXIF in the file, then Google JSON `geoData`, then a nearby database
  (Apple) if one is ever found. `geoData` 0,0 = absent, never a location.
  GPS is stored ONLY here and in derived indexes — never written into photos.
- `fingerprint` — DCT perceptual hash (64-bit, hex) + algorithm id.
  Computed on a 32×32 normalised grayscale grid, so scaled copies land a
  few bits away and different scenes land ~32 bits away.
- `crossrefs` — google_sidecar filename if present, variant_group id,
  duplicate_of / variants list (filled by the grouping pass), albums from
  Takeout folder structure.
- `ai` — reserved section, filled by the AI stage (below):
  subjects[] each {term, coverage, centrality, confidence, role},
  caption, scene, model id + version. Measurements are stored raw;
  `role` is derived and re-derivable.
- `provenance` — tool name/version, per-section timestamps.

## Pipeline phases

1. **Scan (photo-scan.py, this delivery)** — per image: file hash, decode,
   dimensions, EXIF harvest, Google JSON harvest, pixel hash, phash,
   sidecar write. Incremental: a sidecar whose stored file size+mtime and
   schema version match is skipped. `--dry-run` reports without writing.
   Undecodable files (e.g. HEIC without a decoder installed) still get a
   sidecar with file hash + harvested JSON and a `decode_error` note.
2. **Group (same tool, second pass over the sidecars)** — exact pixel-hash
   groups and phash near-groups (Hamming ≤ 10, same aspect ratio within
   2%) become variant groups; each group is ranked (most pixels, then
   format quality HEIC/RAW > JPEG > PNG-screenshot, then richer EXIF) and
   cross-references are written back into each member's sidecar.
   Nothing is deleted or moved by the tool, ever.
3. **AI enrichment (photo-ai.py, built 2026-12-05)** — runs only on group
   keepers (variant members inherit the keeper's tags). Grounding DINO
   (open-vocab detection against a vocabulary file) gives boxes per term,
   from which coverage = box area / frame area and centrality = 1 − centre
   distance are computed; role is derived from those two numbers
   (subject ≥35% coverage, or ≥15% with centrality ≥0.70; prominent ≥8%;
   else incidental). BLIP captions each photo. Output is JSONL merged by
   the scanner's `--merge-ai`, which regenerates `search_text`. A `--detector
   stub` mode exercises the whole pipeline without downloading models;
   the real-model path needs `pip install torch transformers` and is
   untested on the 3090 as of delivery — first run it on a handful of
   keepers. Vocabulary is a tuning knob (`--vocab terms.txt`); re-running
   with a new one only redoes this stage.
4. **Export (already built)** — sidecar-to-xmp.py projects canonical
   sidecars to XMP for GUI software; a library index (JSONL/TSV) can be
   generated from the sidecars at any time for single-file grep.

## Incremental, staged maintenance (v1.1)

The scanner is built to be re-run constantly while the design is tuned:

- Work is split into stages — `file`, `decode`, `exif`, `google`,
  `resolve` — and each sidecar records per-stage provenance in `stages`
  ({version, done_at, signature}). A stage re-runs only if it is missing,
  its version changed (tool upgrade), its inputs changed, or it is named
  in `--redo`. `--only` runs just the named stages; `--force` = `--redo all`.
- Raw harvests are stored verbatim under `sources.<name>` (exif, google,
  plus any merged source) and never discarded. `resolve` — the step that
  picks chosen capture/geo/description by precedence — is a pure function
  of the stored sources and reads no image files, so changing precedence
  rules costs a `--redo resolve`, not a rescan.
- New metadata sources (a different tool, a different database) join via
  `--merge-source NAME results.jsonl`: their data lands in
  `sources.NAME` and only `resolve` re-runs, for those photos only.
  The AI stage works the same way via `--merge-ai`.
- Change detection is layered: size+mtime first; if the stamp is
  unchanged the stored file hash is trusted and nothing is re-read.
  If the file's bytes do change, file/decode/exif are invalidated
  automatically; if the decoded pixels change, the `ai` section is kept
  but flagged `stale`. Unknown sections in a sidecar are always preserved.

## Renames, deletions, and purgatory (v1.2)

- Identity is the file hash, not the path. Every scan first sweeps
  sidecars whose photo has vanished into `<root>/.sidecar-purgatory/`,
  stored as `<file-sha256>.meta.json` with their original path recorded
  in provenance. Nothing in purgatory is ever deleted by the tool.
- When the scan meets a photo with no (or a mismatched) sidecar, it
  hashes the file and checks two places: a **live index** of sidecars
  still attached to existing photos (the file was duplicated — the
  duplicate adopts that sidecar's work, and the source sidecar is left
  completely untouched), and purgatory (a rename or resurrection).
  Either way the adopted sidecar's decode/exif/google stages, sources,
  and AI work carry over untouched; only the file section is re-stamped,
  and path-dependent cross-references (variant groups) are dropped for
  the grouping pass to rebuild. If the new location has its own Google
  JSON, the google stage re-runs from it — local sources win.
- Adoption copies rather than moves — the purgatory entry stays,
  stamped with where it was adopted to — so exact duplicates can each
  adopt, and a photo that vanishes again re-enters purgatory carrying
  its freshest sidecar. The live index grows during a run, so two
  identical new files arriving together cost one full evaluation:
  the second adopts from the first.
- Consequence for harvests: if a photo is renamed away from its Google
  JSON, the pairing breaks but the stored `sources.google` harvest is
  kept, not wiped. A source is only replaced when a live source file
  is actually read.

## MEGA export (sidecar-to-mega.py)

For photos that also live in MEGA, `sidecar-to-mega.py` projects the
sidecar onto the MEGA node itself via MEGAcmd's `mega-attr`, using
MEGA's custom node attributes: `keywords` (the search_text line),
`caption` (AI caption, else description), `geo` ("lat,lon"), `taken`,
`phash`, and `sha256`. The local synced folder is mapped to a MEGA
folder with `--mega-root`. Default mode is a dry run that prints the
shell-quoted `mega-attr` commands; `--apply` executes them. Exports
are recorded in the sidecar under `exports.mega` (signature of the
desired attribute set + timestamp + remote path), so re-runs only set
attributes for photos whose projection changed — the same staged,
idempotent discipline as the scanner. This is a projection, not a
replacement for the sidecars: MEGA attributes are not searchable via
`mega-find`, are not shown as tags in MEGA's apps, and do not survive a
download-and-re-upload (new node, no attributes). The sidecar remains
the canonical record.

## Rules honoured throughout

- Originals are never modified; Google JSONs are never modified.
- One writer per sidecar file; sections are merged, not overwritten whole.
- Every derived value records how it was derived (source/model/version),
  so any layer can be recomputed later from the stored raw measurements.
- Videos are out of scope for v1 (metadata-only sidecars can come later;
  they are half the library's bytes but a separate problem).
