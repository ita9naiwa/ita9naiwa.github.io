#!/usr/bin/env python3
"""Regenerate the `var DATA = {...};` line of references.html from references_manifest_en.json.

references_manifest_en.json is the single source of the English library data. The page script in
references.html carries a copy of it as one line (`  var DATA = {...};`). This script rewrites that
line so the two can never drift apart.

references_manifest.json (shared with the Korean edition, used by verify_book.py) is not read here.

Usage (from the BOOK directory):
  python3 scripts/gen_references_data.py            # rewrite the DATA line
  python3 scripts/gen_references_data.py --check    # exit 1 if the DATA line differs from the manifest

Stdlib only. Nothing else in references.html is touched.
"""
import argparse
import json
import sys
from pathlib import Path

DATA_PREFIX = "  var DATA = "
MANIFEST_NAME = "references_manifest_en.json"


def build_data_line(manifest_path):
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    data = {"external": m["external"], "local": m["local"]}
    # "</" is escaped so the JSON can never close the surrounding <script> element.
    body = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return DATA_PREFIX + body + ";\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="BOOK directory")
    ap.add_argument("--check", action="store_true", help="do not write; fail if the DATA line is stale")
    a = ap.parse_args()
    root = Path(a.root)
    page = root / "references.html"
    lines = page.read_text(encoding="utf-8").splitlines(keepends=True)
    idx = [i for i, l in enumerate(lines) if l.startswith(DATA_PREFIX)]
    if len(idx) != 1:
        print(f"ERROR: expected exactly one '{DATA_PREFIX.strip()}' line in {page}, found {len(idx)}")
        return 2
    want = build_data_line(root / MANIFEST_NAME)
    if lines[idx[0]] == want:
        print(f"references.html DATA line is up to date with {MANIFEST_NAME}")
        return 0
    if a.check:
        print(f"STALE: references.html DATA line differs from {MANIFEST_NAME} "
              "(run scripts/gen_references_data.py)")
        return 1
    lines[idx[0]] = want
    page.write_text("".join(lines), encoding="utf-8")
    print(f"rewrote DATA line (line {idx[0] + 1}) in references.html from {MANIFEST_NAME}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
