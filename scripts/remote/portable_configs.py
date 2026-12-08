#!/usr/bin/env python3
"""Replace an old repository prefix in copied YAML files with relative paths."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config_dir", type=Path)
parser.add_argument("--old-root", required=True)
parser.add_argument("--apply", action="store_true")
args = parser.parse_args()
old = args.old_root.rstrip("/")
if not old.startswith("/") or old == "":
    parser.error("--old-root must be an absolute repository path, not /")
if not args.config_dir.is_dir():
    parser.error("config_dir must exist")
for path in sorted(args.config_dir.rglob("*.yaml")):
    content = path.read_text()
    updated = content.replace(old + "/", "")
    if updated != content:
        print(path)
        if args.apply:
            path.write_text(updated)
print("Updated." if args.apply else "Preview only; add --apply to update listed files.")
