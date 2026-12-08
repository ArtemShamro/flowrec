#!/usr/bin/env python3
"""Transfer research folders using a configured rclone remote."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=["pull", "push"])
    parser.add_argument("--remote", required=True, help="Dedicated folder, e.g. gdrive:flowrec-work")
    parser.add_argument("--apply", action="store_true", help="Transfer files; otherwise dry-run")
    parser.add_argument("--mirror", action="store_true", help="Push only: delete destination-only files")
    parser.add_argument("--include-data", action="store_true", help="Compatibility option: the entire data directory is now always included")
    args = parser.parse_args()
    remote = args.remote.rstrip("/")
    if not re.fullmatch(r"[\w-]+:[^/].*", remote) or any(p in (".", "..") for p in remote.split(":", 1)[1].split("/")):
        parser.error("Use a named rclone remote with a dedicated subfolder, e.g. gdrive:flowrec-work")
    if args.mirror and args.direction != "push":
        parser.error("--mirror is supported only for push; pull never deletes local files")
    executable = shutil.which("rclone") or str(Path.home() / ".local/bin/rclone")
    if not Path(executable).is_file():
        parser.error("rclone not found; run setup.sh or install rclone")
    folders = ["artifacts", "agent_space", "data"]
    # Preflight every source before any transfer, preventing missing-folder mirrors.
    for folder in folders:
        local = ROOT / folder
        if args.direction == "push":
            if not local.is_dir() or not any(local.iterdir()):
                parser.error(f"Missing or empty source: {local}")
            if local.is_symlink():
                parser.error(f"Source must not be a symlink: {local}")
        else:
            subprocess.run([executable, "lsf", f"{remote}/{folder}", "--max-depth", "1"], check=True, stdout=subprocess.DEVNULL)
    for folder in folders:
        local, cloud = str(ROOT / folder), f"{remote}/{folder}"
        source, destination = (cloud, local) if args.direction == "pull" else (local, cloud)
        command = [executable, "sync" if args.mirror else "copy", source, destination,
                   "--checksum", "--create-empty-src-dirs", "--progress",
                   "--exclude", "**/__pycache__/**", "--exclude", "**/.venv/**"]
        if args.mirror:
            command.append("--delete-after")
        if not args.apply:
            command.append("--dry-run")
        print(f"{args.direction}: {source} -> {destination}", flush=True)
        subprocess.run(command, check=True)
        if args.apply:
            subprocess.run([executable, "check", source, destination, "--one-way",
                            "--exclude", "**/__pycache__/**", "--exclude", "**/.venv/**"], check=True)
    print("Transfer and verification complete." if args.apply else "Preview complete; add --apply to transfer.")


if __name__ == "__main__":
    main()
