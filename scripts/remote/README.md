# Remote research workspace

These helpers target Linux x86_64/aarch64 with Python 3.11 and its `venv`
module already installed. They install repository dependencies, Comet ML and
rclone without sudo. They do not install Python, GPU drivers or system packages.
Run training from the repository root. Clone the same code revision on each
machine; synchronization transfers working data, not Git code or `.venv`.

## One-time setup

```bash
bash scripts/remote/setup.sh
source .venv/bin/activate
export PATH="$HOME/.local/bin:$PATH"
rclone config
comet login
```

In `rclone config`, create a remote named `gdrive` with the Google Drive backend.
Use a dedicated Drive folder, such as `gdrive:flowrec-work`. On a headless server,
answer no to browser authentication and follow rclone's instructions to authorize
from a computer with a browser. Configure credentials separately on each machine;
never store rclone credentials or Comet API keys inside the synchronized folders.
See [Drive setup](https://rclone.org/drive/) and
[headless authorization](https://rclone.org/remote_setup/).

Enable `comet.enabled: true` and set `workspace` and `project_name` in the relevant
trainer YAML. Setup installs the SDK but does not enable logging or start training.
Installed package versions are recorded in `artifacts/remote_setup/pip-freeze.txt`;
repository requirements are pinned, while Comet and the rclone download use their
available releases. Setup checks the rclone archive's published SHA256.

## Make copied configs portable

Existing configs contain absolute paths from the original workstation. Preview
and then replace that repository prefix with repository-relative paths:

```bash
python3 scripts/remote/portable_configs.py artifacts/my_exp1_beauty/configs \
  --old-root /media/atem/Data/HSE_videos/PROJECTS/GFlowNets/flowrec
# Repeat with --apply to modify the listed YAML files.
```

This is literal prefix replacement in copied YAML files; it preserves comments
and training parameters. Review the files afterwards, especially other absolute
paths, and always launch the experiment runners from the repository root.
Checkpoint internals and cache metadata are not rewritten. If a restored cache
cannot be reused, rebuild it from the restored parquet inputs.

## First upload from the workstation

```bash
bash scripts/remote/push.sh --remote gdrive:flowrec-work
bash scripts/remote/push.sh --remote gdrive:flowrec-work --apply
```

Without `--apply`, commands only preview changes. The cloud layout is:

```text
flowrec-work/
  artifacts/
  agent_space/
  data/
```

The entire `data/` directory is always included, including raw archives, parquet
inputs, splits and processed caches. The old `--include-data` option remains
accepted for compatibility but is no longer required. Existing cloud parquet files
keep their paths; upload once from the complete workstation to add the rest of
`data/` before restoring a new machine. Outputs
in `results/`, `experiments/` or other checkpoint roots are not transferred;
configure experiment outputs under `artifacts` if they must survive machine loss.

## Start a remote session

After cloning the code, running setup and configuring authentication:

```bash
bash scripts/remote/pull.sh --remote gdrive:flowrec-work
bash scripts/remote/pull.sh --remote gdrive:flowrec-work --apply
source .venv/bin/activate
# Run your experiment with the restored configs.
```

Pull overwrites differing matching files but retains local-only files. Therefore
use a fresh checkout/workspace or push outstanding local work first. Downloaded
`agent_space` files can also overwrite same-name tracked files if your fork tracks
that directory; review `git status` before proceeding.

## End a remote session

Stop training before transferring checkpoints and logs, then run:

```bash
bash scripts/remote/push.sh --remote gdrive:flowrec-work --apply
```

Only new or changed files are uploaded, using checksums to compare content.
Changed checkpoint files are transferred in full; this is a file-level diff,
not a binary delta. Unchanged files are skipped. Existing same-name files are
overwritten. Transfers are followed by `rclone check --one-way`; a nonzero exit
status means the session must not be discarded. Rerun after correcting failures.

To additionally remove cloud files that no longer exist locally:

```bash
bash scripts/remote/push.sh --remote gdrive:flowrec-work --mirror
bash scripts/remote/push.sh --remote gdrive:flowrec-work --mirror --apply
```

Mirror deletes destination-only files within the selected folders, after copying.
Use it only from a complete workspace restored from that same Drive folder.
Missing/empty top-level sources are rejected, but a partially populated source
can still delete cloud files. Drive normally sends deleted files to its trash;
these scripts do not empty it. See [rclone sync](https://rclone.org/commands/rclone_sync/).

There is no automatic local cleanup: discard the temporary machine only after a
successful upload and verification. Sync periodically during long experiments
while training is paused; an abrupt machine loss before upload loses local work.
Use one writer at a time for a Drive folder: these are directional transfers, not
conflict-aware multi-machine merging. Do not upload from an outdated workstation
after the remote session until you have pulled the new version.

Symbolic links are not followed; keep real files inside the selected directories.
Python caches and nested virtual environments are excluded. API keys, `.env`
files or other secrets must not be placed in these directories.

## Git and validation

Only the scripts belong in Git. `artifacts/` and `agent_space/` are ignored;
ignore rules do not untrack files already in Git. Inspect `git ls-files
agent_space artifacts` before publishing. No script commits or pushes code.

```bash
bash -n scripts/remote/setup.sh scripts/remote/pull.sh scripts/remote/push.sh
```

The syntax check does not access Google Drive. First verify
a real transfer on a small dedicated Drive folder before uploading a large run.
