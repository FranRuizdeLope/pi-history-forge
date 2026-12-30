# pi-history-forge

Turn your **Pi session history** into an SFT dataset (train/val JSONL) for local fine-tuning.
Two small Python scripts, standard library only, fully offline: no model calls, no GPU, your
data never leaves your machine.

The idea: your session logs already contain the supervision signal. The failures and the
corrections that followed are the most valuable material — this tool pairs them up so you train
on the *fixed* answer, never on the wrong one.

## What it extracts

From `~/.pi/agent/sessions/**/*.jsonl` (Pi's session files, read-only):

| Kind | Signal | Used in dataset |
|---|---|---|
| `verified_by_tool` | assistant answer followed by a successful tool result (tests OK, edit applied) | yes |
| `correction` | assistant answer followed by a user correction, paired with the next (corrected) answer | yes |
| `accepted_explicit` | user answers "perfecto", "ok", "gracias"... right after the answer | yes (off with `--no-accepted`) |
| `accepted_implicit` | user moves on to something else without correcting | no (noise; inventory only) |
| `end_of_session` | answer at the end of the session | no (inventory only) |

`history_forge.py` builds the full inventory and statistics. `dataset_build.py` turns the strong
core into `train.jsonl` / `val.jsonl`.

## Requirements

Python **3.10+**, no third-party packages. This is not a Pi extension or package (no `pi install`): it is a standalone post-processing tool that reads Pi's session JSONL files.

## Usage

```bash
# 1. Inventory everything useful (writes history_inventory.jsonl + .json)
python history_forge.py --out forge-out

# 2. Build the SFT dataset (train.jsonl, val.jsonl, manifest.json, report.md)
python dataset_build.py --out forge-out
```

Exclude a private project (any substring of the project name or session path, repeatable):

```bash
python history_forge.py --out forge-out --exclude my-client
python dataset_build.py --out forge-out --exclude my-client
```

Avoid evaluation-set contamination: pass a file with one sensitive string per line (queries,
prompts, distinctive names from your benchmark) and any row containing it is dropped:

```bash
python dataset_build.py --out forge-out --exclude-fingerprints eval.txt
```

## Output format

`train.jsonl` / `val.jsonl`, one object per line:

```json
{
  "messages": [
    {"role": "user", "content": "Fix the PDF generation in report.py..."},
    {"role": "assistant", "content": "The problem is..."}
  ],
  "meta": {"id": "a1b2c3d4e5f60718", "kind": "correction", "project": "workspace/demo-project", "date": "2026-11-29"}
}
```

Correction rows get `[USER CORRECTION]` appended to the instruction text, plus `correction` and
`wrong_output_preview` in `meta`. `manifest.json` records counts, drops, kind breakdown, token
estimate and SHA-256 prefixes of the splits. `report.md` is a human summary.

## Options

### `history_forge.py`

| Flag | Default | Meaning |
|---|---|---|
| `--sessions DIR` | `~/.pi/agent/sessions` | Pi session directory |
| `--out DIR` | `forge-out` | Output directory |
| `--exclude TEXT` | — | Skip projects whose project name or path contains TEXT (repeatable) |
| `--min-chars N` | `120` | Minimum assistant answer length |
| `--max-chars N` | `20000` | Truncate huge answers |
| `--stats-only` | off | Print stats without writing `history_inventory.jsonl` |

### `dataset_build.py`

| Flag | Default | Meaning |
|---|---|---|
| `--sessions DIR` | `~/.pi/agent/sessions` | Pi session directory |
| `--out DIR` | `forge-out` | Output directory |
| `--exclude TEXT` | — | Skip projects whose project name or path contains TEXT (repeatable) |
| `--exclude-fingerprints FILE` | — | One evaluation-sensitive string per line (repeatable) |
| `--min-instr N` / `--min-out N` / `--min-fixed N` | `15` / `120` / `60` | Minimum user instruction, answer and corrected-answer lengths |
| `--no-accepted` | off | Do not include explicit acceptances |
| `--max-out N` | `16000` | Truncate huge answers |
| `--val-frac F` | `0.10` | Fraction held out for validation |
| `--seed N` | `7` | Shuffle seed for the train/val split |

## Notes and limitations

- Correction/acceptance marker lists are Spanish-first (a few English markers such as "ok" or
  "error" are included); extend the lists in `history_forge.py` for other languages.
- Reads Pi session JSONL as written by recent Pi versions. Claude Code transcripts are not
  parsed here.
- The parser walks each session file linearly (entry order); it does not follow the `parentId`
  tree to prune abandoned branches.
- Everything is read-only on the session files. The output files contain your conversations:
  `.gitignore` is set up to keep them out of git, and you should treat them as private data.

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite builds synthetic Pi sessions and runs both scripts; no real data needed. CI runs it on
push.

## License

MIT
