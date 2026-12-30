#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build an SFT dataset (strong core) from a Pi session history.

Input:  the Pi session JSONL files (read-only).
Output: <out>/train.jsonl, <out>/val.jsonl, <out>/manifest.json, <out>/report.md

What goes in (strong core):
  - VERIFIED: assistant answer followed by a successful tool result.
  - TRANSFORMED CORRECTIONS: when the user corrects, pair
    (original instruction + correction text) -> corrected assistant answer
    (the next assistant turn). Never train on the wrong answer.
  - EXPLICIT ACCEPTANCES: an answer explicitly accepted by the user (unless --no-accepted).

What stays out: implicit acceptances (noise), short turns, duplicates, and any row
whose text matches an evaluation fingerprint (pass --exclude-fingerprints FILE, one
sensitive string per line) so evaluation sets are not contaminated.

Usage:
    python dataset_build.py --out forge-out
    python dataset_build.py --out forge-out --exclude my-client --exclude-fingerprints eval.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys

from history_forge import (DEFAULT_SESSIONS, is_excluded, looks_correction, parse_session,
                           project_of, tool_ok)

DEFAULT_OUT = "forge-out"


def load_fingerprints(paths: list[str]) -> list[str]:
    """Read evaluation fingerprints: one sensitive string per line (# comments ignored)."""
    fps = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                value = line.strip()
                if value and not value.startswith("#"):
                    fps.append(value.lower())
    return fps


def contains_eval(text: str, fps: list[str]) -> bool:
    t = (text or "").lower()
    return any(f in t for f in fps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default=DEFAULT_SESSIONS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--exclude", action="append", default=[],
                    help="skip projects/session files whose project name or path contains this text (repeatable)")
    ap.add_argument("--exclude-fingerprints", action="append", default=[],
                    help="file with one evaluation-sensitive string per line (repeatable)")
    ap.add_argument("--min-instr", type=int, default=15)
    ap.add_argument("--min-out", type=int, default=120)
    ap.add_argument("--min-fixed", type=int, default=60, help="minimum length of the corrected answer")
    ap.add_argument("--no-accepted", action="store_true", help="do not include explicit acceptances")
    ap.add_argument("--max-out", type=int, default=16000)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    fps = load_fingerprints(a.exclude_fingerprints)
    files = []
    for root, _d, names in os.walk(a.sessions):
        for n in names:
            if n.endswith(".jsonl"):
                files.append(os.path.join(root, n))
    files.sort()

    rows, drops = [], {"excluded": 0, "eval": 0, "short": 0, "no_fixed": 0, "dup": 0}
    seen = set()

    def add(kind, project, date, instr, out, extra_meta=None):
        instr = re.sub(r"\s+", " ", instr or "").strip()
        out = (out or "").strip()
        if len(instr) < a.min_instr or len(out) < a.min_out:
            drops["short"] += 1
            return
        if len(out) > a.max_out:
            out = out[: a.max_out]
        if contains_eval(instr, fps) or contains_eval(out, fps):
            drops["eval"] += 1
            return
        key = hashlib.sha256((instr[:300] + out[:400]).encode("utf-8")).hexdigest()[:16]
        if key in seen:
            drops["dup"] += 1
            return
        seen.add(key)
        meta = {"id": key, "kind": kind, "project": project, "date": date}
        if extra_meta:
            meta.update(extra_meta)
        rows.append({"id": key, "kind": kind,
                     "messages": [{"role": "user", "content": instr},
                                  {"role": "assistant", "content": out}],
                     "meta": meta})

    for path in files:
        project = project_of(path)
        if is_excluded(project, path, a.exclude):
            drops["excluded"] += 1
            continue
        date = os.path.basename(path)[:10]
        turns = parse_session(path)
        for i, t in enumerate(turns):
            if t["role"] != "assistant" or len(t["text"]) < a.min_out:
                continue
            instr = ""
            for j in range(i - 1, max(-1, i - 6), -1):
                if turns[j]["role"] == "user" and not turns[j]["is_tool_result"]:
                    instr = turns[j]["text"]
                    break
            nxt = turns[i + 1] if i + 1 < len(turns) else None
            if nxt is None:
                continue
            if nxt["is_tool_result"] and tool_ok(nxt.get("raw_content")):
                add("verified_by_tool", project, date, instr, t["text"])
            elif (not a.no_accepted and nxt["role"] == "user"
                  and re.fullmatch(r"[\s\W]{0,3}(perfecto|ok|vale|bien|genial|gracias|adelante|"
                                   r"hazlo|sigue|continua|de acuerdo|correcto|exacto)[\s\W]{0,12}",
                                   nxt["text"].lower().strip())):
                add("accepted_explicit", project, date, instr, t["text"])
            elif nxt["role"] == "user" and looks_correction(nxt["text"]):
                # find the corrected answer: first assistant text after the correction
                fixed = ""
                for k in range(i + 2, min(len(turns), i + 8)):
                    if turns[k]["role"] == "assistant" and len(turns[k]["text"]) >= a.min_fixed:
                        fixed = turns[k]["text"]
                        break
                if not fixed:
                    drops["no_fixed"] += 1
                    continue
                combined = instr + "\n\n[USER CORRECTION] " + nxt["text"][:800]
                add("correction", project, date, combined, fixed,
                    {"correction": nxt["text"][:400], "wrong_output_preview": t["text"][:200]})

    rng = random.Random(a.seed)
    rng.shuffle(rows)
    n_val = max(1, int(len(rows) * a.val_frac))
    val, train = rows[:n_val], rows[n_val:]

    def dump(name, data):
        p = os.path.join(a.out, name)
        with open(p, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps({"messages": r["messages"], "meta": r["meta"]},
                                   ensure_ascii=False) + "\n")
        return p

    ptr = dump("train.jsonl", train)
    pva = dump("val.jsonl", val)

    by_kind = {}
    for r in rows:
        by_kind[r["kind"]] = by_kind.get(r["kind"], 0) + 1
    toks = sum(sum(len(m["content"]) for m in r["messages"]) for r in rows) / 3.6
    manifest = {
        "created": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "sessions_dir": a.sessions, "excluded": a.exclude,
        "exclude_fingerprints": a.exclude_fingerprints,
        "train": len(train), "val": len(val), "total": len(rows),
        "by_kind": by_kind, "tokens_est": int(toks),
        "drops": drops, "eval_fingerprints": len(fps),
        "sha_train": hashlib.sha256(open(ptr, "rb").read()).hexdigest()[:16],
        "sha_val": hashlib.sha256(open(pva, "rb").read()).hexdigest()[:16],
        "format": "messages (user/assistant), no system; ready for SFT/QLoRA",
    }
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("# SFT dataset from the Pi session history\n\n")
        f.write(f"Generated: {manifest['created']}\n\n")
        f.write(f"- Excluded projects: **{', '.join(a.exclude) if a.exclude else 'none'}**\n")
        f.write(f"- Train: **{len(train)}** · Val: **{len(val)}** · Total: **{len(rows)}**\n")
        f.write(f"- Estimated tokens: **{int(toks):,}**\n")
        f.write(f"- By kind: {by_kind}\n")
        f.write(f"- Dropped: {drops}\n")
        f.write(f"- sha train/val: `{manifest['sha_train']}` / `{manifest['sha_val']}`\n\n")
        f.write("## Format\n\n```json\n")
        if rows:
            f.write(json.dumps({"messages": rows[0]["messages"][:1] + [
                {"role": "assistant", "content": "<answer>"}], "meta": rows[0]["meta"]},
                ensure_ascii=False, indent=1)[:600])
        f.write("\n```\n\n")
        f.write("Rules applied: transformed corrections (never train on the wrong output),\n"
                "implicit acceptances excluded, evaluation items filtered by fingerprint,\n"
                "duplicates removed by hash.\n")

    print(f"total {len(rows)} | train {len(train)} | val {len(val)} | ~{int(toks):,} tokens")
    print(f"by kind: {by_kind}")
    print(f"drops: {drops}")
    print(f"wrote {ptr}, {pva}, manifest.json, report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
