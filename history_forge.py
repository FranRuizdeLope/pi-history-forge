#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inventory useful training pairs from a Pi session history.

Read-only over the session JSONL files. Never calls a model and spends no GPU.

What it looks for, ordered by value:
  A. CORRECTION PAIRS: an assistant answer followed by a user message that
     corrects it ("no, ", "wrong", "you got it wrong"...). The most informative
     material: it teaches the error and the fix.
  B. ACCEPTED ANSWERS: an assistant answer after which the user asked something
     else without correcting it. Implicit acceptance; useful for format/style.
  C. VERIFIED TURNS: an answer followed by a tool result that confirms success
     (tests OK, edit applied). Verified by code, the most reliable.

By default it excludes nothing; pass --exclude PATTERN (repeatable) to skip
projects or session files whose project name/date path contains that text
(for example a client project).

Usage:
    python history_forge.py --out forge-out
    python history_forge.py --out forge-out --exclude my-client
    python history_forge.py --out forge-out --stats-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

DEFAULT_SESSIONS = os.path.expanduser("~/.pi/agent/sessions")
DEFAULT_OUT = "forge-out"

CORRECTION_MARKERS = (
    "no, ", "no.", "mal", "error", "equivoc", "asi no", "eso no", "corrige", "corrigeme",
    "no es eso", "no era eso", "te has", "falla", "no funciona", "arregla", "revisa",
    "otra vez", "sigue sin", "no me has", "no lo has", "incorrecto", "no es correcto",
)

ACCEPT_MARKERS = ("perfecto", "ok", "vale", "bien", "genial", "gracias", "adelante", "hazlo",
                  "sigue", "continua", "de acuerdo", "correcto")


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip()


def blocks_text(content) -> str:
    if isinstance(content, str):
        return content
    out = []
    if isinstance(content, list):
        for b in content:
            if isinstance(b, str):
                out.append(b)
            elif isinstance(b, dict):
                if b.get("type") == "text" and b.get("text"):
                    out.append(str(b["text"]))
    return "\n".join(out)


def has_tool_result(content) -> bool:
    if isinstance(content, list):
        return any(isinstance(b, dict) and b.get("type") in ("tool_result", "toolResult") for b in content)
    return False


def tool_ok(content) -> bool:
    """Heuristic: a tool result containing success signals."""
    txt = blocks_text(content).lower()
    if not txt:
        return False
    good = ("ok", "pasa", "passed", "success", "0 errors", "tests ok", "listo", "done")
    bad = ("error", "traceback", "failed", "fallo", "assert")
    return any(g in txt for g in good) and not any(b in txt for b in bad)


def parse_session(path: str):
    turns = []
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        m = d.get("message") if isinstance(d, dict) else None
        if not isinstance(m, dict):
            m = d if isinstance(d, dict) else {}
        role = m.get("role")
        content = m.get("content")
        if role not in ("user", "assistant", "tool", "toolResult"):
            continue
        turns.append({"role": role, "text": norm_ws(blocks_text(content)),
                      "is_tool_result": has_tool_result(content) or role in ("tool", "toolResult"),
                      "raw_content": content})
    return turns


def looks_correction(text: str) -> bool:
    t = text.lower()
    return any(k in t for k in CORRECTION_MARKERS)


def looks_accept(text: str) -> bool:
    t = text.lower()
    if len(t.split()) > 25:
        return False
    return any(k in t for k in ACCEPT_MARKERS)


def project_of(path: str) -> str:
    parent = os.path.basename(os.path.dirname(path))
    return parent.strip("-").replace("--", "/") or "unknown"


def is_excluded(project: str, path: str, patterns: list[str]) -> bool:
    haystack = (project + " " + path).lower()
    return any(pattern.lower() in haystack for pattern in patterns)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", default=DEFAULT_SESSIONS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--exclude", action="append", default=[],
                    help="skip projects/session files whose project name or path contains this text (repeatable)")
    ap.add_argument("--min-chars", type=int, default=120, help="minimum assistant answer length")
    ap.add_argument("--max-chars", type=int, default=20000, help="truncate huge answers")
    ap.add_argument("--stats-only", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    files = []
    for root, _dirs, names in os.walk(a.sessions):
        for n in names:
            if n.endswith(".jsonl"):
                files.append(os.path.join(root, n))
    files.sort()

    stats = Counter()
    per_project = defaultdict(Counter)
    tokens_est = Counter()
    seen = set()
    rows = []

    def emit(kind, project, date, instruction, output, extra=""):
        if not output:
            return
        body = output[: a.max_chars]
        key = hashlib.sha256((kind + instruction[:200] + body[:400]).encode("utf-8")).hexdigest()[:16]
        if key in seen:
            stats["duplicates"] += 1
            return
        seen.add(key)
        row = {"id": key, "kind": kind, "project": project, "date": date,
               "instruction": instruction[:2000], "output": body, "extra": extra,
               "chars": len(body), "tokens_est": int(len(body) / 3.6)}
        rows.append(row)
        stats[kind] += 1
        per_project[project][kind] += 1
        tokens_est[kind] += row["tokens_est"]

    for path in files:
        project = project_of(path)
        if is_excluded(project, path, a.exclude):
            stats["excluded_sessions"] += 1
            continue
        date = os.path.basename(path)[:10]
        turns = parse_session(path)
        stats["sessions"] += 1
        stats["turns"] += len(turns)
        for i, t in enumerate(turns):
            if t["role"] != "assistant":
                continue
            out = t["text"]
            if len(out) < a.min_chars:
                stats["dropped_short"] += 1
                continue
            # instruction = last user message before this answer
            instr = ""
            for j in range(i - 1, max(-1, i - 6), -1):
                if turns[j]["role"] == "user":
                    instr = turns[j]["text"]
                    break
            # next relevant turn
            nxt = turns[i + 1] if i + 1 < len(turns) else None
            if nxt is None:
                emit("end_of_session", project, date, instr, out)
                continue
            if nxt["role"] == "user":
                if looks_correction(nxt["text"]):
                    emit("correction", project, date, instr, out, extra=nxt["text"][:1000])
                elif looks_accept(nxt["text"]):
                    emit("accepted_explicit", project, date, instr, out)
                else:
                    emit("accepted_implicit", project, date, instr, out)
            elif nxt["is_tool_result"] and tool_ok(nxt["raw_content"]):
                emit("verified_by_tool", project, date, instr, out)
            else:
                stats["unclassified"] += 1

    rows.sort(key=lambda r: {"verified_by_tool": 0, "correction": 1, "accepted_explicit": 2,
                             "accepted_implicit": 3, "end_of_session": 4}.get(r["kind"], 9))
    if not a.stats_only:
        jl = os.path.join(a.out, "history_inventory.jsonl")
        with open(jl, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rep = {
        "sessions_read": stats["sessions"],
        "excluded_sessions": stats["excluded_sessions"],
        "total_turns": stats["turns"],
        "pairs": {k: stats[k] for k in ("verified_by_tool", "correction", "accepted_explicit",
                                        "accepted_implicit", "end_of_session")},
        "dropped_short": stats["dropped_short"],
        "duplicates": stats["duplicates"],
        "tokens_estimated": dict(tokens_est),
        "tokens_total_est": sum(tokens_est.values()),
        "by_project": {p: dict(c) for p, c in sorted(per_project.items())},
        "samples": rows[:8],
    }
    json.dump(rep, open(os.path.join(a.out, "history_inventory.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"sessions read: {rep['sessions_read']}  (excluded: {rep['excluded_sessions']})")
    print(f"turns: {rep['total_turns']}  useful pairs: {sum(rep['pairs'].values())}")
    for k, v in rep["pairs"].items():
        print(f"   {k:<22} {v:>6}   ~{tokens_est.get(k,0):>8} tokens")
    print(f"dropped short: {rep['dropped_short']}   duplicates: {rep['duplicates']}")
    print(f"estimated tokens in total: {rep['tokens_total_est']:,}")
    print("\nby project:")
    for p, c in rep["by_project"].items():
        print(f"   {p:<34} {dict(c)}")
    if not a.stats_only:
        print(f"\nwrote {os.path.join(a.out,'history_inventory.jsonl')} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
