import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FORGE = ROOT / "history_forge.py"
BUILD = ROOT / "dataset_build.py"

ASSISTANT_1 = (
    "Sure. The fix is to replace the broken writer with the following validated "
    "implementation which handles all edge cases properly and passes every test suite cleanly."
)
ASSISTANT_WRONG = (
    "Here is the CSV export module. It writes the file with headers separated by commas "
    "and rows joined by newlines. Use it directly and you should be good to go, nothing else is needed here."
)
ASSISTANT_FIXED = (
    "Correction: the CSV writer now writes the headers first, quotes fields containing "
    "commas and escapes newlines inside values, so the report is valid."
)
ASSISTANT_BATCH = (
    "Yes. Batch mode processes files in chunks of one thousand rows and writes a summary "
    "log at the end. You can set the batch size in the configuration file at any time."
)
ASSISTANT_CACHE = (
    "The exporter keeps a small in-memory cache keyed by absolute file path; entries hold "
    "the parsed header and the last write timestamp so repeated imports of unchanged files are skipped."
)

# (role, text): role "toolResult" models a tool result message as Pi writes it.
TURNS = [
    ("user", "Please fix the widget report generator so the output file is valid again ok?"),
    ("assistant", ASSISTANT_1),
    ("toolResult", "Tests passed: 42 passed."),
    ("user", "Generate the CSV export module for the billing report with the right headers"),
    ("assistant", ASSISTANT_WRONG),
    ("user", "No, that's wrong, the CSV is broken and the headers are missing"),
    ("assistant", ASSISTANT_FIXED),
    ("user", "Does the pipeline support batch mode and large files?"),
    ("assistant", ASSISTANT_BATCH),
    ("user", "Thanks, now let's look at another topic: deploy settings"),
    ("user", "Explain the caching layer used by the exporter in one paragraph"),
    ("assistant", ASSISTANT_CACHE),
    ("user", "Perfecto"),
]


def write_session(sessions_dir: Path, project_dirname: str, session_id: str, turns) -> Path:
    folder = sessions_dir / project_dirname
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"2026-12-01_{session_id}.jsonl"
    lines = [
        json.dumps({"type": "session", "version": 3, "id": session_id,
                    "timestamp": "2026-12-01T10:00:00.000Z", "cwd": "/demo/project"})
    ]
    parent = None
    for index, (role, text) in enumerate(turns, start=1):
        entry_id = f"e{index}"
        lines.append(json.dumps({
            "type": "message", "id": entry_id, "parentId": parent,
            "timestamp": f"2026-12-01T10:00:{index:02d}.000Z",
            "message": {"role": role, "content": [{"type": "text", "text": text}]},
        }, ensure_ascii=False))
        parent = entry_id
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def run(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)


class ForgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.sessions = self.root / "sessions"
        self.out = self.root / "out"
        write_session(self.sessions, "--C--demo--", "aaaaaaaa-0000-0000-0000-000000000001", TURNS)
        write_session(self.sessions, "--C--secret-client--", "bbbbbbbb-0000-0000-0000-000000000002", TURNS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_inventory_and_kinds(self):
        proc = run(FORGE, "--sessions", str(self.sessions), "--out", str(self.out))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((self.out / "history_inventory.json").read_text(encoding="utf-8"))
        self.assertEqual(report["sessions_read"], 2)
        pairs = report["pairs"]
        # Both sessions are identical, so content-hash dedupe keeps one row per kind.
        self.assertGreaterEqual(pairs["verified_by_tool"], 1)
        self.assertGreaterEqual(pairs["correction"], 1)
        self.assertGreaterEqual(pairs["accepted_explicit"], 1)
        self.assertGreaterEqual(pairs["accepted_implicit"], 1)
        self.assertTrue((self.out / "history_inventory.jsonl").exists())

    def test_exclude_project(self):
        proc = run(FORGE, "--sessions", str(self.sessions), "--out", str(self.out),
                   "--exclude", "secret-client")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads((self.out / "history_inventory.json").read_text(encoding="utf-8"))
        self.assertEqual(report["sessions_read"], 1)
        self.assertEqual(report["excluded_sessions"], 1)
        rows = [json.loads(l) for l in (self.out / "history_inventory.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all("secret-client" not in json.dumps(r) for r in rows))

    def test_dataset_build(self):
        proc = run(BUILD, "--sessions", str(self.sessions), "--out", str(self.out),
                   "--exclude", "secret-client", "--val-frac", "0.10", "--seed", "1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        manifest = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["total"], manifest["train"] + manifest["val"])
        self.assertGreaterEqual(manifest["total"], 1)
        self.assertEqual(manifest["excluded"], ["secret-client"])
        rows = []
        for name in ("train.jsonl", "val.jsonl"):
            for line in (self.out / name).read_text(encoding="utf-8").splitlines():
                rows.append(json.loads(line))
        kinds = {r["meta"]["kind"] for r in rows}
        self.assertIn("correction", kinds)
        corrections = [r for r in rows if r["meta"]["kind"] == "correction"]
        self.assertEqual(corrections[0]["messages"][1]["content"], ASSISTANT_FIXED)
        self.assertIn("[USER CORRECTION]", corrections[0]["messages"][0]["content"])
        self.assertNotIn("secret-client", json.dumps([r["meta"] for r in rows]))

    def test_eval_fingerprints_drop_rows(self):
        fingerprints = self.root / "eval.txt"
        fingerprints.write_text("widget report\n# comment\nperfecto\n", encoding="utf-8")
        proc = run(BUILD, "--sessions", str(self.sessions), "--out", str(self.out),
                   "--exclude", "secret-client", "--exclude-fingerprints", str(fingerprints))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        manifest = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(manifest["drops"]["eval"], 1)
        all_text = "\n".join(
            (self.out / name).read_text(encoding="utf-8") for name in ("train.jsonl", "val.jsonl")
            if (self.out / name).exists()
        )
        self.assertNotIn("widget report", all_text.lower())
        self.assertNotIn("perfecto", all_text.lower())


if __name__ == "__main__":
    unittest.main()
