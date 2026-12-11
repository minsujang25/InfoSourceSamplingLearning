"""Exercise the progress launcher with temporary receipts and a fake child."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

from paper_b_progress import Progress, run_with_progress


class ProgressTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.identity = {"commit": "fixture"}
        self.write("run_plan.json", {
            "identity": self.identity,
            "runs": [{"key": key, "config": {"block": block}} for key, block in
                     [("replayed", "focal_replay"), ("epsilon", "epsilon_replay"),
                      ("new-policy", "random_controls")]],
        })

    def write(self, path, value):
        dest = self.root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(value), encoding="utf-8")

    def test_resumed_count_and_pass_require_correct_receipts(self):
        self.write("production/replayed/manifest.json", {"key": "replayed", "identity": self.identity})
        self.write("production/new-policy/manifest.json", {"key": "new-policy", "identity": self.identity})
        self.write("production/.attempts/epsilon/manifest.json", {"key": "epsilon", "identity": self.identity})
        self.write("production/epsilon/manifest.json", {"key": "epsilon", "identity": {"commit": "other"}})
        p = Progress(self.root, "replay")
        self.assertEqual(p.initial, 1)
        self.assertEqual(p.completed, {"replayed", "new-policy"})
        self.assertFalse(p.block_passed())
        self.write("production/epsilon/manifest.json", {"key": "epsilon", "identity": self.identity})
        self.write("production/replay.complete.json", {"executions": 2, "status": "PASS", "identity": self.identity})
        self.assertTrue(p.block_passed())

    def test_live_messages_for_successful_child(self):
        code = '''
from pathlib import Path
import json, time
root = Path("production")
for key in ("replayed", "epsilon"):
    time.sleep(.12)
    folder = root / key
    folder.mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"key": key, "identity": {"commit": "fixture"}}))
(root / "replay.complete.json").write_text(json.dumps(
    {"executions": 2, "status": "PASS", "identity": {"commit": "fixture"}}))
'''
        with redirect_stdout(io.StringIO()) as stream:
            rc = run_with_progress([sys.executable, "-B", "-c", code],
                                   self.root, self.root, "replay", .025)
        self.assertEqual(rc, 0)
        self.assertIn("replay START | 0/2", stream.getvalue())
        self.assertIn("replay RUNNING | 1/2", stream.getvalue())
        self.assertIn("replay PASS | 2/2", stream.getvalue())

    def test_nonzero_child_and_missing_final_marker(self):
        for child_code, expected, message in [
            ("raise SystemExit(7)", 7, "exit 7"),
            ("pass", 1, "PASS marker or run receipt missing"),
        ]:
            with redirect_stdout(io.StringIO()) as stream:
                rc = run_with_progress([sys.executable, "-B", "-c", child_code],
                                       self.root, self.root, "replay", .05)
            self.assertEqual(rc, expected)
            self.assertIn(message, stream.getvalue())
            self.assertNotIn("replay PASS", stream.getvalue())


if __name__ == "__main__":
    unittest.main()
