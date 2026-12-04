"""check.py: when the contested --exclusive check passes, fails, or says nothing.

    cd graflag-shared/benchmark/exclusive_check && python3 -m unittest test_check -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402


def run(i, node, created, start, end, status="completed", failed=0):
    return {"experiment": f"e{i}", "node": node, "service_created_ts": created,
            "method_start_ts": start, "method_end_ts": end, "status": status,
            "run_ok": status == "completed", "verify": {"failed": failed}}


# Six released at t=0 onto three nodes: three run, three wait for a node.
QUEUED = [run(0, "n1", 0, 2, 22), run(1, "n2", 0, 2, 22), run(2, "n3", 0, 2, 22),
          run(3, "n1", 0, 24, 44), run(4, "n2", 0, 24, 44), run(5, "n3", 0, 25, 45)]


class Judge(unittest.TestCase):
    def test_six_released_at_once_three_at_a_time_passes(self):
        self.assertEqual(check.judge(QUEUED, 3)[0], "passed")

    def test_two_on_one_node_at_once_fails(self):
        rows = QUEUED[:5] + [run(5, "n1", 0, 3, 23)]
        verdict, facts = check.judge(rows, 3)
        self.assertEqual(verdict, "failed")
        self.assertIn(("e0", "e5"), facts["shared_node_pairs"])

    def test_more_running_than_nodes_fails_even_without_a_node_name(self):
        rows = [run(i, None, 0, 2, 22) for i in range(4)]
        self.assertEqual(check.judge(rows, 3)[0], "failed")

    def test_runs_that_never_contended_say_nothing(self):
        rows = [run(i, f"n{i % 3}", 30 * i, 30 * i + 2, 30 * i + 20) for i in range(6)]
        self.assertEqual(check.judge(rows, 3)[0], "inconclusive")

    def test_a_failed_or_unverified_run_fails_the_check(self):
        self.assertEqual(check.judge(QUEUED[:5] + [run(5, "n3", 0, 25, 45, status="failed")], 3)[0], "failed")
        self.assertEqual(check.judge(QUEUED[:5] + [run(5, "n3", 0, 25, 45, failed=1)], 3)[0], "failed")

    def test_one_run_ending_as_the_next_starts_is_not_sharing(self):
        rows = QUEUED[:3] + [run(3, "n1", 0, 22, 40), run(4, "n2", 0, 22, 40), run(5, "n3", 0, 22, 40)]
        self.assertEqual(check.judge(rows, 3)[0], "passed")


if __name__ == "__main__":
    unittest.main()
