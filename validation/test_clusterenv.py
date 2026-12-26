"""clusterenv.scrub: free text that quotes the cluster can still be published.

    python3 -B -m unittest validation/test_clusterenv.py

A lost connection is recorded as "Cannot reach the manager as user@<address>",
and collect.py refused to write a table over such messages.
These tests use a made-up cluster.env, never the real one.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clusterenv import assert_private, scrub  # noqa: E402

ENV = {
    "MANAGER": "10.0.0.1",
    "WORKERS": "10.0.0.10 10.0.0.11:2377",
    "REGISTRY": "10.0.0.1:5000",
    "NODE_ALIASES": "alpha-gpu-1=node-1 alpha-gpu-2=node-2 alpha-gpu-3=node-3",
}


class Scrub(unittest.TestCase):
    def test_a_lost_manager_message_becomes_publishable(self):
        msg = "ManagerUnreachable: Cannot reach the manager as root@10.0.0.1: Connection timed out"
        out = scrub(msg, ENV)
        assert_private(out, "test", ENV)   # raises SystemExit if anything is left
        self.assertIn("Cannot reach the manager as root@<private>", out)

    def test_a_longer_address_is_not_left_half_masked(self):
        # 10.0.0.1 is a prefix of 10.0.0.10; replacing it first would leave "<private>0".
        self.assertEqual(scrub("worker 10.0.0.10 down", ENV), "worker <private> down")

    def test_a_hostname_becomes_its_published_name(self):
        self.assertEqual(scrub("task on alpha-gpu-2 failed", ENV), "task on node-2 failed")

    def test_text_naming_nothing_private_is_unchanged(self):
        msg = "ReadTimeout: HTTPConnectionPool(host='localhost', port=57271): Read timed out."
        self.assertEqual(scrub(msg, ENV), msg)

    def test_a_missing_message_stays_missing(self):
        self.assertIsNone(scrub(None, ENV))


if __name__ == "__main__":
    unittest.main()
