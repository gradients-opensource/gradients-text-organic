"""Lightweight tests for baseline runner I/O helpers."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from model_prep.runner import (
    atomic_write_json,
    build_parser,
    load_reward_functions,
    load_training_records,
    sanitize_non_finite,
)


class RunnerHelpersTest(unittest.TestCase):
    def test_sanitize_non_finite_recursively(self):
        value = {
            "ok": 1.5,
            "bad": [float("nan"), float("inf"), -float("inf")],
        }
        sanitized = sanitize_non_finite(value)
        self.assertEqual(sanitized, {"ok": 1.5, "bad": [0.0, 0.0, 0.0]})
        self.assertTrue(math.isfinite(sanitized["bad"][0]))

    def test_atomic_write_json_replaces_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "nested" / "stats.json"
            atomic_write_json(str(destination), {"value": 1})
            atomic_write_json(str(destination), {"value": 2})
            self.assertEqual(json.loads(destination.read_text()), {"value": 2})
            self.assertEqual(list(destination.parent.glob("*.tmp")), [])

    def test_load_training_records_accepts_wrapped_list(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.json"
            path.write_text(json.dumps({"data": [{"prompt": "hello"}]}))
            self.assertEqual(
                load_training_records(str(path)), [{"prompt": "hello"}]
            )

    def test_load_reward_functions_from_inline_json(self):
        value = '{"reward_functions":[{"reward_func":"def score(x): return [1]"}]}'
        rewards = load_reward_functions(value)
        self.assertEqual(len(rewards), 1)
        self.assertIn("reward_func", rewards[0])

    def test_parser_uses_winner_task_type_values(self):
        args = build_parser().parse_args(
            [
                "--task-id",
                "123",
                "--model",
                "/model",
                "--training-data",
                "/data.json",
                "--task-type",
                "ChatTask",
            ]
        )
        self.assertEqual(args.task_type, "ChatTask")


if __name__ == "__main__":
    unittest.main()
