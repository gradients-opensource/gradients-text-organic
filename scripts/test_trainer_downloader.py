import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

try:
    import huggingface_hub  # noqa: F401
except ModuleNotFoundError:
    huggingface_hub = types.ModuleType("huggingface_hub")
    huggingface_hub.HfApi = MagicMock
    huggingface_hub.hf_hub_download = MagicMock()
    huggingface_hub.snapshot_download = MagicMock()
    sys.modules["huggingface_hub"] = huggingface_hub
try:
    import aiohttp  # noqa: F401
except ModuleNotFoundError:
    sys.modules["aiohttp"] = types.ModuleType("aiohttp")

import trainer_downloader as downloader
from core.reward_functions import write_reward_functions
from core.tokenizer_utils import ensure_chat_template, sanitize_tokenizer_config


class DownloaderParserTest(unittest.TestCase):
    def test_only_text_winner_task_types_are_accepted(self):
        parser = downloader.build_parser()
        common = [
            "--task-id", "task",
            "--model", "org/model",
            "--dataset", "bucket/data",
            "--file-format", "s3",
        ]
        for task_type in ("InstructTextTask", "DpoTask", "GrpoTask", "ChatTask"):
            self.assertEqual(
                parser.parse_args(common + ["--task-type", task_type]).task_type,
                task_type,
            )
        for task_type in ("ImageTask", "EnvTask"):
            with self.assertRaises(SystemExit):
                parser.parse_args(common + ["--task-type", task_type])


class DatasetDownloadTest(unittest.IsolatedAsyncioTestCase):
    async def test_s3_download_is_truncated_and_atomically_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text(json.dumps([{"id": 1}, {"id": 2}, {"id": 3}]))
            destination = root / "task_train_data.json"
            destination.write_text("stale")
            with patch.object(
                downloader,
                "download_s3_file",
                AsyncMock(return_value=str(source)),
            ):
                path, file_format = await downloader.download_text_dataset(
                    "task", "s3-url", "s3", str(root), 2
                )
            self.assertEqual(path, str(destination))
            self.assertEqual(file_format, "s3")
            self.assertEqual(json.loads(destination.read_text()), [{"id": 1}, {"id": 2}])
            self.assertEqual(list(root.glob(f".{destination.name}.*.tmp")), [])


class SnapshotCacheTest(unittest.TestCase):
    def test_incomplete_cache_is_safely_replaced_and_uses_token(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "org--model"
            destination.mkdir()
            (destination / "stale").write_text("old")
            entries = [
                SimpleNamespace(path="config.json", size=2),
                SimpleNamespace(path="model.safetensors", size=3),
            ]

            def fake_snapshot_download(**kwargs):
                output = Path(kwargs["local_dir"])
                (output / "config.json").write_text("{}")
                (output / "model.safetensors").write_bytes(b"abc")

            with (
                patch.dict(os.environ, {"HUGGINGFACE_TOKEN": "secret"}),
                patch.object(downloader.hf_api, "list_repo_tree", return_value=entries) as list_tree,
                patch.object(downloader, "snapshot_download", side_effect=fake_snapshot_download) as snapshot,
            ):
                result = downloader._download_snapshot("org/model", "model", destination)

            self.assertEqual(result, str(destination))
            self.assertFalse((destination / "stale").exists())
            self.assertEqual((destination / "model.safetensors").read_bytes(), b"abc")
            self.assertEqual(list_tree.call_args.kwargs["token"], "secret")
            self.assertEqual(snapshot.call_args.kwargs["token"], "secret")
            self.assertEqual(list(destination.parent.glob(".org--model.download-*")), [])
            self.assertEqual(list(destination.parent.glob(".org--model.backup-*")), [])

    def test_valid_merged_model_cache_does_not_query_hub(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "org--adapter"
            model.mkdir()
            (model / "config.json").write_text("{}")
            (model / "model.safetensors").write_bytes(b"weights")
            (model / downloader.MERGED_MODEL_MARKER).write_text("org/adapter\n")
            with patch.object(downloader, "_download_snapshot") as download:
                result = __import__("asyncio").run(
                    downloader.download_axolotl_base_model("org/adapter", directory)
                )
            self.assertEqual(result, str(model))
            download.assert_not_called()


class TokenizerHelperTest(unittest.TestCase):
    def test_chat_template_is_preserved_and_v5_config_is_sanitized(self):
        tokenizer = SimpleNamespace(chat_template=None)
        ensure_chat_template(tokenizer, "", "{{ messages }}")
        self.assertEqual(tokenizer.chat_template, "{{ messages }}")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tokenizer.json").write_text("{}")
            (root / "chat_template.jinja").write_text("{{ messages }}")
            (root / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "tokenizer_class": "TokenizersBackend",
                        "extra_special_tokens": ["<one>"],
                    }
                )
            )
            sanitize_tokenizer_config(directory)
            config = json.loads((root / "tokenizer_config.json").read_text())
            self.assertEqual(config["tokenizer_class"], "PreTrainedTokenizerFast")
            self.assertEqual(config["extra_special_tokens"], {"<one>": "<one>"})
            self.assertEqual(config["chat_template"], "{{ messages }}")


class RewardFunctionsTest(unittest.TestCase):
    def test_grpo_rewards_are_written_without_shell_evaluation(self):
        dataset_type = {
            "field_prompt": "prompt",
            "reward_functions": [
                {
                    "reward_func": "def reward(completions): return [1]",
                    "reward_weight": 1.0,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "rewards.json"
            self.assertTrue(write_reward_functions(json.dumps(dataset_type), str(output)))
            self.assertEqual(
                json.loads(output.read_text()),
                dataset_type["reward_functions"],
            )

    def test_absent_grpo_rewards_do_not_create_a_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "rewards.json"
            self.assertFalse(
                write_reward_functions('{"field_prompt":"prompt"}', str(output))
            )
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
