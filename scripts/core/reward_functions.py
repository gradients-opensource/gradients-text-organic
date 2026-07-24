"""Safely extract GRPO reward functions from a serialized dataset type."""

import argparse
import json
import os
import tempfile
from pathlib import Path


def write_reward_functions(dataset_type_json: str, output_path: str) -> bool:
    dataset_type = json.loads(dataset_type_json)
    if not isinstance(dataset_type, dict):
        raise TypeError("GRPO DATASET_TYPE must be a JSON object")
    reward_functions = dataset_type.get("reward_functions")
    if not reward_functions:
        return False
    if not isinstance(reward_functions, list):
        raise TypeError("GRPO reward_functions must be a JSON list")

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(reward_functions, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-type", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_reward_functions(args.dataset_type, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
