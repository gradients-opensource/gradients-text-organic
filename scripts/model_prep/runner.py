"""CLI for local, baseline-only text model preparation."""

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

from logging_utils import get_logger


logger = get_logger(__name__)
SUPPORTED_TASK_TYPES = (
    "InstructTextTask",
    "DpoTask",
    "GrpoTask",
    "ChatTask",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute baseline stats from an already-downloaded text model"
    )
    parser.add_argument("--task-id", required=True)
    parser.add_argument(
        "--model", required=True, help="Local model/tokenizer directory"
    )
    parser.add_argument(
        "--training-data", required=True, help="Local JSON training dataset"
    )
    parser.add_argument(
        "--task-type",
        required=True,
        choices=SUPPORTED_TASK_TYPES,
    )
    parser.add_argument(
        "--reward-functions",
        help="GRPO reward functions as a JSON string or local JSON file",
    )
    parser.add_argument(
        "--output",
        help="Output JSON path (default: /cache/baseline_stats_<task>.json)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=int(os.environ.get("MODEL_PREP_MAX_SAMPLES", "1000")),
        help="Maximum model-forward samples (smoke override: MODEL_PREP_MAX_SAMPLES)",
    )
    return parser


def load_json_argument(value: str, label: str) -> Any:
    path = Path(value)
    try:
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        return json.loads(value)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"{label} must be valid JSON or a readable local JSON file: {exc}"
        ) from exc


def load_training_records(path_value: str) -> list[dict]:
    path = Path(path_value)
    if not path.is_file():
        raise FileNotFoundError(f"Training data is not a local file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        for key in ("records", "data", "train"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    if not isinstance(payload, list):
        raise TypeError("Training data JSON must contain a list of records")
    if not payload:
        raise ValueError("Training data JSON contains no records")
    if not all(isinstance(record, dict) for record in payload):
        raise TypeError("Every training data record must be a JSON object")
    return payload


def load_reward_functions(value: str | None) -> list | None:
    if value is None:
        return None
    payload = load_json_argument(value, "reward functions")
    if isinstance(payload, dict) and "reward_functions" in payload:
        payload = payload["reward_functions"]
    if not isinstance(payload, list):
        raise TypeError("Reward functions JSON must contain a list")
    return payload


def load_local_model(model_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = Path(model_path)
    if not path.is_dir():
        raise FileNotFoundError(f"Model is not a local directory: {path}")
    common = {
        "local_files_only": True,
        "trust_remote_code": True,
    }
    tokenizer = AutoTokenizer.from_pretrained(str(path), **common)
    model = AutoModelForCausalLM.from_pretrained(
        str(path),
        device_map="auto",
        torch_dtype="auto",
        low_cpu_mem_usage=True,
        **common,
    )
    model.eval()
    return model, tokenizer


def sanitize_non_finite(value: Any) -> Any:
    """Recursively replace JSON-invalid NaN/Inf values with zero."""
    if isinstance(value, float):
        return value if math.isfinite(value) else 0.0
    if isinstance(value, dict):
        return {str(key): sanitize_non_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_non_finite(item) for item in value]
    return value


def atomic_write_json(path_value: str, payload: dict) -> None:
    destination = Path(path_value)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(
                payload,
                handle,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def run(args: argparse.Namespace) -> Path:
    if args.max_samples <= 0:
        raise ValueError("--max-samples must be greater than zero")

    stage = "model-load"
    logger.info("Baseline prep stage=%s status=started", stage)
    try:
        model, tokenizer = load_local_model(args.model)
        logger.info("Baseline prep stage=%s status=completed", stage)

        stage = "dataset-load"
        logger.info("Baseline prep stage=%s status=started", stage)
        records = load_training_records(args.training_data)
        reward_functions = load_reward_functions(args.reward_functions)
        logger.info(
            "Baseline prep stage=%s status=completed records=%s",
            stage,
            len(records),
        )

        stage = "stats"
        logger.info("Baseline prep stage=%s status=started", stage)
        from core.models.utility_models import TaskType
        from model_prep.stats import compute_text_stats

        stats = compute_text_stats(
            model=model,
            tokenizer=tokenizer,
            data_records=records,
            task_type=TaskType(args.task_type),
            max_samples=args.max_samples,
            reward_functions=reward_functions,
        )
        payload = sanitize_non_finite(stats.model_dump(mode="json"))
        logger.info("Baseline prep stage=%s status=completed", stage)

        stage = "write"
        destination = Path(
            args.output or f"/cache/baseline_stats_{args.task_id}.json"
        )
        logger.info(
            "Baseline prep stage=%s status=started path=%s",
            stage,
            destination,
        )
        atomic_write_json(str(destination), payload)
        logger.info(
            "Baseline prep stage=%s status=completed path=%s",
            stage,
            destination,
        )
        return destination
    except Exception:
        logger.exception(
            "Baseline prep stage=%s status=failed task_id=%s model=%s",
            stage,
            args.task_id,
            args.model,
        )
        raise


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except Exception:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
