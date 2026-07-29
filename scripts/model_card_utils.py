"""Utilities for making generated Hugging Face model cards upload-safe."""

import json
import re
from pathlib import Path


_BASE_MODEL_KEY = re.compile(r"^base_model\s*:")
_YAML_LIST_ITEM = re.compile(r"^\s*-\s+")


def normalize_model_card_base_model(readme: Path, model_id: str) -> bool:
    """Replace generated ``base_model`` metadata with the source Hub model ID.

    Trainers often see only a downloaded path such as
    ``/cache/models/Qwen--Qwen3-32B`` and copy it into README front matter.
    Hugging Face rejects that local path during upload. The original MODEL
    value is the authoritative Hub ID and remains stable across all checkpoint
    copy/averaging paths.

    Returns ``True`` when the README was changed.
    """
    if not readme.is_file():
        return False

    original = readme.read_text(encoding="utf-8")
    lines = original.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return False

    closing_index = next(
        (index for index in range(1, len(lines)) if lines[index].strip() == "---"),
        None,
    )
    if closing_index is None:
        return False

    base_model_index = next(
        (
            index
            for index in range(1, closing_index)
            if _BASE_MODEL_KEY.match(lines[index])
        ),
        None,
    )
    if base_model_index is None:
        return False

    old_line = lines[base_model_index]
    newline = "\r\n" if old_line.endswith("\r\n") else "\n"
    replacement = f"base_model: {json.dumps(model_id, ensure_ascii=False)}{newline}"

    # A base_model may be represented as either a scalar or a YAML list. If it
    # is a list, remove its continuation items before inserting the canonical
    # scalar value.
    value = old_line.split(":", 1)[1].strip()
    end_index = base_model_index + 1
    if not value:
        while end_index < closing_index:
            candidate = lines[end_index]
            if _YAML_LIST_ITEM.match(candidate) or candidate[:1] in {" ", "\t"}:
                end_index += 1
                continue
            break

    lines[base_model_index:end_index] = [replacement]
    updated = "".join(lines)
    if updated == original:
        return False

    readme.write_text(updated, encoding="utf-8")
    return True
