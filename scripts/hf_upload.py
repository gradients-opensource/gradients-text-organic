"""Upload a successfully trained standalone-text submission to Hugging Face."""

import os
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import validate_repo_id

from logging_utils import get_logger
from model_card_utils import normalize_model_card_base_model


logger = get_logger(__name__)
WEIGHT_SUFFIXES = (".safetensors", ".bin")


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _validate_submission(folder: Path) -> None:
    if not folder.is_dir():
        raise FileNotFoundError(f"Submission directory does not exist: {folder}")

    files = [path for path in folder.rglob("*") if path.is_file()]
    weight_files = [path for path in files if path.name.endswith(WEIGHT_SUFFIXES)]
    metadata_files = [
        path
        for path in files
        if path.name in {"config.json", "adapter_config.json"}
    ]
    if not weight_files:
        raise RuntimeError(
            f"Refusing upload: no model weight files were found under {folder}"
        )
    if not metadata_files:
        raise RuntimeError(
            f"Refusing upload: no config.json or adapter_config.json was found under {folder}"
        )

    logger.info(
        "Validated submission directory %s (%s files, %s weight files)",
        folder,
        len(files),
        len(weight_files),
    )


def main() -> None:
    hf_token = _required_env("HUGGINGFACE_TOKEN")
    hf_username = _required_env("HUGGINGFACE_USERNAME")
    repo_name = _required_env("EXPECTED_REPO_NAME")
    task_id = _required_env("TASK_ID")
    base_model_id = _required_env("MODEL")
    local_folder = Path(_required_env("LOCAL_FOLDER")).resolve()

    # Generated Trainer/Axolotl model cards may contain the downloaded local
    # model path. Hugging Face validates README YAML before accepting any files
    # and requires base_model to be a Hub repository ID.
    validate_repo_id(base_model_id)
    if normalize_model_card_base_model(
        local_folder / "README.md", base_model_id
    ):
        logger.info("Normalized README.md base_model metadata to %s", base_model_id)

    _validate_submission(local_folder)

    repo_id = f"{hf_username}/{repo_name}"
    logger.info("Creating or reusing Hugging Face repository %s", repo_id)
    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, exist_ok=True, private=False)
    logger.info("Uploading task %s output from %s to %s", task_id, local_folder, repo_id)
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(local_folder),
        commit_message=f"Upload task output {task_id}",
    )
    logger.info("Upload completed successfully: https://huggingface.co/%s", repo_id)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.exception("Hugging Face upload failed")
        raise
