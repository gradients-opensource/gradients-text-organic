import argparse
import asyncio
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from core.tokenizer_utils import ensure_chat_template, read_chat_template, sanitize_tokenizer_config
from core.utils import download_s3_file
import train_cst as cst


LORA_ADAPTER_CONFIG = "adapter_config.json"
MERGED_MODEL_MARKER = ".lora-merged-from"
WEIGHT_INDEX_SUFFIXES = (".bin.index.json", ".safetensors.index.json")
SUPPORTED_TASK_TYPES = (
    "InstructTextTask",
    "DpoTask",
    "GrpoTask",
    "ChatTask",
)
S3_FORMAT = "s3"
HF_FORMAT = "hf"
hf_api = HfApi()


@dataclass(frozen=True)
class RepoFileMetadata:
    path: str
    size: int | None


def _huggingface_token() -> str | None:
    return os.environ.get("HUGGINGFACE_TOKEN") or None


def _repo_file_metadata(repo_id: str, repo_type: str) -> tuple[RepoFileMetadata, ...]:
    files = []
    for entry in hf_api.list_repo_tree(
        repo_id=repo_id,
        repo_type=repo_type,
        recursive=True,
        token=_huggingface_token(),
    ):
        if not hasattr(entry, "size"):
            continue
        path = str(entry.path).removeprefix("./")
        parsed = PurePosixPath(path)
        if parsed.is_absolute() or ".." in parsed.parts:
            raise ValueError(f"Unsafe path returned for Hugging Face repository {repo_id}")
        files.append(RepoFileMetadata(path, entry.size))
    if not files:
        raise RuntimeError(f"Hugging Face repository {repo_id} contains no {repo_type} files")
    return tuple(files)


def _local_repo_path(root: Path, repo_path: str) -> Path:
    return root.joinpath(*PurePosixPath(repo_path).parts)


def _weight_index_references_exist(cache_path: Path) -> bool:
    for index_path in cache_path.rglob("*.index.json"):
        if not index_path.name.endswith(WEIGHT_INDEX_SUFFIXES):
            continue
        try:
            with index_path.open(encoding="utf-8") as handle:
                weight_map = json.load(handle).get("weight_map")
        except (AttributeError, json.JSONDecodeError, OSError):
            return False
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        for shard in set(weight_map.values()):
            if not isinstance(shard, str):
                return False
            parsed = PurePosixPath(shard)
            if parsed.is_absolute() or ".." in parsed.parts:
                return False
            if not any(
                candidate.is_file()
                for candidate in (
                    index_path.parent.joinpath(*parsed.parts),
                    cache_path.joinpath(*parsed.parts),
                )
            ):
                return False
    return True


def _snapshot_is_complete(cache_path: Path, files: tuple[RepoFileMetadata, ...]) -> bool:
    if not cache_path.is_dir():
        return False
    for repo_file in files:
        local_path = _local_repo_path(cache_path, repo_file.path)
        if not local_path.is_file() or local_path.is_symlink():
            return False
        if repo_file.size is not None and local_path.stat().st_size != repo_file.size:
            return False
        if repo_file.size is None and local_path.stat().st_size == 0:
            return False
    return _weight_index_references_exist(cache_path)


def _merged_model_is_complete(path: Path, repo_id: str) -> bool:
    marker = path / MERGED_MODEL_MARKER
    try:
        correct_source = marker.read_text(encoding="utf-8").strip() == repo_id
    except OSError:
        return False
    weights = tuple(path.glob("*.safetensors")) + tuple(path.glob("*.bin"))
    return (
        correct_source
        and (path / "config.json").is_file()
        and bool(weights)
        and all(weight.is_file() and weight.stat().st_size > 0 for weight in weights)
    )


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _promote_directory(download_path: Path, save_path: Path) -> None:
    if not os.path.lexists(save_path):
        os.rename(download_path, save_path)
        return
    backup = Path(tempfile.mkdtemp(prefix=f".{save_path.name}.backup-", dir=save_path.parent))
    backup.rmdir()
    os.rename(save_path, backup)
    try:
        os.rename(download_path, save_path)
    except BaseException:
        os.rename(backup, save_path)
        raise
    else:
        _remove_path(backup)


def _download_snapshot(repo_id: str, repo_type: str, save_path: Path) -> str:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = _repo_file_metadata(repo_id, repo_type)
    if _snapshot_is_complete(save_path, metadata):
        print(f"{repo_type.title()} cache is complete at {save_path}. Skipping download.", flush=True)
        return str(save_path)

    if os.path.lexists(save_path):
        print(f"{repo_type.title()} cache at {save_path} is incomplete. Replacing it safely.", flush=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{save_path.name}.download-", dir=save_path.parent))
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            local_dir=str(temporary),
            local_dir_use_symlinks=False,
            token=_huggingface_token(),
        )
        if not _snapshot_is_complete(temporary, metadata):
            raise RuntimeError(f"Hugging Face {repo_type} snapshot is incomplete for {repo_id}")
        _promote_directory(temporary, save_path)
    except BaseException:
        _remove_path(temporary)
        raise
    return str(save_path)


def _atomic_copy_json(source: str, destination: Path, data_size: int) -> None:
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
            with open(source, encoding="utf-8") as source_handle:
                data = json.load(source_handle)
            if data_size > 0:
                if not isinstance(data, list):
                    raise TypeError("--num-samples requires an S3 JSON dataset containing a list")
                data = data[:data_size]
                print(f"Truncated dataset to {data_size} samples", flush=True)
            json.dump(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


async def download_text_dataset(task_id, dataset_url, file_format, dataset_dir, data_size):
    os.makedirs(dataset_dir, exist_ok=True)
    if file_format == S3_FORMAT:
        input_data_path = Path(dataset_dir) / f"{task_id}_train_data.json"
        downloaded_path = await download_s3_file(dataset_url)
        _atomic_copy_json(downloaded_path, input_data_path, data_size)
        return str(input_data_path), file_format
    if file_format == HF_FORMAT:
        input_data_path = Path(dataset_dir) / dataset_url.replace("/", "--")
        return _download_snapshot(dataset_url, "dataset", input_data_path), file_format
    raise ValueError(f"Unsupported text dataset format: {file_format}")


def _detect_and_merge_lora(model_dir: str, repo_id: str) -> None:
    adapter_config_path = os.path.join(model_dir, LORA_ADAPTER_CONFIG)
    if not os.path.isfile(adapter_config_path):
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with open(adapter_config_path, encoding="utf-8") as handle:
        base_model_id = json.load(handle).get("base_model_name_or_path")
    if not base_model_id:
        print(f"WARNING: {LORA_ADAPTER_CONFIG} lacks base_model_name_or_path; skipping merge", flush=True)
        return

    token = _huggingface_token()
    chain: list[str] = []
    real_base = base_model_id
    for _ in range(10):
        try:
            remote_config = hf_hub_download(
                repo_id=real_base,
                filename=LORA_ADAPTER_CONFIG,
                token=token,
            )
            with open(remote_config, encoding="utf-8") as handle:
                parent = json.load(handle).get("base_model_name_or_path")
        except Exception:
            break
        if not parent:
            break
        chain.append(real_base)
        real_base = parent

    print(f"[downloader] LoRA chain base={real_base}, depth={len(chain)}", flush=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    common = {"token": token} if token else {}
    base_model = AutoModelForCausalLM.from_pretrained(
        real_base,
        torch_dtype=torch.float16,
        device_map=device,
        **common,
    )
    base_tokenizer = AutoTokenizer.from_pretrained(real_base, **common)

    def merge_adapter(model, adapter_source):
        try:
            tokenizer = AutoTokenizer.from_pretrained(adapter_source, **common)
        except Exception:
            tokenizer = base_tokenizer
        if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
            model.resize_token_embeddings(len(tokenizer))
        peft_model = PeftModel.from_pretrained(model, adapter_source, **common)
        return peft_model.merge_and_unload(safe_merge=False), tokenizer

    selected_tokenizer = base_tokenizer
    for adapter_repo in reversed(chain):
        base_model, selected_tokenizer = merge_adapter(base_model, adapter_repo)
    merged, top_tokenizer = merge_adapter(base_model, model_dir)
    if top_tokenizer is not base_tokenizer:
        selected_tokenizer = top_tokenizer
    if hasattr(merged, "_hf_peft_config_loaded"):
        merged._hf_peft_config_loaded = False

    merge_path = Path(tempfile.mkdtemp(prefix=f".{Path(model_dir).name}.merge-", dir=Path(model_dir).parent))
    try:
        merged.save_pretrained(merge_path, safe_serialization=True)
        target_tokenizer = selected_tokenizer if len(selected_tokenizer) >= len(base_tokenizer) else base_tokenizer
        ensure_chat_template(
            target_tokenizer,
            read_chat_template(model_dir, token),
            getattr(base_tokenizer, "chat_template", None),
        )
        target_tokenizer.save_pretrained(merge_path)
        sanitize_tokenizer_config(str(merge_path))
        (merge_path / MERGED_MODEL_MARKER).write_text(repo_id + "\n", encoding="utf-8")
        _promote_directory(merge_path, Path(model_dir))
    except BaseException:
        _remove_path(merge_path)
        raise
    finally:
        del base_model, merged
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"[downloader] LoRA merge complete -> {model_dir}", flush=True)


async def download_axolotl_base_model(repo_id: str, save_dir: str) -> str:
    model_path = Path(save_dir) / repo_id.replace("/", "--")
    if _merged_model_is_complete(model_path, repo_id):
        print(f"Merged model cache is complete at {model_path}. Skipping download.", flush=True)
        return str(model_path)
    _download_snapshot(repo_id, "model", model_path)
    _detect_and_merge_lora(str(model_path), repo_id)
    return str(model_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task-type", required=True, choices=SUPPORTED_TASK_TYPES)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--file-format", required=True, choices=(S3_FORMAT, HF_FORMAT))
    parser.add_argument("--num-samples", type=int, default=-1)
    return parser


async def main():
    args = build_parser().parse_args()
    os.makedirs(cst.CACHE_DATASETS_DIR, exist_ok=True)
    os.makedirs(cst.CACHE_MODELS_DIR, exist_ok=True)
    dataset_path, _ = await download_text_dataset(
        args.task_id,
        args.dataset,
        args.file_format,
        cst.CACHE_DATASETS_DIR,
        args.num_samples,
    )
    model_path = await download_axolotl_base_model(args.model, cst.CACHE_MODELS_DIR)
    print(f"Model path: {model_path}", flush=True)
    print(f"Dataset path: {dataset_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
