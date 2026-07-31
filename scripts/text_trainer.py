#!/usr/bin/env python3
"""
Standalone script for text model training (InstructText, DPO, and GRPO)
"""

import quiet_mode  # noqa: F401,E402 — competition log gate; must precede heavy imports
import argparse
import asyncio
import json
import os
import shutil
import copy
import subprocess
import sys
import uuid
import re
import time 
from collections import deque
from datetime import datetime

import yaml
from transformers import AutoTokenizer

from state_manager import set_state
import numpy as np


script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

import train_cst
from core.config.config_handler import create_dataset_entry
from core.config.config_handler import save_config
from core.config.config_handler import update_flash_attention
from core.dataset_utils import adapt_columns_for_dpo_dataset
from core.dataset_utils import adapt_columns_for_grpo_dataset
from core.models.utility_models import DpoDatasetType
from core.models.utility_models import FileFormat
from core.models.utility_models import GrpoDatasetType
from core.models.utility_models import InstructTextDatasetType
from core.models.utility_models import TaskType
import training_paths as train_paths
from instruct_config import get_training_json as get_instruct_training_json
from dpo_config import get_training_json as get_dpo_training_json
from grpo_config import get_training_json as get_grpo_training_json
import pathlib
from transformers import AutoConfig
import lr_utils
from logging_utils import get_logger
from deadline_utils import format_training_deadline, resolve_training_deadline
from model_config_compat import should_restore_architectures

logger = get_logger(__name__)


def run_cmd_with_log(cmd: str, log_context: str, env_vars: dict = None):
    """Run a child command and emit its combined output through the logger."""
    process_env = os.environ.copy()
    if env_vars:
        process_env.update(env_vars)

    process = subprocess.Popen(
        cmd,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=process_env,
    )

    output_lines = deque(
        maxlen=int(os.environ.get("CHILD_LOG_TAIL_LINES", "2000"))
    )
    for line in process.stdout:
        clean_line = line.rstrip()
        output_lines.append(clean_line)
        if clean_line:
            logger.info("[%s] %s", log_context, clean_line)

    return_code = process.wait()
    output = "\n".join(output_lines)
    if return_code != 0:
        logger.error(
            "[%s] command failed with exit code %s: %s\n"
            "Captured child output:\n%s",
            log_context,
            return_code,
            cmd,
            output or "<no output>",
        )
    else:
        logger.info("[%s] command completed successfully", log_context)
    return return_code, output


def replace_args_in_cmd(cmd: str, arg_name: str, arg_value: str):
    match = re.search(f"(?P<p>--{arg_name}(\s+)([^\s]+))(\s+)", cmd)
    if match:
        left_index = match.start("p")
        right_index = match.end("p")
        return cmd[:left_index] + f" --{arg_name} {arg_value} " + cmd[right_index:]
    else:
        return None


def extract_value_from_cmd(cmd: str, arg_name: str):
    match = re.search(f"(?P<p>--{arg_name}(\s+)(?P<value>[^\s]+))(\s+)", cmd)
    if match:
        return match.group("value")
    else:
        return None


def get_model_architecture(model_name: str) -> str:
    try:
        config = AutoConfig.from_pretrained(model_name)
        architectures = config.architectures
        if len(architectures) > 1:
            return "Multiple architectures"
        return architectures[0].strip().lower()
    except Exception as e:
        if "model type `gpt_oss`" in str(e):
            return "GptOssForCausalLM"
        return "Unknown"


def patch_submission_config(model_path: str, submission_dir: str):
    """Preserve valid architecture aliases in the submission config.json.

    Newer transformers versions alias some model classes on load (e.g.
    MistralForCausalLM -> LlamaForCausalLM). When save_pretrained writes
    the config, it uses the runtime class which may differ from the original.
    The validator's is_finetune check compares architectures and fails on mismatch.
    Multimodal-wrapper to text-only projections are intentionally not patched:
    restoring only the wrapper class would make the checkpoint unloadable.
    """
    sub_config_path = os.path.join(submission_dir, "config.json")
    base_config_path = os.path.join(model_path, "config.json")
    if not os.path.exists(sub_config_path) or not os.path.exists(base_config_path):
        return
    try:
        with open(base_config_path) as f:
            base_cfg = json.load(f)
        with open(sub_config_path) as f:
            sub_cfg = json.load(f)
        orig_arch = base_cfg.get("architectures")
        if should_restore_architectures(base_cfg, sub_cfg):
            print(f"[config-patch] Restoring architectures: {sub_cfg.get('architectures')} -> {orig_arch}", flush=True)
            sub_cfg["architectures"] = orig_arch
            with open(sub_config_path, "w") as f:
                json.dump(sub_cfg, f, indent=2)
        elif (
            base_cfg.get("model_type")
            and sub_cfg.get("model_type") == f"{base_cfg['model_type']}_text"
        ):
            print(
                "[config-patch] Keeping text-only architecture produced by "
                "AutoModelForCausalLM",
                flush=True,
            )
    except Exception as e:
        print(f"[config-patch] Warning: {e}", flush=True)


def is_openai_model(model_name: str) -> bool:
    architecture = get_model_architecture(model_name)
    if architecture.lower() == "gptossforcausallm":
        return True
    return False


OOM_ERROR = "torch.OutOfMemoryError: CUDA out of memory"
VLLM_OOM_ERROR = "ValueError: No available memory for the cache blocks"


def get_error_type(text: str):
    if OOM_ERROR in text:
        return OOM_ERROR
    elif VLLM_OOM_ERROR in text:
        return VLLM_OOM_ERROR
    else:
        return None


def extract_output_dir(train_cmd: str) -> str:
    match = re.search(r"--output_dir\s+(.*?)\s+", train_cmd)
    if match:
        return match.group(1)
    else:
        return None


def run_training(
    train_cmd: str,
    task_id: str,
    retries: int,
    task_type: str,
    expected_repo_name: str,
):
    previous_output = ""
    for i in range(retries):
        print(
            f"************* Training attempt {i+1}/{retries} for task {task_id}*************",
            flush=True,
        )
        if i > 0:  # there was something wrong so we will reduce the batch_size
            # first check if the training is OOM
            if previous_output:
                error_type = get_error_type(previous_output)
                if error_type == OOM_ERROR:
                    current_batch_size = extract_value_from_cmd(
                        train_cmd, "per_device_train_batch_size"
                    )
                    current_batch_size = int(current_batch_size)
                    if current_batch_size > 1:
                        new_batch_size = current_batch_size // 2
                        print(
                            f"Reducing batch size from {current_batch_size} to {new_batch_size}",
                            flush=True,
                        )
                        train_cmd = replace_args_in_cmd(
                            train_cmd,
                            "per_device_train_batch_size",
                            str(new_batch_size),
                        )
                        # print(f"New train command: {train_cmd}", flush=True)
                    else:
                        # batch_size=1 and still OOM — try halving max_length
                        # in the training request.  No re-tokenization needed:
                        # smart_truncate in MyDataset handles longer sequences.
                        request_path = extract_value_from_cmd(train_cmd, "request_path")
                        _did_reduce_maxlen = False
                        if request_path and os.path.exists(request_path):
                            try:
                                with open(request_path) as _f:
                                    _req = json.load(_f)
                                cur_maxlen = _req.get("train_request", {}).get("max_length")
                                if cur_maxlen is not None and cur_maxlen > 2048:
                                    # Halve max_length, floor at 2048
                                    new_maxlen = max(2048, cur_maxlen // 2)
                                    # Align to 64
                                    new_maxlen = ((new_maxlen + 63) // 64) * 64
                                    _req["train_request"]["max_length"] = new_maxlen
                                    with open(request_path, "w") as _f:
                                        json.dump(_req, _f, indent=4, ensure_ascii=False)
                                    print(
                                        f"[sn56][oom-fallback] max_length {cur_maxlen} -> {new_maxlen}",
                                        flush=True,
                                    )
                                    _did_reduce_maxlen = True
                            except Exception as e:
                                print(f"[sn56][oom-fallback] Failed to reduce max_length: {e}", flush=True)

                        if not _did_reduce_maxlen:
                            print(f"batch size is 1, cannot reduce further", flush=True)
                            if task_type == TaskType.GRPOTASK.value:
                                # disable vllm
                                train_cmd = replace_args_in_cmd(
                                    train_cmd, "use_vllm", "False"
                                )
                elif error_type == VLLM_OOM_ERROR:
                    if task_type == TaskType.GRPOTASK.value:
                        print(f"VLLM OOM error, disable VLLM", flush=True)
                        train_cmd = replace_args_in_cmd(train_cmd, "use_vllm", "False")

        training_env_vars = {
            "WANDB_MODE": "offline",
            "WANDB_RUN_ID": f"{task_id}_{expected_repo_name}",
            "WANDB_NAME": f"{task_id}_{expected_repo_name}",
        }

        return_code, previous_output = run_cmd_with_log(
            train_cmd,
            f"training task={task_id} attempt={i + 1}",
            env_vars=training_env_vars,
        )
        if return_code != 0:
            logger.error(
                "Training attempt %s/%s failed with exit code %s for task %s",
                i + 1,
                retries,
                return_code,
                task_id,
            )
        # check if training is successfully here so we can break the loop; if output_dir contains file: "successs.txt" return true
        output_dir = extract_value_from_cmd(train_cmd, "output_dir")
        if os.path.exists(os.path.join(output_dir, "success.txt")):
            return True
        time.sleep(5)
    return False


def patch_wandb_symlinks(base_dir: str):
    for root, _, files in os.walk(base_dir):
        for name in files:
            full_path = os.path.join(root, name)

            if os.path.islink(full_path):
                target_path = os.readlink(full_path)

                print(f"Symlink: {full_path} → {target_path}")
                try:
                    os.unlink(full_path)
                except Exception as e:
                    print(f"Failed to unlink {full_path}: {e}")
                    continue

                if os.path.exists(target_path):
                    print("Copying real file")
                    try:
                        shutil.copy(target_path, full_path)
                    except Exception as e:
                        print(f"Failed to copy: {e}")
                else:
                    print("Target not found, creating dummy")
                    pathlib.Path(full_path).touch()


def delete_poor_checkpoints(train_runs: list[dict]):
    lowest_loss = min([run["current_loss"] for run in train_runs])
    for run in train_runs:
        if run["current_loss"] > lowest_loss:
            if os.path.exists(run["output_dir"]):
                print(f"Deleting checkpoint {run['output_dir']} with loss {run['current_loss']}", flush=True)
                shutil.rmtree(run["output_dir"])


def get_log_scale(task_type: str):
    log_scale_map = {
        TaskType.INSTRUCTTEXTTASK.value: 0.18,
        TaskType.DPOTASK.value: 0.18,
        TaskType.GRPOTASK.value: 0.2,
        TaskType.CHATTASK.value: 0.18,
    }
    return log_scale_map[task_type]


def main():
    print("---STARTING TEXT TRAINING SCRIPT---", flush=True)
    parser = argparse.ArgumentParser(description="Text Model Training Script")
    parser.add_argument("--task-id", required=True, help="Task ID")
    parser.add_argument("--model", required=True, help="Model name or path")
    parser.add_argument(
        "--dataset", required=True, help="Dataset path or HF dataset name"
    )
    parser.add_argument(
        "--dataset-type", required=True, help="JSON string of dataset type config"
    )
    parser.add_argument(
        "--task-type",
        required=True,
        choices=["InstructTextTask", "DpoTask", "GrpoTask", "ChatTask"],
        help="Type of task",
    )
    parser.add_argument(
        "--file-format",
        required=False,
        choices=["csv", "json", "hf", "s3"],
        help="File format",
        default="s3",
    )
    parser.add_argument(
        "--hours-to-complete",
        type=float,
        required=True,
        help="Number of hours to complete the task",
    )
    parser.add_argument(
        "--training-deadline-epoch",
        type=int,
        default=None,
        help=(
            "Absolute Unix timestamp enforced by the outer training timeout. "
            "Direct invocations fall back to hours-to-complete minus five minutes."
        ),
    )
    parser.add_argument("--expected-repo-name", help="Expected repository name")
    parser.add_argument(
        "--max-data-size",
        type=int,
        help="Max data size to use for training",
        default=-1,
    )
    parser.add_argument(
        "--max-steps", type=int, help="Max steps to use for training", default=-1
    )
    parser.add_argument("--retries", type=int, help="Number of retries", default=8)
    parser.add_argument(
        "--min-steps", type=int, help="Min steps to use for training", default=100
    )

    parser.add_argument(
        "--reg-ratio", type=float, help="Reg ratio to use for training", default=1.0
    )
    parser.add_argument(
        "--baseline-stats",
        type=str,
        default=None,
        help="JSON string of baseline statistics from model-prep, or path to JSON file",
    )

    args = parser.parse_args()
    original_model_name = args.model
    original_task_type = args.task_type

    # Parse baseline stats from CLI arg, env var, or file path
    baseline_stats = None
    baseline_stats_raw = args.baseline_stats or os.environ.get("BASELINE_STATS_PATH") or os.environ.get("BASELINE_STATS")
    if baseline_stats_raw:
        try:
            if os.path.isfile(baseline_stats_raw):
                with open(baseline_stats_raw, "r") as f:
                    baseline_stats = json.load(f)
            else:
                baseline_stats = json.loads(baseline_stats_raw)
            print(f"Loaded baseline stats (task_type={baseline_stats.get('task_type', 'unknown')})", flush=True)
        except (json.JSONDecodeError, OSError) as e:
            print(f"Warning: failed to parse baseline stats: {e}", flush=True)

    for directory in train_cst.AXOLOTL_DIRECTORIES.values():
        os.makedirs(directory, exist_ok=True)
    try:
        dataset_type_dict = json.loads(args.dataset_type)
    except Exception as e:
        sys.exit(f"Error creating dataset type object: {e}")

    dataset_path = train_paths.get_text_dataset_path(args.task_id)
    submission_dir = train_paths.get_checkpoints_output_path(
        args.task_id, args.expected_repo_name
    )
    print(f"submission_dir: {submission_dir}", flush=True)
    if not os.path.exists(submission_dir):
        os.makedirs(submission_dir, exist_ok=True)

    output_dir = f"/workspace/scripts/soutputs/{args.task_id}"
    os.makedirs(output_dir, exist_ok=True)

    try:
        training_deadline = resolve_training_deadline(
            args.hours_to_complete,
            args.training_deadline_epoch,
        )
    except (OverflowError, OSError, ValueError) as e:
        parser.error(f"invalid training deadline: {e}")
    end_time = format_training_deadline(training_deadline)
    deadline_source = (
        "entrypoint" if args.training_deadline_epoch is not None else "fallback"
    )
    print(
        f"end_time: {end_time} UTC "
        f"(training_deadline_epoch={int(training_deadline.timestamp())}, "
        f"source={deadline_source})",
        flush=True,
    )

    ds_folder = "datasets"
    os.makedirs(ds_folder, exist_ok=True)
    request_path = os.path.join(ds_folder, f"training_request_{args.task_id}.json")
    model_path = str(train_paths.get_text_base_model_path(original_model_name))

    is_openai = False
    if is_openai_model(original_model_name):
        print("Upgrading python packages for openai model", flush=True)
        return_code, _ = run_cmd_with_log(
            "pip uninstall -y transformers && pip install transformers==4.55.0",
            "upgrade transformers",
        )
        if return_code != 0:
            raise RuntimeError("Failed to install the transformers version required by the model")
        # upgrade deepspeed
        return_code, _ = run_cmd_with_log(
            "pip uninstall -y deepspeed && pip install deepspeed==0.17.4",
            "upgrade deepspeed",
        )
        if return_code != 0:
            raise RuntimeError("Failed to install the deepspeed version required by the model")
        # install kernel
        return_code, _ = run_cmd_with_log(
            "pip install kernels==0.9.0", "install kernels"
        )
        if return_code != 0:
            raise RuntimeError("Failed to install kernels required by the model")
        is_openai = True

    train_info = {
        "model_name": original_model_name,
        "model_path": model_path,
        "task_id": args.task_id,
        "dataset": dataset_path,
        "hours_to_complete": args.hours_to_complete,
        "training_deadline_epoch": int(training_deadline.timestamp()),
        "expected_repo_name": args.expected_repo_name,
        "end_time": end_time,
        "dataset_type": dataset_type_dict,
        "submission_dir": submission_dir,
        "output_dir": output_dir,
        "adjust_batch_size": True,
        "request_path": request_path,
        "max_data_size": args.max_data_size,
        "max_steps": args.max_steps,
        "wandb_log_dir": train_cst.WANDB_LOGS_DIR,
        "min_steps": args.min_steps,
        "is_openai": is_openai,
        "reg_ratio": args.reg_ratio,
        "find_lk_lr": True,
        "checking_mode": "first_time",
        "baseline_stats": baseline_stats,
    }

    if (
        args.task_type == TaskType.INSTRUCTTEXTTASK.value
        or args.task_type == TaskType.CHATTASK.value
    ):
        train_info = get_instruct_training_json(train_info)
        tokenize_cmd = (
            f"/workspace/axo_py/bin/python tokenize_instruct.py {request_path}"
        )
        train_cmd = train_info["run_cmd"]

    elif args.task_type == TaskType.DPOTASK.value:
        train_info = get_dpo_training_json(train_info)
        tokenize_cmd = f"python tokenize_dpo.py {request_path}"
        train_cmd = train_info["run_cmd"]

    elif args.task_type == TaskType.GRPOTASK.value:
        train_info = get_grpo_training_json(train_info)
        tokenize_cmd = f"python tokenize_grpo.py {request_path}"
        train_cmd = train_info["run_cmd"]
    else:
        raise ValueError(f"Task type {args.task_type} not supported")

    
    with open(request_path, "w") as f:
        json.dump(train_info, f, indent=4, ensure_ascii=False)

    tokenize_return_code, _ = run_cmd_with_log(
        tokenize_cmd, f"tokenization task={args.task_id}"
    )
    if tokenize_return_code != 0:
        raise RuntimeError(
            f"Tokenization failed with exit code {tokenize_return_code}; "
            "the child-process output was emitted through the logger"
        )

    # Single training run — no multi-restart LR search.
    # LR is set by lr_finder (stats-based) in the config module.
    # In-process LR refinement happens inside train_instruct.py if needed.
    original_train_cmd = train_cmd
    train_success = False

    original_lr = extract_value_from_cmd(original_train_cmd, "learning_rate")
    print(f"[sn56] Bora. lr={original_lr}, tipo={args.task_type}", flush=True)

    # Set checking_mode=none — no multi-restart probing, go straight to full training
    c_train_info = copy.deepcopy(train_info)
    c_train_info["train_request"]["checking_mode"] = "none"

    run_output_dir = output_dir
    train_cmd = replace_args_in_cmd(original_train_cmd, "output_dir", run_output_dir)

    request_path = os.path.join(ds_folder, f"training_request_{args.task_id}.json")
    with open(request_path, "w") as f:
        json.dump(c_train_info, f, indent=4, ensure_ascii=False)

    train_cmd = replace_args_in_cmd(train_cmd, "request_path", request_path)

    cmd_lr = extract_value_from_cmd(train_cmd, "learning_rate")
    print(f"[sn56] Treino completo: lr={cmd_lr}", flush=True)

    state = {}
    state["mode"] = "finish"
    state["train"] = {
        "train_cmd": train_cmd,
        "lr": cmd_lr,
        "output_dir": run_output_dir,
        "start_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    set_state(state)

    success = run_training(
        train_cmd,
        args.task_id,
        args.retries,
        args.task_type,
        args.expected_repo_name,
    )

    if success:
        logger.info("Training completed successfully for task %s", args.task_id)
    else:
        logger.error(
            "Training failed for task %s after all %s attempt(s); "
            "child-process errors were emitted above",
            args.task_id,
            args.retries,
        )

    has_submission = os.path.isdir(submission_dir) and len(os.listdir(submission_dir)) >= 2
    if success and has_submission:
        print(f"Training successfully done for task {args.task_id}", flush=True)
        train_success = True
    elif success:
        logger.error(
            "Training reported success but submission directory is missing "
            "or incomplete: %s",
            submission_dir,
        )

    if not train_success:
        raise RuntimeError(
            f"Training failed for task {args.task_id}; refusing to create a "
            "noise fallback or continue to upload"
        )

    # Final safety net: patch config.json architectures in case the callback
    # did not run. See customized_trainer.py for the primary patch that runs
    # on every checkpoint copy.
    patch_submission_config(model_path, submission_dir)

    patch_wandb_symlinks(train_cst.WANDB_LOGS_DIR)


if __name__ == "__main__":
    main()
