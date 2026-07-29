#!/bin/bash
set -Eeuo pipefail

CURRENT_STAGE="startup"

log() {
    printf '%s [standalone-text] [%s] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$CURRENT_STAGE" "$*"
}

on_error() {
    local exit_code=$?
    local line_number=${1:-unknown}
    log "ERROR: pipeline failed at line ${line_number} with exit code ${exit_code}"
    log "ERROR: task_id=${TASK_ID:-unset} model=${MODEL:-unset}; upload was not attempted"
    exit "$exit_code"
}

trap 'on_error "$LINENO"' ERR

required_env=(
    TASK_ID MODEL TASK_TYPE DATASET DATASET_TYPE
    EXPECTED_REPO_NAME HOURS_TO_COMPLETE
)
for name in "${required_env[@]}"; do
    if [[ -z "${!name:-}" ]]; then
        log "ERROR: required environment variable ${name} is missing"
        exit 2
    fi
done

MODEL_PATH="/cache/models/${MODEL//\//--}"
DATASET_PATH="/cache/datasets/${TASK_ID}_train_data.json"
BASELINE_STATS_PATH="${BASELINE_STATS_PATH:-/cache/baseline_stats_${TASK_ID}.json}"
REWARD_FUNCTIONS_PATH="/cache/reward_functions_${TASK_ID}.json"
TRAIN_WORK_DIR="/workspace/scripts/datasets"
export BASELINE_STATS_PATH
# Surface training/tokenization prints and logger.info in container logs.
export SN56_VERBOSE="${SN56_VERBOSE:-1}"
export PYTHONUNBUFFERED=1

CURRENT_STAGE="download"
log "Downloading model and dataset"
python trainer_downloader.py \
    --task-id "$TASK_ID" \
    --model "$MODEL" \
    --task-type "$TASK_TYPE" \
    --dataset "$DATASET" \
    --file-format "${FILE_FORMAT:-s3}" \
    --num-samples "${MAX_DATA_SIZE:--1}"

if [[ ! -d "$MODEL_PATH" ]] || [[ ! -s "$MODEL_PATH/config.json" ]]; then
    log "ERROR: downloader did not produce a valid model directory at $MODEL_PATH"
    exit 3
fi
if [[ ! -s "$DATASET_PATH" ]]; then
    log "ERROR: downloader did not produce a non-empty dataset file at $DATASET_PATH"
    exit 3
fi

CURRENT_STAGE="baseline-prep"
log "Computing baseline statistics outside the training time budget (max_samples=${MODEL_PREP_MAX_SAMPLES:-1000})"
BASELINE_ARGS=(
    --task-id "$TASK_ID"
    --model "$MODEL_PATH"
    --training-data "$DATASET_PATH"
    --task-type "$TASK_TYPE"
    --output "$BASELINE_STATS_PATH"
)
if [[ "$TASK_TYPE" == "GrpoTask" ]]; then
    rm -f "$REWARD_FUNCTIONS_PATH"
    python -m core.reward_functions \
        --dataset-type "$DATASET_TYPE" \
        --output "$REWARD_FUNCTIONS_PATH"
    if [[ -s "$REWARD_FUNCTIONS_PATH" ]]; then
        BASELINE_ARGS+=(--reward-functions "$REWARD_FUNCTIONS_PATH")
    fi
fi
python -m model_prep.runner "${BASELINE_ARGS[@]}"

if [[ ! -s "$BASELINE_STATS_PATH" ]]; then
    log "ERROR: baseline prep did not produce a non-empty file at $BASELINE_STATS_PATH"
    exit 4
fi
log "Baseline statistics written to $BASELINE_STATS_PATH"

CURRENT_STAGE="training"
TRAIN_TIMEOUT_SECONDS=$(awk \
    -v hours="$HOURS_TO_COMPLETE" \
    'BEGIN { seconds = (hours * 3600) - 300; printf "%.0f", (seconds < 60 ? 60 : seconds) }')
# This is the one authoritative training deadline. Passing an absolute value
# keeps Python startup work and any child-process retries on the same clock as
# GNU timeout instead of granting each layer a fresh relative budget.
TRAIN_START_EPOCH=$(date +%s)
TRAIN_DEADLINE_EPOCH=$(( TRAIN_START_EPOCH + TRAIN_TIMEOUT_SECONDS ))
log "Starting training with timeout=${TRAIN_TIMEOUT_SECONDS}s, deadline_epoch=${TRAIN_DEADLINE_EPOCH}, max_steps=${MAX_STEPS:--1}, min_steps=${MIN_STEPS:-100}, retries=${RETRIES:-8}"

mkdir -p "$TRAIN_WORK_DIR"
timeout --signal=TERM --kill-after=60s "$TRAIN_TIMEOUT_SECONDS" \
    python -m text_trainer \
        --task-id "$TASK_ID" \
        --model "$MODEL" \
        --dataset "$DATASET" \
        --dataset-type "$DATASET_TYPE" \
        --task-type "$TASK_TYPE" \
        --file-format "${FILE_FORMAT:-s3}" \
        --hours-to-complete "$HOURS_TO_COMPLETE" \
        --training-deadline-epoch "$TRAIN_DEADLINE_EPOCH" \
        --expected-repo-name "$EXPECTED_REPO_NAME" \
        --max-data-size "${MAX_DATA_SIZE:--1}" \
        --max-steps "${MAX_STEPS:--1}" \
        --min-steps "${MIN_STEPS:-100}" \
        --retries "${RETRIES:-8}" \
        --reg-ratio "${REG_RATIO:-1.0}" \
        --baseline-stats "$BASELINE_STATS_PATH"

LOCAL_FOLDER="/app/checkpoints/${TASK_ID}/${EXPECTED_REPO_NAME}"
if [[ ! -d "$LOCAL_FOLDER" ]] || [[ -z "$(ls -A "$LOCAL_FOLDER")" ]]; then
    log "ERROR: training exited successfully but output is missing or empty: $LOCAL_FOLDER"
    exit 5
fi

if [[ "${SKIP_UPLOAD:-0}" == "1" ]]; then
    CURRENT_STAGE="complete"
    log "Local smoke mode requested; validated output at $LOCAL_FOLDER and skipped upload"
    exit 0
fi

CURRENT_STAGE="upload"
export LOCAL_FOLDER
export WANDB_LOGS_PATH="${WANDB_LOGS_PATH:-/cache/wandb_logs}"
log "Uploading validated training output from $LOCAL_FOLDER"
python hf_upload.py

CURRENT_STAGE="complete"
log "Download, baseline prep, training, and upload completed successfully"
