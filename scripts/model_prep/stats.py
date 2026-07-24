"""Baseline-only text statistics adapted from G.O.D model prep.

This module intentionally contains no augmentation, publishing, or remote model
loading. The caller supplies an already-loaded causal language model/tokenizer.
"""

import math
import random
import re
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from core.models.utility_models import TaskType
from model_prep.models import (
    BaselineStats,
    DpoBaselineStats,
    DpoDatasetStats,
    DpoTrainingDynamics,
    GrpoBaselineStats,
    GrpoDatasetStats,
    GrpoTrainingDynamics,
    InstructBaselineStats,
    InstructDatasetStats,
    InstructTrainingDynamics,
    LayerGroupWeightStats,
    SeqLengthDistribution,
    ThroughputStats,
    WeightStats,
)

LENGTH_SAMPLE_SIZE = 2_000
FORWARD_SAMPLE_SIZE = 1_000
BPB_SAMPLE_SIZE = 64
LENGTH_SAMPLE_SEED = 42
CONTENT_MAX_TOKENS = 2_048
NEAR_DUP_MAX_WORDS = 512
THROUGHPUT_TARGET_BATCH_TOKENS = 8_192
THROUGHPUT_WARMUP_STEPS = 1
THROUGHPUT_TIMED_STEPS = 3
THROUGHPUT_MIN_SEQ_LEN = 256
THROUGHPUT_MAX_SEQ_LEN = 2_048


def _extract_instruct_texts(records: list[dict]) -> list[tuple[str, str]]:
    result = []
    for record in records:
        prompt_parts = [
            str(record[key])
            for key in ("system", "instruct", "input")
            if record.get(key)
        ]
        prompt = " ".join(prompt_parts) or " ".join(str(v) for v in record.values())
        result.append((prompt, str(record.get("output", ""))))
    return result


def _extract_dpo_texts(records: list[dict]) -> list[tuple[str, str, str]]:
    return [
        (
            str(record.get("prompt", "")),
            str(record.get("chosen", "")),
            str(record.get("rejected", "")),
        )
        for record in records
    ]


def _extract_grpo_texts(records: list[dict]) -> list[str]:
    return [
        str(record.get("prompt", " ".join(str(v) for v in record.values())))
        for record in records
    ]


def _extract_chat_texts(records: list[dict]) -> list[tuple[str, str]]:
    """Extract (prompt, completion) pairs from ShareGPT or OpenAI chat records.

    Supported layouts:
    - ShareGPT: ``{"conversations": [{"from": "...", "value": "..."}, ...]}``
    - OpenAI: ``{"messages": [{"role": "...", "content": "..."}, ...]}``
    """
    result = []
    for record in records:
        conversations = record.get("conversations")
        if conversations is None:
            conversations = record.get("messages", [])
        if isinstance(conversations, str):
            result.append((conversations, ""))
            continue
        if not isinstance(conversations, list):
            result.append(("", ""))
            continue
        prompts, completions = [], []
        for turn in conversations:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("from", turn.get("role", ""))).lower()
            content = str(turn.get("value", turn.get("content", "")))
            if role in ("user", "human"):
                prompts.append(content)
            elif role in ("assistant", "gpt", "bot"):
                completions.append(content)
        result.append((" ".join(prompts), " ".join(completions)))
    return result


class SimpleTextDataset(Dataset):
    def __init__(self, texts: list[str], tokenizer, max_length: int = 512):
        self.encodings = []
        for text in texts:
            if text.strip():
                encoded = tokenizer(
                    text, truncation=True, max_length=max_length, return_tensors="pt"
                )
                self.encodings.append({key: value.squeeze(0) for key, value in encoded.items()})

    def __len__(self):
        return len(self.encodings)

    def __getitem__(self, index):
        return self.encodings[index]


def _make_seq_dist(lengths: list[int]) -> SeqLengthDistribution:
    values = np.array(lengths if lengths else [0])
    return SeqLengthDistribution(
        mean=float(np.mean(values)),
        p50=int(np.percentile(values, 50)),
        p95=int(np.percentile(values, 95)),
        p99=int(np.percentile(values, 99)),
        max=int(np.max(values)),
    )


def _token_lengths(texts: list[str], tokenizer) -> list[int]:
    return [len(tokenizer(text, truncation=False)["input_ids"]) for text in texts]


def _sample_for_lengths(records: list[dict]) -> tuple[list[dict], float]:
    if len(records) <= LENGTH_SAMPLE_SIZE:
        return records, 1.0
    return (
        random.Random(LENGTH_SAMPLE_SEED).sample(records, LENGTH_SAMPLE_SIZE),
        len(records) / LENGTH_SAMPLE_SIZE,
    )


def _get_model_device(model) -> torch.device:
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise RuntimeError("Loaded model has no materialized parameters")


def _count_unique_tokens(texts: list[str], tokenizer) -> int:
    unique: set[int] = set()
    for text in texts:
        unique.update(
            tokenizer(text, truncation=True, max_length=CONTENT_MAX_TOKENS)["input_ids"]
        )
    return len(unique)


def _compute_near_duplicate_rate(
    texts: list[str], num_perm: int = 128, threshold: float = 0.5
) -> float:
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        print("[stats] datasketch unavailable; near-duplicate rate omitted", flush=True)
        return float("nan")
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes = []
    for index, text in enumerate(texts):
        minhash = MinHash(num_perm=num_perm)
        for word in text.lower().split()[:NEAR_DUP_MAX_WORDS]:
            minhash.update(word.encode("utf-8"))
        minhashes.append(minhash)
        try:
            lsh.insert(str(index), minhash)
        except ValueError:
            pass
    duplicates = sum(
        1 for minhash in minhashes if len(lsh.query(minhash)) > 1
    )
    return duplicates / max(len(texts), 1)


def _compute_bits_per_byte(model, tokenizer, texts: list[str], device) -> float:
    """Estimate model cross-entropy bits per UTF-8 byte without remote assets."""
    texts = [text for text in texts if text.strip()]
    if not texts:
        return 0.0
    total_nats, total_bytes = 0.0, 0
    model.eval()
    with torch.no_grad():
        for text in texts:
            encoded = tokenizer(
                text, truncation=True, max_length=512, return_tensors="pt"
            ).to(device)
            output = model(**encoded, labels=encoded["input_ids"])
            predicted = max(encoded["input_ids"].shape[1] - 1, 1)
            total_nats += output.loss.item() * predicted
            total_bytes += len(text.encode("utf-8"))
    return (total_nats / math.log(2)) / max(total_bytes, 1)


LAYER_TYPE_PATTERNS = {
    "attention_qkv": [
        r"\.q_proj\.", r"\.k_proj\.", r"\.v_proj\.", r"\.c_attn\.",
        r"\.query\.", r"\.key\.", r"\.value\.", r"\.qkv\.",
        r"\.query_key_value\.",
    ],
    "attention_output": [
        r"\.o_proj\.", r"\.out_proj\.", r"\.attn\.c_proj\.",
        r"self_attn.*\.dense\.", r"self_attention.*\.dense\.",
    ],
    "ffn_up": [
        r"\.up_proj\.", r"\.gate_proj\.", r"\.c_fc\.", r"\.fc1\.",
        r"\.wi\.", r"\.dense_h_to_4h\.", r"\.gate\.", r"\.w1\.", r"\.w3\.",
    ],
    "ffn_down": [
        r"\.down_proj\.", r"\.mlp\.c_proj\.", r"\.fc2\.", r"\.wo\.",
        r"\.dense_4h_to_h\.", r"\.w2\.",
    ],
    "embedding": [r"embed_tokens\.", r"\.wte\.", r"word_embeddings\.", r"embed_in\."],
    "unembedding": [r"lm_head\.", r"embed_out\."],
    "layer_norm": [
        r"layernorm", r"layer_norm", r"\.ln_", r"\.norm\.", r"rmsnorm",
        r"\.ln_f\.", r"final_layer_norm",
    ],
}


def classify_layer(name: str) -> str:
    lowered = name.lower()
    for group, patterns in LAYER_TYPE_PATTERNS.items():
        if any(re.search(pattern, lowered) for pattern in patterns):
            return group
    return "other"


def compute_weight_stats(model) -> WeightStats:
    started = time.time()
    grouped: dict[str, list[str]] = defaultdict(list)
    for name, _ in model.named_parameters():
        grouped[classify_layer(name)].append(name)
    result = {}
    for group, names in grouped.items():
        sum_squares, maximum, count = 0.0, 0.0, 0
        for name in names:
            weight = model.get_parameter(name).data.detach().cpu().float()
            sum_squares += (weight**2).sum().item()
            maximum = max(maximum, weight.abs().max().item())
            count += weight.numel()
        result[group] = LayerGroupWeightStats(
            weight_rms=math.sqrt(sum_squares / max(count, 1)),
            weight_norm=math.sqrt(sum_squares),
            max_abs=maximum,
        )
    print(f"[stats] weight stats completed in {time.time() - started:.1f}s", flush=True)
    return WeightStats(by_group=result)


def _compute_base_training_dynamics(
    model, tokenizer, texts: list[str], device, max_length: int = 512
) -> dict:
    dataset = SimpleTextDataset(texts, tokenizer, max_length)
    if not dataset:
        raise ValueError("No non-empty text available for model statistics")
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    activations: dict[str, list[torch.Tensor]] = defaultdict(list)
    hooks = []

    def make_hook(name):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            if isinstance(tensor, torch.Tensor):
                activations[name].append(
                    torch.sqrt(torch.mean(tensor.float() ** 2)).detach()
                )
        return hook

    for name, module in model.named_modules():
        if not list(module.children()) and any(
            parameter.requires_grad for parameter in module.parameters(recurse=False)
        ):
            hooks.append(module.register_forward_hook(make_hook(name)))

    losses, entropies = [], []
    model.eval()
    try:
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch.get("attention_mask", torch.ones_like(input_ids)).to(device)
                output = model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=input_ids
                )
                losses.append(output.loss.float().cpu().item())
                logits = output.logits.float()
                probabilities = F.softmax(logits, dim=-1)
                entropy = -(probabilities * torch.log(probabilities + 1e-10)).sum(-1)
                mask = attention_mask.to(logits.device).float()
                value = (entropy * mask).sum().item() / max(mask.sum().item(), 1.0)
                if math.isfinite(value):
                    entropies.append(value)
    finally:
        for hook in hooks:
            hook.remove()

    loss_values = np.array(losses or [0.0])
    entropy_values = np.array(entropies or [0.0])
    return {
        "init_loss": float(np.mean(loss_values)),
        "init_loss_std": float(np.std(loss_values)),
        "activation_rms": {
            name: float(torch.stack(values).mean().item())
            for name, values in activations.items()
            if values
        },
        "output_entropy": float(np.mean(entropy_values)),
        "output_entropy_std": float(np.std(entropy_values)),
    }


def _tokenize_prompt_completion(tokenizer, prompt: str, completion: str):
    prompt_ids = tokenizer(
        prompt, add_special_tokens=True, truncation=False
    )["input_ids"]
    completion_ids = tokenizer(
        completion, add_special_tokens=False, truncation=False
    )["input_ids"]
    combined = (prompt_ids + completion_ids)[:512]
    return torch.tensor([combined], dtype=torch.long), min(len(prompt_ids), len(combined))


def _compute_masked_loss(model, tokenizer, prompts, completions, device) -> float:
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for prompt, completion in zip(prompts, completions):
            if not completion.strip():
                continue
            input_ids, prompt_length = _tokenize_prompt_completion(
                tokenizer, prompt, completion
            )
            input_ids = input_ids.to(device)
            labels = input_ids.clone()
            labels[0, :prompt_length] = -100
            loss = model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                labels=labels,
            ).loss.item()
            if math.isfinite(loss):
                total, count = total + loss, count + 1
    return total / max(count, 1)


def _compute_log_probs(model, tokenizer, prompts, completions, device) -> list[float]:
    result = []
    model.eval()
    with torch.no_grad():
        for prompt, completion in zip(prompts, completions):
            if not completion.strip():
                continue
            input_ids, prompt_length = _tokenize_prompt_completion(
                tokenizer, prompt, completion
            )
            input_ids = input_ids.to(device)
            logits = model(input_ids=input_ids).logits[0]
            targets = input_ids[0, prompt_length:]
            if not len(targets):
                continue
            token_log_probs = F.log_softmax(
                logits[prompt_length - 1 : -1], dim=-1
            ).gather(1, targets.unsqueeze(1))
            result.append(token_log_probs.mean().item())
    return result


def _shared_dataset_values(model, tokenizer, texts, lengths, records, scale, device):
    unique_tokens = _count_unique_tokens(texts, tokenizer)
    vocab_size = len(tokenizer)
    return {
        "total_tokens": int(sum(lengths) * scale),
        "num_records": len(records),
        "seq_length_distribution": _make_seq_dist(lengths),
        "near_duplicate_rate": _compute_near_duplicate_rate(texts),
        "bits_per_byte": _compute_bits_per_byte(
            model, tokenizer, texts[:BPB_SAMPLE_SIZE], device
        ),
        "vocab_size": vocab_size,
        "unique_tokens_in_data": unique_tokens,
        "vocab_coverage_ratio": unique_tokens / max(vocab_size, 1),
    }


def _compute_instruct_stats(
    model, tokenizer, records, device, max_samples, text_extractor=None
):
    extractor = text_extractor or _extract_instruct_texts
    sampled, scale = _sample_for_lengths(records)
    pairs = extractor(sampled)
    all_prompts, all_completions = zip(*pairs)
    prompt_lengths = _token_lengths(list(all_prompts), tokenizer)
    completion_lengths = _token_lengths(list(all_completions), tokenizer)
    pairs = pairs[:max_samples]
    prompts, completions = zip(*pairs)
    texts = [f"{prompt} {completion}" for prompt, completion in pairs]
    shared = _shared_dataset_values(
        model,
        tokenizer,
        texts,
        [a + b for a, b in zip(prompt_lengths, completion_lengths)],
        records,
        scale,
        device,
    )
    dataset = InstructDatasetStats(
        **shared,
        prompt_tokens=int(sum(prompt_lengths) * scale),
        completion_tokens=int(sum(completion_lengths) * scale),
        completion_length_distribution=_make_seq_dist(completion_lengths),
    )
    dynamics = _compute_base_training_dynamics(model, tokenizer, texts, device)
    training = InstructTrainingDynamics(
        **dynamics,
        masked_completion_loss=_compute_masked_loss(
            model, tokenizer, prompts, completions, device
        ),
    )
    return InstructBaselineStats(
        dataset=dataset, weights=compute_weight_stats(model), training=training
    )


def _compute_dpo_stats(model, tokenizer, records, device, max_samples):
    sampled, scale = _sample_for_lengths(records)
    triples = _extract_dpo_texts(sampled)
    all_prompts, all_chosen, all_rejected = zip(*triples)
    prompt_lengths = _token_lengths(list(all_prompts), tokenizer)
    chosen_lengths = _token_lengths(list(all_chosen), tokenizer)
    rejected_lengths = _token_lengths(list(all_rejected), tokenizer)
    triples = triples[:max_samples]
    prompts, chosen, rejected = zip(*triples)
    texts = [f"{prompt} {answer}" for prompt, answer in zip(prompts, chosen)]
    shared = _shared_dataset_values(
        model,
        tokenizer,
        list(prompts) + list(chosen) + list(rejected),
        [a + b for a, b in zip(prompt_lengths, chosen_lengths)],
        records,
        scale,
        device,
    )
    shared["total_tokens"] = int(
        (sum(prompt_lengths) + sum(chosen_lengths) + sum(rejected_lengths))
        * scale
    )
    dataset = DpoDatasetStats(
        **shared,
        prompt_tokens=int(sum(prompt_lengths) * scale),
        chosen_tokens=int(sum(chosen_lengths) * scale),
        rejected_tokens=int(sum(rejected_lengths) * scale),
        chosen_length_distribution=_make_seq_dist(chosen_lengths),
        rejected_length_distribution=_make_seq_dist(rejected_lengths),
        chosen_rejected_length_ratio=float(
            np.median(
                [
                    chosen_length / rejected_length if rejected_length else 1.0
                    for chosen_length, rejected_length in zip(
                        chosen_lengths, rejected_lengths
                    )
                ]
            )
        ),
    )
    dynamics = _compute_base_training_dynamics(model, tokenizer, texts, device)
    chosen_probs = _compute_log_probs(model, tokenizer, prompts, chosen, device)
    rejected_probs = _compute_log_probs(model, tokenizer, prompts, rejected, device)
    mean_chosen = float(np.mean(chosen_probs)) if chosen_probs else 0.0
    mean_rejected = float(np.mean(rejected_probs)) if rejected_probs else 0.0
    return DpoBaselineStats(
        dataset=dataset,
        weights=compute_weight_stats(model),
        training=DpoTrainingDynamics(
            **dynamics,
            ref_log_prob_chosen=mean_chosen,
            ref_log_prob_rejected=mean_rejected,
            implicit_reward_gap=mean_chosen - mean_rejected,
        ),
    )


def _generate_completions(model, tokenizer, prompts, device) -> list[str]:
    result = []
    model.eval()
    for prompt in prompts:
        encoded = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=256
        ).to(device)
        with torch.no_grad():
            output = model.generate(
                **encoded, max_new_tokens=50, do_sample=True, temperature=0.7
            )
        result.append(
            tokenizer.decode(
                output[0][encoded["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
        )
    return result


def _compute_grpo_stats(
    model, tokenizer, records, device, max_samples, reward_functions=None
):
    sampled, scale = _sample_for_lengths(records)
    all_prompts = _extract_grpo_texts(sampled)
    prompt_lengths = _token_lengths(all_prompts, tokenizer)
    prompts = all_prompts[:max_samples]
    shared = _shared_dataset_values(
        model, tokenizer, prompts, prompt_lengths, records, scale, device
    )
    dataset = GrpoDatasetStats(
        **shared,
        prompt_tokens=int(sum(prompt_lengths) * scale),
        prompt_length_distribution=_make_seq_dist(prompt_lengths),
    )
    dynamics = _compute_base_training_dynamics(model, tokenizer, prompts, device)
    reward_scores = {}
    if reward_functions:
        completions = _generate_completions(
            model, tokenizer, prompts[:10], device
        )
        for reward in reward_functions:
            source = reward.get("reward_func") if isinstance(reward, dict) else str(reward)
            name_match = re.match(r"def\s+(\w+)", source.strip()) if source else None
            name = name_match.group(1) if name_match else "reward"
            namespace = {}
            exec(source, namespace)  # noqa: S102 - task-provided reward source
            functions = [
                value
                for key, value in namespace.items()
                if key != "__builtins__" and callable(value)
            ]
            if not functions:
                raise ValueError(f"Reward function {name!r} defines no callable")
            reward_scores[name] = float(np.mean(functions[0](completions)))
    return GrpoBaselineStats(
        dataset=dataset,
        weights=compute_weight_stats(model),
        training=GrpoTrainingDynamics(
            **dynamics, baseline_reward_scores=reward_scores
        ),
    )


def measure_training_throughput(
    model, device, seq_len: int, vocab_size: int
) -> ThroughputStats | None:
    seq_len = min(max(int(seq_len), THROUGHPUT_MIN_SEQ_LEN), THROUGHPUT_MAX_SEQ_LEN)
    micro_batch = max(1, THROUGHPUT_TARGET_BATCH_TOKENS // seq_len)
    was_training = model.training
    model.train()

    def step(batch_size):
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
        output = model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            labels=input_ids,
        )
        output.loss.backward()
        model.zero_grad(set_to_none=True)

    try:
        while micro_batch:
            try:
                for _ in range(THROUGHPUT_WARMUP_STEPS):
                    step(micro_batch)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                started = time.time()
                for _ in range(THROUGHPUT_TIMED_STEPS):
                    step(micro_batch)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = max(time.time() - started, 1e-6)
                return ThroughputStats(
                    tokens_per_sec=(
                        micro_batch
                        * seq_len
                        * THROUGHPUT_TIMED_STEPS
                        / elapsed
                    ),
                    seq_len=seq_len,
                    micro_batch_size=micro_batch,
                    n_gpus=torch.cuda.device_count() if torch.cuda.is_available() else 0,
                    gpu_name=(
                        torch.cuda.get_device_name(0)
                        if torch.cuda.is_available()
                        else ""
                    ),
                )
            except torch.cuda.OutOfMemoryError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                micro_batch //= 2
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)
    return None


def compute_text_stats(
    model,
    tokenizer,
    data_records: list[dict],
    task_type: TaskType = TaskType.INSTRUCTTEXTTASK,
    max_samples: int = FORWARD_SAMPLE_SIZE,
    reward_functions=None,
) -> BaselineStats:
    """Compute current baseline stats for a supported text task."""
    if not data_records:
        raise ValueError("Training dataset contains no records")
    if max_samples < 1:
        raise ValueError("max_samples must be positive")
    device = _get_model_device(model)
    if task_type == TaskType.CHATTASK:
        stats = _compute_instruct_stats(
            model,
            tokenizer,
            data_records,
            device,
            max_samples,
            text_extractor=_extract_chat_texts,
        )
    elif task_type == TaskType.DPOTASK:
        stats = _compute_dpo_stats(
            model, tokenizer, data_records, device, max_samples
        )
    elif task_type == TaskType.GRPOTASK:
        stats = _compute_grpo_stats(
            model,
            tokenizer,
            data_records,
            device,
            max_samples,
            reward_functions,
        )
    elif task_type == TaskType.INSTRUCTTEXTTASK:
        stats = _compute_instruct_stats(
            model, tokenizer, data_records, device, max_samples
        )
    else:
        raise ValueError(f"Unsupported text task type: {task_type}")
    distribution = stats.dataset.seq_length_distribution
    packed_length = max(distribution.p95, 2 * distribution.p50)
    stats.throughput = measure_training_throughput(
        model, device, packed_length, model.config.vocab_size
    )
    return stats
