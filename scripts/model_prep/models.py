"""Text-only Pydantic schemas used by baseline model preparation."""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Discriminator, Tag


class SeqLengthDistribution(BaseModel):
    mean: float
    p50: int
    p95: int
    p99: int
    max: int


class LayerGroupWeightStats(BaseModel):
    weight_rms: float
    weight_norm: float
    max_abs: float


class WeightStats(BaseModel):
    by_group: dict[str, LayerGroupWeightStats]


class DatasetStatsBase(BaseModel):
    total_tokens: int
    num_records: int = 0
    seq_length_distribution: SeqLengthDistribution
    near_duplicate_rate: float
    bits_per_byte: float | None = None
    vocab_size: int
    unique_tokens_in_data: int = 0
    vocab_coverage_ratio: float = 0.0


class InstructDatasetStats(DatasetStatsBase):
    prompt_tokens: int
    completion_tokens: int
    completion_length_distribution: SeqLengthDistribution


class DpoDatasetStats(DatasetStatsBase):
    prompt_tokens: int
    chosen_tokens: int
    rejected_tokens: int
    chosen_length_distribution: SeqLengthDistribution
    rejected_length_distribution: SeqLengthDistribution
    chosen_rejected_length_ratio: float


class GrpoDatasetStats(DatasetStatsBase):
    prompt_tokens: int
    prompt_length_distribution: SeqLengthDistribution


class TrainingDynamicsBase(BaseModel):
    init_loss: float
    init_loss_std: float = 0.0
    activation_rms: dict[str, float]
    output_entropy: float
    output_entropy_std: float = 0.0


class InstructTrainingDynamics(TrainingDynamicsBase):
    masked_completion_loss: float


class DpoTrainingDynamics(TrainingDynamicsBase):
    ref_log_prob_chosen: float
    ref_log_prob_rejected: float
    implicit_reward_gap: float


class GrpoTrainingDynamics(TrainingDynamicsBase):
    baseline_reward_scores: dict[str, float]


class ThroughputStats(BaseModel):
    tokens_per_sec: float
    seq_len: int
    micro_batch_size: int
    n_gpus: int
    gpu_name: str = ""


class InstructBaselineStats(BaseModel):
    task_type: Literal["instruct"] = "instruct"
    dataset: InstructDatasetStats
    weights: WeightStats
    training: InstructTrainingDynamics
    throughput: ThroughputStats | None = None


class DpoBaselineStats(BaseModel):
    task_type: Literal["dpo"] = "dpo"
    dataset: DpoDatasetStats
    weights: WeightStats
    training: DpoTrainingDynamics
    throughput: ThroughputStats | None = None


class GrpoBaselineStats(BaseModel):
    task_type: Literal["grpo"] = "grpo"
    dataset: GrpoDatasetStats
    weights: WeightStats
    training: GrpoTrainingDynamics
    throughput: ThroughputStats | None = None


def _baseline_stats_discriminator(value) -> str:
    if isinstance(value, dict):
        return value.get("task_type", "instruct")
    return getattr(value, "task_type", "instruct")


BaselineStats = Annotated[
    Union[
        Annotated[InstructBaselineStats, Tag("instruct")],
        Annotated[DpoBaselineStats, Tag("dpo")],
        Annotated[GrpoBaselineStats, Tag("grpo")],
    ],
    Discriminator(_baseline_stats_discriminator),
]
