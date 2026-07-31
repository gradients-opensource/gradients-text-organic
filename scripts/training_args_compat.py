"""Compatibility helpers for TrainingArguments across Transformers versions."""


def is_fsdp_enabled(training_args) -> bool:
    """Return whether FSDP is configured, including when ``fsdp`` is nullable."""
    return bool(getattr(training_args, "fsdp", None))
