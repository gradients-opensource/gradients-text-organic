"""Compatibility helpers for composite and text-only model configs."""


def get_text_config(config):
    """Return the decoder/text config for composite models when one exists."""
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        try:
            return getter(decoder=True)
        except (TypeError, ValueError):
            return getter()
    return getattr(config, "text_config", config)


def supports_sequence_packing(architecture: str) -> bool:
    """Whether the trainer's independent-sequence packing is safe.

    Qwen3.5 interleaves full-attention and recurrent Gated DeltaNet layers. The
    current packing implementation isolates attention segments, but it cannot
    reset recurrent state at an example boundary. Packing those models would
    therefore leak state between unrelated training examples.
    """
    normalized = str(architecture or "").strip().lower().replace("-", "_")
    return not normalized.startswith("qwen3_5")


def should_restore_architectures(
    original_config: dict, trained_config: dict
) -> bool:
    """Return whether an architecture-only checkpoint patch is valid.

    ``AutoModelForCausalLM`` intentionally projects some multimodal wrapper
    configs to a text-only causal LM. In that case the saved model type changes
    from ``<wrapper>`` to ``<wrapper>_text`` and restoring only the wrapper's
    architecture would create a config that claims to have weights it does not
    contain.
    """
    original_architectures = original_config.get("architectures")
    if not original_architectures:
        return False

    original_type = original_config.get("model_type")
    trained_type = trained_config.get("model_type")
    if original_type and trained_type == f"{original_type}_text":
        return False

    return trained_config.get("architectures") != original_architectures
