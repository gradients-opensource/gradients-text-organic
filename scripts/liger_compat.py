from typing import Callable, Optional, Type


def resolve_causal_lm_model_class(
    use_liger: bool,
    fallback_class: Type,
    logger: Optional[Callable[[str], None]] = None,
) -> Type:
    """Use Liger when available, otherwise fall back to Transformers safely."""
    if not use_liger:
        return fallback_class

    try:
        from liger_kernel.transformers import AutoLigerKernelForCausalLM

        return AutoLigerKernelForCausalLM
    except (ImportError, AttributeError) as exc:
        if logger is not None:
            logger(
                "Liger indisponível ou incompatível; usando "
                f"Transformers AutoModelForCausalLM: {exc}"
            )
        return fallback_class
