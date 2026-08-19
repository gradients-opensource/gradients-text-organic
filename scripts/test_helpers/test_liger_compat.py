import builtins
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from liger_compat import resolve_causal_lm_model_class


class FallbackModel:
    pass


def test_liger_disabled_uses_fallback_without_importing_liger():
    with patch.object(
        builtins,
        "__import__",
        side_effect=AssertionError("Liger should not be imported"),
    ):
        result = resolve_causal_lm_model_class(False, FallbackModel)

    assert result is FallbackModel


def test_incompatible_liger_uses_fallback_and_logs_reason():
    messages = []
    original_import = builtins.__import__

    def incompatible_liger_import(name, *args, **kwargs):
        if name.startswith("liger_kernel"):
            raise ImportError("cannot import name '_CONFIG_FOR_DOC'")
        return original_import(name, *args, **kwargs)

    with patch.object(builtins, "__import__", side_effect=incompatible_liger_import):
        result = resolve_causal_lm_model_class(
            True,
            FallbackModel,
            messages.append,
        )

    assert result is FallbackModel
    assert "_CONFIG_FOR_DOC" in messages[0]
