"""Regression tests for cross-version TrainingArguments handling."""

import os
import sys
from types import SimpleNamespace


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training_args_compat import is_fsdp_enabled


def test_nullable_fsdp_is_treated_as_disabled():
    assert not is_fsdp_enabled(SimpleNamespace(fsdp=None))
    assert not is_fsdp_enabled(SimpleNamespace(fsdp=[]))
    assert not is_fsdp_enabled(SimpleNamespace())
    assert is_fsdp_enabled(SimpleNamespace(fsdp=["full_shard"]))


if __name__ == "__main__":
    test_nullable_fsdp_is_treated_as_disabled()
    print("nullable fsdp test passed")
