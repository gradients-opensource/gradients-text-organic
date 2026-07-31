"""Regression tests for Qwen3.5 text-only SFT compatibility.

Run: ``python scripts/test_helpers/test_qwen35_compat.py``

The Transformers integration test is fully local. It is skipped when the
installed Transformers version does not yet expose ``Qwen3_5Config``.
"""

import inspect
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import SkipTest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_config_compat import (
    get_text_config,
    should_restore_architectures,
    supports_sequence_packing,
)


def test_qwen35_architectures_disable_sequence_packing():
    unsafe_architectures = (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
    )

    for architecture in unsafe_architectures:
        assert not supports_sequence_packing(architecture), architecture


def test_ordinary_qwen3_architectures_keep_sequence_packing():
    for architecture in ("Qwen3ForCausalLM", "Qwen3MoeForCausalLM", "qwen3"):
        assert supports_sequence_packing(architecture), architecture


def test_get_text_config_resolves_nested_text_config():
    nested = SimpleNamespace(
        model_type="qwen3_5_text",
        max_position_embeddings=4096,
    )
    wrapper = SimpleNamespace(model_type="qwen3_5", text_config=nested)

    assert get_text_config(wrapper) is nested


def test_get_text_config_uses_native_composite_config_accessor():
    nested = SimpleNamespace(model_type="qwen3_5_text")

    class CompositeConfig:
        def get_text_config(self, decoder=False):
            assert decoder is True
            return nested

    assert get_text_config(CompositeConfig()) is nested


def test_wrapper_to_text_projection_does_not_restore_architectures():
    original_config = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
    }
    trained_config = {
        "model_type": "qwen3_5_text",
        "architectures": ["Qwen3_5ForCausalLM"],
    }

    assert not should_restore_architectures(original_config, trained_config)


def test_same_model_type_alias_restores_original_architectures():
    original_config = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
    }
    trained_config = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForCausalLM"],
    }

    assert should_restore_architectures(original_config, trained_config)


def test_instruct_config_disables_qwen35_packing_end_to_end():
    import instruct_config

    train_info = {
        "model_name": "Qwen/Qwen3.5-0.8B",
        "model_path": "/nonexistent/qwen35",
        "output_dir": "/tmp/output",
        "request_path": "/tmp/request.json",
        "hours_to_complete": 2,
        "find_lk_lr": False,
        "baseline_stats": None,
        "reg_ratio": 1.0,
        "min_steps": 100,
    }
    with (
        patch.object(
            instruct_config,
            "get_model_architecture",
            return_value="qwen3_5forconditionalgeneration",
        ),
        patch.object(
            instruct_config,
            "get_model_num_params",
            return_value=800_000_000,
        ),
        patch.object(instruct_config, "get_gpu_count", return_value=1),
    ):
        result = instruct_config.get_training_json(train_info)

    assert "--packing False" in result["run_cmd"]
    assert result["train_request"]["packing_mode"] == "none"


def test_training_stack_is_pinned_to_qwen35_compatible_versions():
    repo_root = Path(__file__).resolve().parents[2]
    requirements = (repo_root / "scripts" / "training_requirements.txt").read_text()
    dockerfile = (repo_root / "dockerfiles" / "standalone-text-trainer.dockerfile").read_text()

    assert "transformers==5.14.1" in requirements
    assert "tokenizers==0.22.2" in requirements
    assert "peft==0.20.0" in requirements
    assert "bitsandbytes==0.46.1" in requirements
    assert "is_bitsandbytes_available" in dockerfile


def _tiny_qwen35_wrapper_config(config_class):
    """Build a wrapper config with one linear and one full-attention layer."""
    config = config_class(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 64,
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "use_cache": False,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000.0,
                "partial_rotary_factor": 1.0,
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
            },
        },
        vision_config={
            "depth": 1,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_heads": 2,
            "in_channels": 3,
            "patch_size": 2,
            "spatial_merge_size": 1,
            "temporal_patch_size": 1,
            "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        image_token_id=60,
        video_token_id=61,
        vision_start_token_id=62,
        vision_end_token_id=63,
    )
    config.architectures = ["Qwen3_5ForConditionalGeneration"]
    return config


def test_transformers_v5_qwen35_wrapper_projects_to_trainable_causal_lm():
    try:
        import transformers
        from transformers import AutoModelForCausalLM, Qwen3_5Config, Trainer
    except ImportError as exc:
        raise SkipTest(
            "installed Transformers does not provide Qwen3_5Config"
        ) from exc
    import torch

    transformers_major = int(transformers.__version__.split(".", maxsplit=1)[0])
    assert transformers_major >= 5
    assert "processing_class" in inspect.signature(Trainer).parameters

    torch.manual_seed(0)
    wrapper_config = _tiny_qwen35_wrapper_config(Qwen3_5Config)
    model = AutoModelForCausalLM.from_config(
        wrapper_config,
        attn_implementation="eager",
    )

    assert type(model).__name__ == "Qwen3_5ForCausalLM"
    assert model.config.model_type == "qwen3_5_text"

    input_ids = torch.tensor([[1, 4, 5, 6, 7, 2]], dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    model.train()
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=input_ids.clone(),
        use_cache=False,
    )

    assert outputs.loss is not None
    assert torch.isfinite(outputs.loss)
    outputs.loss.backward()
    assert any(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )

    with tempfile.TemporaryDirectory() as output_dir:
        model.save_pretrained(output_dir, safe_serialization=False)
        reloaded = AutoModelForCausalLM.from_pretrained(
            output_dir,
            local_files_only=True,
        )

    assert type(reloaded).__name__ == "Qwen3_5ForCausalLM"
    assert reloaded.config.model_type == "qwen3_5_text"
    assert reloaded.config.architectures == ["Qwen3_5ForCausalLM"]


if __name__ == "__main__":
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    passed = skipped = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
            passed += 1
        except SkipTest as exc:
            print(f"  SKIP  {test.__name__}: {exc}")
            skipped += 1
    print(f"\n{passed} passed, {skipped} skipped")
