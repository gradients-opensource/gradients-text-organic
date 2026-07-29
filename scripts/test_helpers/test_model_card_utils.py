from pathlib import Path
from tempfile import TemporaryDirectory

from model_card_utils import normalize_model_card_base_model


def _write_readme(directory: str, content: str) -> Path:
    readme = Path(directory) / "README.md"
    readme.write_text(content, encoding="utf-8")
    return readme


def test_replaces_local_scalar_base_model_and_preserves_body():
    with TemporaryDirectory() as directory:
        readme = _write_readme(
            directory,
            """---
base_model: /cache/models/Qwen--Qwen3-32B
library_name: transformers
tags:
- generated_from_trainer
---
# Trained model
Body stays intact.
""",
        )

        assert normalize_model_card_base_model(readme, "Qwen/Qwen3-32B")
        assert readme.read_text(encoding="utf-8") == """---
base_model: "Qwen/Qwen3-32B"
library_name: transformers
tags:
- generated_from_trainer
---
# Trained model
Body stays intact.
"""


def test_collapses_base_model_list_to_source_model_id():
    with TemporaryDirectory() as directory:
        readme = _write_readme(
            directory,
            """---
base_model:
- /cache/models/one
- /cache/models/two
library_name: transformers
---
Model card
""",
        )

        assert normalize_model_card_base_model(readme, "org/source-model")
        assert readme.read_text(encoding="utf-8") == """---
base_model: "org/source-model"
library_name: transformers
---
Model card
"""


def test_readme_without_yaml_front_matter_is_unchanged():
    with TemporaryDirectory() as directory:
        readme = _write_readme(directory, "# Plain model card\n")

        assert not normalize_model_card_base_model(readme, "org/source-model")
        assert readme.read_text(encoding="utf-8") == "# Plain model card\n"


if __name__ == "__main__":
    test_replaces_local_scalar_base_model_and_preserves_body()
    test_collapses_base_model_list_to_source_model_id()
    test_readme_without_yaml_front_matter_is_unchanged()
