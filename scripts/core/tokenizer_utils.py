"""Tokenizer compatibility helpers used when merging LoRA adapters."""

import json
import os

from huggingface_hub import hf_hub_download


CHAT_TEMPLATE_FILE = "chat_template.jinja"
TOKENIZER_CONFIG_FILE = "tokenizer_config.json"


def read_chat_template(source: str, hf_token: str | None = None) -> str | None:
    if os.path.isdir(source):
        return _read_from_dir(source)
    return _read_from_hub(source, hf_token)


def _read_from_dir(source_dir: str) -> str | None:
    jinja_path = os.path.join(source_dir, CHAT_TEMPLATE_FILE)
    if os.path.isfile(jinja_path):
        with open(jinja_path, encoding="utf-8") as handle:
            template = handle.read().strip()
        if template:
            return template

    config_path = os.path.join(source_dir, TOKENIZER_CONFIG_FILE)
    if os.path.isfile(config_path):
        try:
            with open(config_path, encoding="utf-8") as handle:
                template = json.load(handle).get("chat_template")
        except (OSError, ValueError):
            return None
        if isinstance(template, (str, dict)) and template:
            return template
    return None


def _read_from_hub(source: str, hf_token: str | None) -> str | None:
    for filename in (CHAT_TEMPLATE_FILE, TOKENIZER_CONFIG_FILE):
        try:
            path = hf_hub_download(source, filename, token=hf_token)
            with open(path, encoding="utf-8") as handle:
                value = handle.read().strip() if filename == CHAT_TEMPLATE_FILE else json.load(handle).get("chat_template")
            if value:
                return value
        except Exception:
            continue
    return None


def ensure_chat_template(tokenizer, *candidates: str | dict | None) -> None:
    if getattr(tokenizer, "chat_template", None):
        return
    for candidate in candidates:
        if candidate:
            tokenizer.chat_template = candidate
            return


def sanitize_tokenizer_config(output_dir: str) -> None:
    config_path = os.path.join(output_dir, TOKENIZER_CONFIG_FILE)
    if not os.path.isfile(config_path):
        return
    with open(config_path, encoding="utf-8") as handle:
        config = json.load(handle)
    changed = False

    if config.get("tokenizer_class") == "TokenizersBackend":
        if os.path.isfile(os.path.join(output_dir, "tokenizer.json")):
            config["tokenizer_class"] = "PreTrainedTokenizerFast"
        else:
            config.pop("tokenizer_class")
        changed = True

    extra_tokens = config.get("extra_special_tokens")
    if isinstance(extra_tokens, list):
        config["extra_special_tokens"] = {
            token: token for token in extra_tokens if isinstance(token, str)
        }
        changed = True

    if not config.get("chat_template"):
        template = _read_from_dir(output_dir)
        if template:
            config["chat_template"] = template
            changed = True

    if changed:
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
            handle.write("\n")
