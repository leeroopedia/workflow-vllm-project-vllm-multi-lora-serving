"""Tests for configuration loading and validation."""

import tempfile
from pathlib import Path

import pytest
import yaml

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.config import AdapterSpec, load_config


def _write_config(tmp_path: Path, data: dict) -> Path:
    config_file = tmp_path / "test_config.yaml"
    config_file.write_text(yaml.dump(data))
    return config_file


def test_load_valid_config(tmp_path: Path) -> None:
    data = {
        "model": {"name": "test-model", "dtype": "float16"},
        "lora": {"enable": True, "max_loras": 2, "max_lora_rank": 8, "max_cpu_loras": 4},
        "adapters": [
            {"name": "adapter-a", "id": 1, "source": "/tmp/a"},
            {"name": "adapter-b", "id": 2, "source": "/tmp/b"},
        ],
        "sampling": {"temperature": 0.5, "max_tokens": 100},
    }
    config = load_config(_write_config(tmp_path, data))
    assert config.model.name == "test-model"
    assert config.lora.max_loras == 2
    assert len(config.adapters) == 2
    assert config.sampling.temperature == 0.5


def test_missing_config_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path.yaml")


def test_duplicate_adapter_id(tmp_path: Path) -> None:
    data = {
        "model": {"name": "test-model"},
        "lora": {"enable": True, "max_loras": 2, "max_lora_rank": 8, "max_cpu_loras": 4},
        "adapters": [
            {"name": "a", "id": 1, "source": "/tmp/a"},
            {"name": "b", "id": 1, "source": "/tmp/b"},
        ],
    }
    with pytest.raises(ValueError, match="Duplicate adapter id"):
        load_config(_write_config(tmp_path, data))


def test_duplicate_adapter_name(tmp_path: Path) -> None:
    data = {
        "model": {"name": "test-model"},
        "lora": {"enable": True, "max_loras": 2, "max_lora_rank": 8, "max_cpu_loras": 4},
        "adapters": [
            {"name": "same", "id": 1, "source": "/tmp/a"},
            {"name": "same", "id": 2, "source": "/tmp/b"},
        ],
    }
    with pytest.raises(ValueError, match="Duplicate adapter name"):
        load_config(_write_config(tmp_path, data))


def test_invalid_adapter_id(tmp_path: Path) -> None:
    data = {
        "model": {"name": "test-model"},
        "lora": {"enable": True, "max_loras": 1, "max_lora_rank": 8, "max_cpu_loras": 4},
        "adapters": [
            {"name": "bad", "id": 0, "source": "/tmp/a"},
        ],
    }
    with pytest.raises(ValueError, match="must be > 0"):
        load_config(_write_config(tmp_path, data))


def test_defaults(tmp_path: Path) -> None:
    data = {"model": {"name": "m"}}
    config = load_config(_write_config(tmp_path, data))
    assert config.sampling.temperature == 0.0
    assert config.sampling.max_tokens == 256
    assert config.lora.enable is True
