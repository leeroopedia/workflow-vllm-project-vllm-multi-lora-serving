"""Configuration loading and validation for Multi-LoRA Serving."""

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Base model configuration."""

    name: str = "meta-llama/Llama-3.2-3B-Instruct"
    dtype: str = "auto"
    gpu_memory_utilization: float = 0.9
    max_num_seqs: int = 256
    tensor_parallel_size: int = 1


@dataclass
class LoRAConfig:
    """LoRA engine configuration."""

    enable: bool = True
    max_loras: int = 4
    max_lora_rank: int = 16
    max_cpu_loras: int = 8


@dataclass
class AdapterSpec:
    """Specification for a single LoRA adapter."""

    name: str
    id: int
    source: str  # HuggingFace repo ID or local path


@dataclass
class SamplingConfig:
    """Default sampling parameters."""

    temperature: float = 0.0
    max_tokens: int = 256
    top_p: float = 1.0
    top_k: int = -1


@dataclass
class ServingConfig:
    """Top-level configuration for the Multi-LoRA serving workflow."""

    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    adapters: list[AdapterSpec] = field(default_factory=list)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)


def load_config(config_path: str | Path) -> ServingConfig:
    """Load and validate a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        A validated ServingConfig instance.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the config contains invalid values.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    logger.info("Loaded config from %s", config_path)

    model_cfg = ModelConfig(**raw.get("model", {}))
    lora_cfg = LoRAConfig(**raw.get("lora", {}))
    sampling_cfg = SamplingConfig(**raw.get("sampling", {}))

    adapters = []
    for entry in raw.get("adapters", []):
        adapters.append(AdapterSpec(**entry))

    _validate(model_cfg, lora_cfg, adapters)

    return ServingConfig(
        model=model_cfg,
        lora=lora_cfg,
        adapters=adapters,
        sampling=sampling_cfg,
    )


def _validate(
    model: ModelConfig, lora: LoRAConfig, adapters: list[AdapterSpec]
) -> None:
    """Run basic validation on configuration values."""
    if not model.name:
        raise ValueError("model.name must be set")

    if lora.enable and lora.max_loras < 1:
        raise ValueError("lora.max_loras must be >= 1 when LoRA is enabled")

    seen_ids: set[int] = set()
    seen_names: set[str] = set()
    for adapter in adapters:
        if adapter.id < 1:
            raise ValueError(
                f"Adapter '{adapter.name}' has invalid id {adapter.id} (must be > 0)"
            )
        if adapter.id in seen_ids:
            raise ValueError(f"Duplicate adapter id: {adapter.id}")
        if adapter.name in seen_names:
            raise ValueError(f"Duplicate adapter name: {adapter.name}")
        seen_ids.add(adapter.id)
        seen_names.add(adapter.name)
