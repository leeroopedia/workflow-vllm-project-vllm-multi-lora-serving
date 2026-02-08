"""Manage LoRA adapter downloading and LoRARequest creation."""

import logging
from pathlib import Path

from huggingface_hub import snapshot_download

from vllm.lora.request import LoRARequest

from src.utils.config import AdapterSpec

logger = logging.getLogger(__name__)


class AdapterManager:
    """Downloads LoRA adapters and creates LoRARequest objects.

    This class handles resolving adapter sources (HuggingFace Hub repos or local
    directories) into local paths and constructing the LoRARequest objects that
    vLLM needs for per-request adapter routing.

    Example:
        >>> manager = AdapterManager()
        >>> spec = AdapterSpec(name="sql-lora", id=1, source="repo/lora-weights")
        >>> manager.prepare(spec)
        >>> lora_req = manager.get_request("sql-lora")
    """

    def __init__(self) -> None:
        self._adapters: dict[str, LoRARequest] = {}

    def prepare(self, spec: AdapterSpec) -> str:
        """Download (if needed) and register a LoRA adapter.

        Args:
            spec: Adapter specification with name, id, and source.

        Returns:
            Local filesystem path to the adapter weights.
        """
        local_path = self._resolve_source(spec.source)
        lora_request = LoRARequest(
            lora_name=spec.name,
            lora_int_id=spec.id,
            lora_path=local_path,
        )
        self._adapters[spec.name] = lora_request
        logger.info(
            "Registered adapter '%s' (id=%d) from %s",
            spec.name,
            spec.id,
            local_path,
        )
        return local_path

    def prepare_all(self, specs: list[AdapterSpec]) -> None:
        """Download and register all adapters from a list of specs.

        Args:
            specs: List of adapter specifications.
        """
        for spec in specs:
            self.prepare(spec)
        logger.info("Prepared %d adapter(s)", len(specs))

    def get_request(self, adapter_name: str) -> LoRARequest:
        """Get the LoRARequest for a registered adapter.

        Args:
            adapter_name: Name of the adapter as defined in the config.

        Returns:
            The LoRARequest instance for the named adapter.

        Raises:
            KeyError: If the adapter name has not been registered.
        """
        if adapter_name not in self._adapters:
            available = list(self._adapters.keys())
            raise KeyError(
                f"Adapter '{adapter_name}' not found. Available: {available}"
            )
        return self._adapters[adapter_name]

    @property
    def adapter_names(self) -> list[str]:
        """Return the names of all registered adapters."""
        return list(self._adapters.keys())

    @staticmethod
    def _resolve_source(source: str) -> str:
        """Resolve an adapter source to a local directory path.

        If the source is an existing local directory, return it directly.
        Otherwise, treat it as a HuggingFace Hub repo ID and download it.

        Args:
            source: A local path or HuggingFace repo ID.

        Returns:
            Absolute path to the adapter weights directory.
        """
        if Path(source).is_dir():
            logger.info("Using local adapter path: %s", source)
            return str(Path(source).resolve())

        logger.info("Downloading adapter from HuggingFace Hub: %s", source)
        local_path = snapshot_download(repo_id=source)
        return local_path
