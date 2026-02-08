"""Initialize and manage a vLLM engine with multi-LoRA support."""

import logging
from typing import Any

from vllm import EngineArgs, LLMEngine, RequestOutput, SamplingParams
from vllm.lora.request import LoRARequest

from src.utils.config import LoRAConfig, ModelConfig, SamplingConfig

logger = logging.getLogger(__name__)


def build_engine_args(model_cfg: ModelConfig, lora_cfg: LoRAConfig) -> EngineArgs:
    """Construct vLLM EngineArgs from our config objects.

    Args:
        model_cfg: Base model configuration.
        lora_cfg: LoRA engine configuration.

    Returns:
        An EngineArgs instance ready to initialize the engine.
    """
    return EngineArgs(
        model=model_cfg.name,
        dtype=model_cfg.dtype,
        gpu_memory_utilization=model_cfg.gpu_memory_utilization,
        max_num_seqs=model_cfg.max_num_seqs,
        tensor_parallel_size=model_cfg.tensor_parallel_size,
        enable_lora=lora_cfg.enable,
        max_loras=lora_cfg.max_loras,
        max_lora_rank=lora_cfg.max_lora_rank,
        max_cpu_loras=lora_cfg.max_cpu_loras,
    )


def create_engine(model_cfg: ModelConfig, lora_cfg: LoRAConfig) -> LLMEngine:
    """Create and return an LLMEngine with LoRA support.

    Args:
        model_cfg: Base model configuration.
        lora_cfg: LoRA engine configuration.

    Returns:
        An initialized LLMEngine instance.
    """
    engine_args = build_engine_args(model_cfg, lora_cfg)
    logger.info(
        "Initializing engine with model=%s, max_loras=%d, max_lora_rank=%d",
        model_cfg.name,
        lora_cfg.max_loras,
        lora_cfg.max_lora_rank,
    )
    engine = LLMEngine.from_engine_args(engine_args)
    logger.info("Engine initialized successfully")
    return engine


def build_sampling_params(sampling_cfg: SamplingConfig, **overrides: Any) -> SamplingParams:
    """Build SamplingParams from config with optional overrides.

    Args:
        sampling_cfg: Default sampling configuration.
        **overrides: Parameter overrides (e.g., temperature=0.5).

    Returns:
        A SamplingParams instance.
    """
    params = {
        "temperature": sampling_cfg.temperature,
        "max_tokens": sampling_cfg.max_tokens,
        "top_p": sampling_cfg.top_p,
    }
    if sampling_cfg.top_k > 0:
        params["top_k"] = sampling_cfg.top_k
    params.update(overrides)
    return SamplingParams(**params)


def submit_requests(
    engine: LLMEngine,
    prompts: list[dict[str, Any]],
    sampling_params: SamplingParams,
    adapter_map: dict[str, LoRARequest] | None = None,
) -> None:
    """Submit a batch of prompts to the engine.

    Each prompt dict must have a "text" key and optionally an "adapter" key
    naming the LoRA adapter to use for that request.

    Args:
        engine: The initialized LLMEngine.
        prompts: List of prompt dicts with "text" and optional "adapter" keys.
        sampling_params: Sampling parameters for generation.
        adapter_map: Mapping of adapter names to LoRARequest objects.

    Example:
        >>> prompts = [
        ...     {"text": "Hello world", "adapter": "sql-lora"},
        ...     {"text": "What is AI?"},  # uses base model
        ... ]
        >>> submit_requests(engine, prompts, params, adapter_map)
    """
    adapter_map = adapter_map or {}

    for idx, prompt_entry in enumerate(prompts):
        text = prompt_entry["text"]
        adapter_name = prompt_entry.get("adapter")

        lora_request: LoRARequest | None = None
        if adapter_name:
            if adapter_name not in adapter_map:
                raise ValueError(
                    f"Request {idx} references unknown adapter '{adapter_name}'. "
                    f"Available: {list(adapter_map.keys())}"
                )
            lora_request = adapter_map[adapter_name]

        engine.add_request(
            request_id=str(idx),
            prompt=text,
            params=sampling_params,
            lora_request=lora_request,
        )
        adapter_label = adapter_name or "base-model"
        logger.debug("Submitted request %d [%s]: %.60s...", idx, adapter_label, text)

    logger.info("Submitted %d request(s) to the engine", len(prompts))


def run_engine(engine: LLMEngine) -> list[RequestOutput]:
    """Run the engine until all requests are complete.

    Args:
        engine: The LLMEngine with pending requests.

    Returns:
        List of RequestOutput objects for all completed requests.
    """
    finished_outputs: list[RequestOutput] = []

    while engine.has_unfinished_requests():
        step_outputs: list[RequestOutput] = engine.step()
        for output in step_outputs:
            if output.finished:
                finished_outputs.append(output)

    logger.info("Completed %d request(s)", len(finished_outputs))
    return finished_outputs
