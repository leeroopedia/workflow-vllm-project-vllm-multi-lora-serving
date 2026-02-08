"""Process and format engine outputs."""

import logging
from dataclasses import dataclass

from vllm import RequestOutput

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Structured result from a single generation request.

    Attributes:
        request_id: The unique request identifier.
        prompt: The original input prompt.
        generated_text: The model's generated output text.
        finish_reason: Why generation stopped ("stop" or "length").
        adapter_name: The LoRA adapter used, or None for the base model.
        num_tokens: Number of tokens generated.
    """

    request_id: str
    prompt: str | None
    generated_text: str
    finish_reason: str | None
    adapter_name: str | None
    num_tokens: int


def process_outputs(outputs: list[RequestOutput]) -> list[GenerationResult]:
    """Convert raw RequestOutput objects into structured GenerationResult objects.

    Args:
        outputs: List of RequestOutput from the engine.

    Returns:
        List of GenerationResult with extracted text and metadata.
    """
    results: list[GenerationResult] = []

    for output in outputs:
        if not output.outputs:
            logger.warning("Request %s returned no outputs", output.request_id)
            continue

        completion = output.outputs[0]
        adapter_name: str | None = None
        if completion.lora_request is not None:
            adapter_name = completion.lora_request.lora_name

        result = GenerationResult(
            request_id=output.request_id,
            prompt=output.prompt,
            generated_text=completion.text,
            finish_reason=completion.finish_reason,
            adapter_name=adapter_name,
            num_tokens=len(completion.token_ids),
        )
        results.append(result)

    return results


def print_results(results: list[GenerationResult]) -> None:
    """Print generation results in a readable format.

    Args:
        results: List of GenerationResult to display.
    """
    for result in results:
        adapter_label = result.adapter_name or "base-model"
        print("=" * 70)
        print(f"Request ID : {result.request_id}")
        print(f"Adapter    : {adapter_label}")
        print(f"Prompt     : {_truncate(result.prompt or '', 80)}")
        print(f"Output     : {result.generated_text}")
        print(f"Tokens     : {result.num_tokens}")
        print(f"Finish     : {result.finish_reason}")
    print("=" * 70)


def _truncate(text: str, max_len: int) -> str:
    """Truncate text for display."""
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."
