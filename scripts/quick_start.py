#!/usr/bin/env python3
"""
Minimal self-contained Multi-LoRA example.

This script demonstrates the core workflow in a single file without
YAML configuration. It is the fastest way to verify your setup works.

Usage:
    python scripts/quick_start.py
    python scripts/quick_start.py --model meta-llama/Llama-3.2-3B-Instruct
"""

import argparse
import logging
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from vllm import EngineArgs, LLMEngine, RequestOutput, SamplingParams
from vllm.lora.request import LoRARequest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="Base model HuggingFace ID (default: meta-llama/Llama-3.2-3B-Instruct)",
    )
    parser.add_argument(
        "--lora-repo",
        type=str,
        default="jeeejeee/llama32-3b-text2sql-spider",
        help="LoRA adapter HuggingFace repo ID",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Max tokens to generate (default: 128)",
    )
    args = parser.parse_args()

    # --- Step 1: Download the LoRA adapter ---
    logger.info("Downloading LoRA adapter from %s ...", args.lora_repo)
    lora_path = snapshot_download(repo_id=args.lora_repo)
    logger.info("Adapter downloaded to %s", lora_path)

    # --- Step 2: Initialize the engine with LoRA support ---
    logger.info("Initializing engine with model=%s ...", args.model)
    engine_args = EngineArgs(
        model=args.model,
        enable_lora=True,
        max_loras=2,
        max_lora_rank=16,
        max_cpu_loras=4,
        max_num_seqs=256,
    )
    engine = LLMEngine.from_engine_args(engine_args)

    # --- Step 3: Create LoRA requests ---
    sql_lora_1 = LoRARequest("sql-lora", 1, lora_path)
    sql_lora_2 = LoRARequest("sql-lora-copy", 2, lora_path)

    # --- Step 4: Submit mixed requests ---
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )

    prompts = [
        # Base model request (no adapter)
        ("A robot may not injure a human being", None),
        # LoRA adapter 1
        (
            "[user] Write a SQL query to answer the question based on the "
            "table schema.\n\n"
            " context: CREATE TABLE table_name_74 (icao VARCHAR, airport VARCHAR)\n\n"
            " question: Name the ICAO for lilongwe international airport "
            "[/user] [assistant]",
            sql_lora_1,
        ),
        # LoRA adapter 2 (same weights, different identity)
        (
            "[user] Write a SQL query to answer the question based on the "
            "table schema.\n\n"
            " context: CREATE TABLE employees (id INT, name VARCHAR, salary DECIMAL)\n\n"
            " question: Find all employees with salary above 50000 "
            "[/user] [assistant]",
            sql_lora_2,
        ),
    ]

    for idx, (prompt, lora_request) in enumerate(prompts):
        engine.add_request(
            request_id=str(idx),
            prompt=prompt,
            params=sampling_params,
            lora_request=lora_request,
        )

    # --- Step 5: Process outputs ---
    logger.info("Running inference on %d requests...", len(prompts))
    finished: list[RequestOutput] = []
    while engine.has_unfinished_requests():
        step_outputs = engine.step()
        for output in step_outputs:
            if output.finished:
                finished.append(output)

    for output in finished:
        completion = output.outputs[0]
        adapter = "base-model"
        if completion.lora_request is not None:
            adapter = completion.lora_request.lora_name
        print("=" * 60)
        print(f"Request   : {output.request_id}")
        print(f"Adapter   : {adapter}")
        print(f"Prompt    : {(output.prompt or '')[:80]}...")
        print(f"Generated : {completion.text}")
        print(f"Tokens    : {len(completion.token_ids)}")
    print("=" * 60)

    logger.info("Done!")


if __name__ == "__main__":
    main()
