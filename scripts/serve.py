#!/usr/bin/env python3
"""
Run multi-LoRA inference using a YAML configuration file.

This script executes the full Multi-LoRA Serving workflow:
  1. Load configuration
  2. Download and register LoRA adapters
  3. Initialize the vLLM engine with LoRA support
  4. Submit prompts (with per-request adapter routing)
  5. Process and display outputs

Usage:
    python scripts/serve.py --config config/default.yaml
    python scripts/serve.py --config config/default.yaml --prompts prompts.yaml
    python scripts/serve.py --help
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

# Add project root to path so `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.engine.lora_engine import (
    build_sampling_params,
    create_engine,
    run_engine,
    submit_requests,
)
from src.engine.output_processor import print_results, process_outputs
from src.lora.adapter_manager import AdapterManager
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Default prompts used when no --prompts file is provided
DEFAULT_PROMPTS: list[dict[str, Any]] = [
    {
        "text": "A robot may not injure a human being",
    },
    {
        "text": (
            "[user] Write a SQL query to answer the question based on the "
            "table schema.\n\n"
            " context: CREATE TABLE table_name_74 (icao VARCHAR, airport VARCHAR)\n\n"
            " question: Name the ICAO for lilongwe international airport "
            "[/user] [assistant]"
        ),
        "adapter": "sql-lora",
    },
]


def load_prompts(prompts_path: str | None) -> list[dict[str, Any]]:
    """Load prompts from a YAML file or return defaults.

    The prompts file should be a YAML list of dicts, each with a "text" key
    and an optional "adapter" key.

    Args:
        prompts_path: Path to prompts YAML file, or None for defaults.

    Returns:
        List of prompt dicts.
    """
    if prompts_path is None:
        logger.info("No prompts file specified, using built-in defaults")
        return DEFAULT_PROMPTS

    path = Path(prompts_path)
    if not path.exists():
        raise FileNotFoundError(f"Prompts file not found: {path}")

    with open(path) as f:
        prompts = yaml.safe_load(f)

    if not isinstance(prompts, list):
        raise ValueError("Prompts file must contain a YAML list")

    logger.info("Loaded %d prompt(s) from %s", len(prompts), path)
    return prompts


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default=None,
        help="Path to YAML file containing prompts (optional)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Override sampling temperature",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Override max output tokens",
    )
    args = parser.parse_args()

    # Step 1: Load configuration
    logger.info("Loading configuration from %s", args.config)
    config = load_config(args.config)

    # Step 2: Prepare LoRA adapters
    logger.info("Preparing LoRA adapters...")
    adapter_mgr = AdapterManager()
    adapter_mgr.prepare_all(config.adapters)

    # Step 3: Initialize the engine
    logger.info("Initializing vLLM engine...")
    engine = create_engine(config.model, config.lora)

    # Step 4: Build sampling params and submit requests
    overrides: dict[str, Any] = {}
    if args.temperature is not None:
        overrides["temperature"] = args.temperature
    if args.max_tokens is not None:
        overrides["max_tokens"] = args.max_tokens

    sampling_params = build_sampling_params(config.sampling, **overrides)
    prompts = load_prompts(args.prompts)

    adapter_map = {name: adapter_mgr.get_request(name) for name in adapter_mgr.adapter_names}
    submit_requests(engine, prompts, sampling_params, adapter_map)

    # Step 5: Run and process outputs
    logger.info("Running inference...")
    raw_outputs = run_engine(engine)
    results = process_outputs(raw_outputs)
    print_results(results)

    logger.info("Done — %d result(s) generated", len(results))


if __name__ == "__main__":
    main()
