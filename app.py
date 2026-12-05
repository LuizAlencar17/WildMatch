#!/usr/bin/env python3
"""
WildMatch: Unified CLI Application for Zero-Shot Wildlife Classification.

Usage:
    python3 app.py --dataset serengeti --image_type full --vlm blip --llm gemini-3.5-flash-lite

Available options:
    --dataset: serengeti, caltech, wcs
    --image_type: full, cropped
    --vlm: blip, clip
    --llm: gemini-3.5-flash-lite, gpt-4o-mini, none
"""

import sys
import argparse
from typing import List, Optional

from src.utils import load_env_file
from src.runner import (
    run_wildmatch,
    SUPPORTED_DATASETS,
    SUPPORTED_IMAGE_TYPES,
    SUPPORTED_VLMS,
    SUPPORTED_LLMS,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct argument parser with all supported options."""
    parser = argparse.ArgumentParser(
        description="WildMatch Unified CLI Application for Zero-Shot Wildlife Classification",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="serengeti",
        choices=SUPPORTED_DATASETS,
        help="Target wildlife dataset to evaluate (serengeti, caltech, wcs)",
    )
    parser.add_argument(
        "--image_type",
        type=str,
        default="full",
        choices=SUPPORTED_IMAGE_TYPES,
        help="Image type: full camera trap photo or cropped animal bbox",
    )
    parser.add_argument(
        "--vlm",
        type=str,
        default="blip",
        choices=SUPPORTED_VLMS,
        help="Visual foundation model for image modality (blip or clip)",
    )
    parser.add_argument(
        "--llm",
        type=str,
        default="gemini-3.5-flash-lite",
        choices=SUPPORTED_LLMS,
        help="Language / Multimodal model for text descriptions & embeddings (gemini-3.5-flash-lite, gpt-4o-mini, or none)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help="Number of images to evaluate (-1 or 0 for the entire dataset)",
    )
    parser.add_argument(
        "--n_captions",
        type=int,
        default=1,
        help="Number of captions generated per image for self-consistency",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Static weight for visual score (0.0 to 1.0). If omitted, dynamic entropy-based weighting is used.",
    )
    parser.add_argument(
        "--no_dynamic_alpha",
        action="store_true",
        help="Disable dynamic entropy-based alpha weighting and use static alpha instead",
    )
    parser.add_argument(
        "--blip_model",
        type=str,
        default="Salesforce/blip-itm-base-coco",
        help="HuggingFace model ID for BLIP",
    )
    parser.add_argument(
        "--clip_model",
        type=str,
        default="ViT-L/14",
        help="CLIP model variant",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Custom output CSV path for saving predictions (defaults to results/predictions/...)",
    )
    parser.add_argument(
        "--cache_descriptions",
        type=str,
        default=None,
        help="Optional path to precomputed caption descriptions JSON cache",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print verbose step-by-step logs for each image",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for repeatable dataset sampling",
    )

    return parser


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = build_parser()
    return parser.parse_args(args)


def main(args: Optional[List[str]] = None) -> int:
    """Execution entry point."""
    load_env_file()
    parsed = parse_args(args)

    try:
        accuracy, _ = run_wildmatch(
            dataset=parsed.dataset,
            image_type=parsed.image_type,
            vlm=parsed.vlm,
            llm=parsed.llm,
            samples=parsed.samples,
            n_captions=parsed.n_captions,
            alpha=parsed.alpha,
            use_dynamic_alpha=not parsed.no_dynamic_alpha,
            blip_model=parsed.blip_model,
            clip_model=parsed.clip_model,
            output_path=parsed.output,
            descriptions_cache_path=parsed.cache_descriptions,
            verbose=parsed.verbose,
            seed=parsed.seed,
        )
        return 0
    except KeyboardInterrupt:
        print("\n[!] Execution interrupted by user.")
        return 130
    except Exception as err:
        print(f"\n[ERROR] {err}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
