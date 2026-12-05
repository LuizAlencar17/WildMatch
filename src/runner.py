"""
Centralized Execution Runner for WildMatch.
Provides unified dataset evaluation, pipeline dispatching, metric calculation,
and prediction recording across all visual (BLIP, CLIP) and language (Gemini, GPT) model combinations.
"""

import os
import sys
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
from tqdm import tqdm

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from .utils import load_json, load_env_file
from pipelines import (
    WildMatchFusionPipeline,
    WildMatchVisualPipeline,
    WildMatchBLIPLLMFusion,
    WildMatchCLIPLLMFusion,
    WildMatchBLIP,
    WildMatchCLIP,
)

SUPPORTED_DATASETS = ["serengeti", "caltech", "wcs"]
SUPPORTED_IMAGE_TYPES = ["full", "cropped"]
SUPPORTED_VLMS = ["blip", "clip"]
SUPPORTED_LLMS = ["gemini-3.5-flash-lite", "gpt-4o-mini", "none"]


def get_pipeline(
    vlm: str = "blip",
    llm: str = "gemini-3.5-flash-lite",
    alpha: Optional[float] = None,
    use_dynamic_alpha: bool = True,
    blip_model: str = "Salesforce/blip-itm-base-coco",
    clip_model: str = "ViT-L/14",
    openai_api_key: Optional[str] = None,
    google_api_key: Optional[str] = None,
):
    """
    Factory function to initialize and return the appropriate pipeline.

    Args:
        vlm: Visual foundation model ('blip' or 'clip')
        llm: Language / VLM model ('gemini-3.5-flash-lite', 'gpt-4o-mini', or 'none')
        alpha: Static visual weight (if dynamic alpha is disabled)
        use_dynamic_alpha: If True, dynamically calculate alpha from entropy
        blip_model: HuggingFace model identifier for BLIP
        clip_model: CLIP model variant name
        openai_api_key: OpenAI API key (for GPT models)
        google_api_key: Google Gemini API key (for Gemini models)

    Returns:
        Configured pipeline instance
    """
    vlm = vlm.lower()
    llm = llm.lower()

    if llm == "none":
        # Pure visual baselines
        if vlm == "blip":
            print(
                "  Initializing Pure BLIP Pipeline (Zero-Shot Visual-Text Embeddings)..."
            )
            return WildMatchBLIP(
                blip_model=blip_model,
                normalize_scores=True,
                blip_prefix="camera trap image of an animal. ",
            )
        elif vlm == "clip":
            print("  Initializing Pure CLIP Pipeline (Zero-Shot Visual Embeddings)...")
            return WildMatchCLIP(
                clip_model=clip_model,
                normalize_scores=True,
                clip_prefix="camera trap image of an animal. ",
            )
        else:
            raise ValueError(
                f"Unsupported VLM for pure visual baseline: {vlm}. Choose 'blip' or 'clip'."
            )

    # Fusion pipelines with LLM
    vlm_provider = "google" if "gemini" in llm else "openai"

    if vlm == "blip":
        embedding_provider = "google" if vlm_provider == "google" else "openai"
        embedding_model = (
            "gemini-embedding-001"
            if vlm_provider == "google"
            else "text-embedding-3-small"
        )
        print(
            f"  Initializing BLIP-LLM Fusion Pipeline ({vlm_provider.upper()} / {llm})..."
        )
        return WildMatchBLIPLLMFusion(
            openai_api_key=openai_api_key,
            google_api_key=google_api_key,
            blip_model=blip_model,
            alpha=alpha,
            use_dynamic_alpha=use_dynamic_alpha,
            normalize_scores=True,
            vlm_provider=vlm_provider,
            embedding_provider=embedding_provider,
            embedding_model=embedding_model,
        )
    elif vlm == "clip":
        text_encoder_provider = "google" if vlm_provider == "google" else "openai"
        text_encoder_model = (
            "gemini-embedding-001"
            if vlm_provider == "google"
            else "text-embedding-3-small"
        )
        print(
            f"  Initializing CLIP-LLM Fusion Pipeline ({vlm_provider.upper()} / {llm})..."
        )
        return WildMatchCLIPLLMFusion(
            openai_api_key=openai_api_key,
            google_api_key=google_api_key,
            clip_model=clip_model,
            alpha=alpha,
            use_dynamic_alpha=use_dynamic_alpha,
            normalize_scores=True,
            vlm_provider=vlm_provider,
            text_encoder_provider=text_encoder_provider,
            text_encoder_model=text_encoder_model,
        )
    else:
        raise ValueError(f"Unsupported VLM: {vlm}. Choose 'blip' or 'clip'.")


def run_wildmatch(
    dataset: str = "serengeti",
    image_type: str = "full",
    vlm: str = "blip",
    llm: str = "gemini-3.5-flash-lite",
    samples: Optional[int] = 20,
    n_captions: int = 1,
    alpha: Optional[float] = None,
    use_dynamic_alpha: bool = True,
    blip_model: str = "Salesforce/blip-itm-base-coco",
    clip_model: str = "ViT-L/14",
    output_path: Optional[str] = None,
    descriptions_cache_path: Optional[str] = None,
    verbose: bool = False,
    seed: int = 42,
) -> Tuple[float, pd.DataFrame]:
    """
    Unified entry point to run WildMatch species classification.

    Args:
        dataset: Dataset name ('serengeti', 'caltech', or 'wcs')
        image_type: Image type ('full' or 'cropped')
        vlm: Visual model ('blip' or 'clip')
        llm: Language model ('gemini-3.5-flash-lite', 'gpt-4o-mini', or 'none')
        samples: Number of samples to evaluate (use -1 or 0 for all)
        n_captions: Number of captions per image for self-consistency
        alpha: Static visual weight if dynamic alpha is disabled
        use_dynamic_alpha: Whether to calculate visual weight dynamically via entropy
        blip_model: HuggingFace model ID for BLIP
        clip_model: CLIP model variant name
        output_path: Path to save predictions CSV
        descriptions_cache_path: Optional precomputed caption descriptions cache JSON
        verbose: If True, prints verbose per-image logs
        seed: Random seed for sampling

    Returns:
        Tuple of (accuracy float, predictions DataFrame)
    """
    dataset = dataset.lower()
    image_type = image_type.lower()
    vlm = vlm.lower()
    llm = llm.lower()

    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(
            f"Invalid dataset '{dataset}'. Must be one of: {SUPPORTED_DATASETS}"
        )
    if image_type not in SUPPORTED_IMAGE_TYPES:
        raise ValueError(
            f"Invalid image_type '{image_type}'. Must be one of: {SUPPORTED_IMAGE_TYPES}"
        )
    if vlm not in SUPPORTED_VLMS:
        raise ValueError(f"Invalid vlm '{vlm}'. Must be one of: {SUPPORTED_VLMS}")
    if llm not in SUPPORTED_LLMS:
        raise ValueError(f"Invalid llm '{llm}'. Must be one of: {SUPPORTED_LLMS}")

    repo_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env_file = os.path.join(repo_dir, ".env")
    load_env_file(env_file)

    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if llm == "gemini-3.5-flash-lite" and not google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY or GEMINI_API_KEY not found in environment. "
            "Please provide a valid Google Gemini API key or choose --llm none / --llm gpt-4o-mini."
        )
    elif llm == "gpt-4o-mini" and not openai_api_key:
        raise ValueError(
            "OPENAI_API_KEY not found in environment. "
            "Please provide a valid OpenAI API key or choose --llm none / --llm gemini-3.5-flash-lite."
        )

    print("=" * 75)
    print("WildMatch Unified Species Classification Pipeline")
    print(f"Dataset   : {dataset.upper()} | Modality: {image_type.upper()}")
    print(
        f"VLM Modality: {vlm.upper()} ({blip_model if vlm == 'blip' else clip_model})"
    )
    print(f"LLM Modality: {llm.upper()}")
    if llm != "none":
        print(
            f"Alpha Mode: {'Dynamic (Entropy-Based)' if use_dynamic_alpha else f'Static ({alpha or 0.7})'}"
        )
    print("=" * 75)

    # 1. Load Knowledge Base
    kb_path = os.path.join(repo_dir, f"data/{dataset}/knowledge_base.json")
    if not os.path.exists(kb_path):
        raise FileNotFoundError(
            f"Knowledge base not found at {kb_path}. "
            f"Please verify data directory structure."
        )
    knowledge_base = load_json(kb_path)
    print(f"\n[1] Knowledge Base: {len(knowledge_base)} species loaded from {kb_path}")

    # 2. Load Dataset CSV
    csv_suffix = "_cropped.csv" if image_type == "cropped" else ".csv"
    dataset_csv = os.path.join(repo_dir, f"data/{dataset}/dataset{csv_suffix}")
    if not os.path.exists(dataset_csv):
        raise FileNotFoundError(f"Dataset CSV not found at {dataset_csv}")

    df = pd.read_csv(dataset_csv)
    print(f"[2] Dataset CSV   : {len(df)} total images in {dataset_csv}")

    if samples is not None and samples > 0 and samples < len(df):
        print(f"    Subsampling {samples} images with seed={seed} for evaluation...")
        df_test = df.sample(n=samples, random_state=seed).reset_index(drop=True)
    else:
        df_test = df.reset_index(drop=True)

    # 3. Load Descriptions Cache (if provided)
    descriptions_cache = {}
    if descriptions_cache_path and os.path.exists(descriptions_cache_path):
        descriptions_cache = load_json(descriptions_cache_path)
        print(
            f"[3] Captions Cache: Loaded {len(descriptions_cache)} pre-computed descriptions"
        )

    # 4. Initialize Pipeline
    print(f"\n[4] Initializing Pipeline...")
    pipeline = get_pipeline(
        vlm=vlm,
        llm=llm,
        alpha=alpha,
        use_dynamic_alpha=use_dynamic_alpha,
        blip_model=blip_model,
        clip_model=clip_model,
        openai_api_key=openai_api_key,
        google_api_key=google_api_key,
    )
    print("    Pipeline successfully initialized.")

    # 5. Run Prediction Loop
    print(f"\n[5] Running Inference on {len(df_test)} images...")
    correct = 0
    predictions_list = []

    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), desc="Inference"):
        img_path = row["full_path"]
        if not os.path.exists(img_path):
            alt_path = os.path.join(repo_dir, img_path)
            if os.path.exists(alt_path):
                img_path = alt_path

        cached_captions = descriptions_cache.get(img_path) or descriptions_cache.get(
            os.path.basename(img_path)
        )

        if llm != "none":
            result = pipeline.predict(
                image_path=img_path,
                knowledge_base=knowledge_base,
                n_captions=n_captions,
                vlm_model=llm,
                descriptions=cached_captions,
                verbose=verbose,
            )
        else:
            result = pipeline.predict(
                image_path=img_path,
                knowledge_base=knowledge_base,
                verbose=verbose,
            )

        predicted_species = result.get("prediction")
        true_species = row["species_name"]
        is_correct = predicted_species == true_species
        if is_correct:
            correct += 1

        pred_record = {
            "image_path": img_path,
            "image_id": os.path.basename(img_path),
            "true_species": true_species,
            "predicted_species": predicted_species,
            "confidence": result.get("confidence", 0.0),
            "correct": is_correct,
            "visual_scores": str(result.get("visual_scores", {})),
        }
        if "fusion_scores" in result:
            pred_record["fusion_scores"] = str(result.get("fusion_scores", {}))
        if "alpha" in result:
            pred_record["alpha"] = result.get("alpha")
        if "entropy" in result:
            pred_record["entropy"] = result.get("entropy")

        predictions_list.append(pred_record)

    accuracy = correct / len(df_test) if len(df_test) > 0 else 0.0
    predictions_df = pd.DataFrame(predictions_list)

    # 6. Save Output
    if output_path is None:
        llm_tag = llm if llm != "none" else "raw"
        output_dir = os.path.join(repo_dir, "results/predictions")
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(
            output_dir, f"{dataset}_{image_type}_{vlm}_{llm_tag}_predictions.csv"
        )
    else:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    predictions_df.to_csv(output_path, index=False)

    print("\n" + "=" * 75)
    print("EVALUATION RESULTS")
    print(f"Total Evaluated : {len(df_test)}")
    print(f"Correct Matches : {correct}")
    print(f"Final Accuracy  : {accuracy:.2%} ({correct}/{len(df_test)})")
    print(f"Saved to        : {output_path}")
    print("=" * 75 + "\n")

    return accuracy, predictions_df
