"""
Main entry point for WildMatch-CLIP-LLM-Fusion pipeline.
Interactive demo of the CLIP-LLM fusion approach.
Supports Google Gemini and OpenAI models on the textual/VLM path.
"""

import os
import argparse
from typing import Optional
from tqdm import tqdm
import pandas as pd
from dotenv import load_dotenv

from src.utils import load_json
from pipelines.wildmatch_clip_llm_fusion import WildMatchCLIPLLMFusion


def main(
    dataset="serengeti",
    image_type="full",
    alpha: Optional[float] = None,
    use_dynamic_alpha: bool = True,
    clip_model: str = "ViT-L/14",
    samples: Optional[int] = None,
    vlm_provider: str = "google",
    vlm_model: str = "gemini-3.5-flash",
    text_encoder_provider: str = "google",
    text_encoder_model: str = "gemini-embedding-001",
    n_captions: int = 1,
    descriptions_cache_path: Optional[str] = None,
):
    """Main execution function."""

    # Load environment variables
    load_dotenv()
    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if vlm_provider == "google" and not google_api_key:
        raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY not found in environment variables")
    elif vlm_provider == "openai" and not openai_api_key:
        raise ValueError("OPENAI_API_KEY not found in environment variables")

    print("=" * 70)
    print("WildMatch-CLIP-LLM-Fusion Pipeline")
    print("Zero-shot fusion of visual CLIP and textual LLM scores")
    print(f"Dataset: {dataset} | Image Type: {image_type}")
    print(f"Text/VLM Provider: {vlm_provider} | Model: {vlm_model} | Embeddings: {text_encoder_provider}/{text_encoder_model}")
    print("=" * 70)

    # Load knowledge base
    print("\n[1] Loading Knowledge Base...")
    kb_path = f"data/{dataset}/knowledge_base.json"

    if not os.path.exists(kb_path):
        print(f"Error: Knowledge base not found at {kb_path}")
        print("Please run the original WildMatch pipeline first to build the KB.")
        return

    knowledge_base = load_json(kb_path)
    print(f"✓ Knowledge base loaded: {len(knowledge_base)} species")

    # Configuration
    print("\n[2] Pipeline Configuration...")
    print(f"\nConfiguration:")
    print(f"  Dynamic Alpha (Entropy-Based): {use_dynamic_alpha}")
    if not use_dynamic_alpha:
        print(f"  Alpha (static visual weight): {alpha if alpha is not None else 0.7}")
    print(f"  CLIP model: {clip_model}")
    print(f"  N captions: {n_captions}")

    # Initialize pipeline
    print("\n[3] Initializing Pipeline...")
    print("  Loading CLIP model (this may take a moment)...")

    pipeline = WildMatchCLIPLLMFusion(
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
    print("✓ Pipeline ready")

    # Load dataset
    print("\n[4] Loading Dataset...")
    csv_suffix = "_cropped.csv" if image_type == "cropped" else ".csv"
    dataset_csv = f"data/{dataset}/dataset{csv_suffix}"
    df = pd.read_csv(dataset_csv)
    print(f"✓ Dataset loaded: {len(df)} images")

    print(f"\n{'='*70}")

    if samples is not None and samples > 0 and samples < len(df):
        print(f"Evaluating on sample of {samples} images...")
        df_test = df.sample(samples, random_state=42).reset_index(drop=True)
    else:
        df_test = df

    # Load descriptions cache if available
    descriptions_cache = {}
    if descriptions_cache_path and os.path.exists(descriptions_cache_path):
        descriptions_cache = load_json(descriptions_cache_path)
        print(f"✓ Loaded {len(descriptions_cache)} pre-computed descriptions from {descriptions_cache_path}")

    correct = 0
    predictions_list = []

    for idx, row in tqdm(
        df_test.iterrows(), total=len(df_test), desc="Processing images"
    ):
        img_path = row["full_path"]
        cached_descs = descriptions_cache.get(img_path)

        result = pipeline.predict(
            image_path=img_path,
            knowledge_base=knowledge_base,
            n_captions=n_captions,
            vlm_model=vlm_model,
            descriptions=cached_descs,
            verbose=False,
        )

        # Update cache if newly generated
        if descriptions_cache_path and not cached_descs and "captions" in result:
            descriptions_cache[img_path] = result["captions"]

        is_correct = result["prediction"] == row["species_name"]
        if is_correct:
            correct += 1

        # Collect prediction data
        predictions_list.append(
            {
                "image_path": row["full_path"],
                "image_id": os.path.basename(row["full_path"]),
                "true_species": row["species_name"],
                "predicted_species": result["prediction"],
                "confidence": result["confidence"],
                "textual_scores": str(result.get("textual_scores", {})),
                "visual_scores": str(result.get("visual_scores", {})),
                "correct": is_correct,
            }
        )

    # Save cache if updated
    if descriptions_cache_path and descriptions_cache:
        import json
        with open(descriptions_cache_path, "w") as f:
            json.dump(descriptions_cache, f, indent=2)

    accuracy = correct / len(df_test)
    print(f"\n✓ Batch accuracy: {accuracy:.2%} ({correct}/{len(df_test)})")

    # Save predictions to CSV
    os.makedirs("results/predictions", exist_ok=True)
    predictions_df = pd.DataFrame(predictions_list)
    output_path = (
        f"results/predictions/{dataset}_{image_type}_clip_fusion_predictions.csv"
    )
    predictions_df.to_csv(output_path, index=False)
    print(f"✓ Predictions saved to: {output_path}")

    print(f"\n{'='*70}")
    print("Pipeline execution complete!")
    print(f"{'='*70}")
    return accuracy, predictions_df


if __name__ == "__main__":
    load_dotenv()
    default_provider = "google" if (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")) else "openai"

    parser = argparse.ArgumentParser(description="WildMatch-CLIP-LLM-Fusion Pipeline")
    parser.add_argument(
        "--dataset",
        type=str,
        default="serengeti",
        choices=["serengeti", "caltech", "wcs"],
        help="Dataset to evaluate on",
    )
    parser.add_argument(
        "--image_type",
        type=str,
        default="full",
        choices=["full", "cropped"],
        help="Image type to use (full or cropped)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Static visual weight alpha. If not provided, dynamic entropy is used.",
    )
    parser.add_argument(
        "--static_alpha",
        action="store_true",
        help="Force static alpha weighting",
    )
    parser.add_argument(
        "--clip_model",
        type=str,
        default="ViT-L/14",
        help="CLIP model variant",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Number of samples to evaluate on (default: all)",
    )
    parser.add_argument(
        "--vlm_provider",
        type=str,
        default=default_provider,
        choices=["google", "openai"],
        help="VLM provider for visual descriptions (default: google)",
    )
    parser.add_argument(
        "--vlm_model",
        type=str,
        default="gemini-3.5-flash",
        help="Model name for VLM (e.g. gemini-3.5-flash, gpt-4o-mini)",
    )
    parser.add_argument(
        "--text_encoder_provider",
        type=str,
        default="google",
        choices=["google", "modernbert", "openai"],
        help="Provider for text embeddings",
    )
    parser.add_argument(
        "--text_encoder_model",
        type=str,
        default="gemini-embedding-001",
        help="Text encoder model name",
    )
    parser.add_argument(
        "--n_captions",
        type=int,
        default=1,
        help="Number of captions to generate per image",
    )
    parser.add_argument(
        "--descriptions_cache",
        type=str,
        default=None,
        help="Path to JSON file to load/save generated captions",
    )

    args = parser.parse_args()
    use_dyn = not args.static_alpha and (args.alpha is None)
    main(
        dataset=args.dataset,
        image_type=args.image_type,
        alpha=args.alpha,
        use_dynamic_alpha=use_dyn,
        clip_model=args.clip_model,
        samples=args.samples,
        vlm_provider=args.vlm_provider,
        vlm_model=args.vlm_model,
        text_encoder_provider=args.text_encoder_provider,
        text_encoder_model=args.text_encoder_model,
        n_captions=args.n_captions,
        descriptions_cache_path=args.descriptions_cache,
    )
