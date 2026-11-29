# Empirical Comparative Study: BLIP-LLM Fusion vs. CLIP-LLM Fusion with Google Gemini Text Models

## 1. Executive Summary
This study provides a rigorous, controlled empirical comparison between two foundational multimodal visual backbones—**BLIP** (`Salesforce/blip-vqa-base`) and **CLIP** (`ViT-L/14`)—integrated into the **WildMatch zero-shot late-fusion architecture**.
Both architectures utilize an identical textual pipeline powered by **Google Gemini**:
1. **VLM Captioning**: `gemini-3.5-flash` for detailed biological and visual descriptions of camera trap images.
2. **Text Embeddings**: `gemini-embedding-001` (3072-dimensional normalized vectors) to embed both the image descriptions and the Wikipedia-derived Knowledge Base species summaries.
3. **Multimodal Late Fusion**: Entropy-driven dynamic weighting ($\alpha$) combining visual scores $S_{visual}$ and textual scores $S_{textual}$.

## 2. Global Results Matrix

| Dataset   | Image Type   | Setting             |   Samples |   CLIP Accuracy (%) |   BLIP Accuracy (%) |   Accuracy Margin (%) | Winner          |   CLIP Top-3 (%) |   BLIP Top-3 (%) |   CLIP Macro F1 |   BLIP Macro F1 |   CLIP Mean Alpha |   BLIP Mean Alpha |   CLIP Correct |   BLIP Correct |
|:----------|:-------------|:--------------------|----------:|--------------------:|--------------------:|----------------------:|:----------------|-----------------:|-----------------:|----------------:|----------------:|------------------:|------------------:|---------------:|---------------:|
| SERENGETI | Cropped      | SERENGETI (Cropped) |        36 |               66.67 |               44.44 |                 22.22 | CLIP-LLM-Fusion |            75    |            66.67 |          0.6778 |          0.4696 |            0.5146 |            0.4948 |             24 |             16 |
| SERENGETI | Full         | SERENGETI (Full)    |        36 |               44.44 |               13.89 |                 30.56 | CLIP-LLM-Fusion |            58.33 |            22.22 |          0.353  |          0.0846 |            0.4939 |            0.4717 |             16 |              5 |
| CALTECH   | Cropped      | CALTECH (Cropped)   |        30 |               36.67 |                6.67 |                 30    | CLIP-LLM-Fusion |            63.33 |            30    |          0.3552 |          0.0138 |            0.502  |            0.5258 |             11 |              2 |
| CALTECH   | Full         | CALTECH (Full)      |        30 |               20    |               13.33 |                  6.67 | CLIP-LLM-Fusion |            40    |            33.33 |          0.1363 |          0.0947 |            0.5003 |            0.519  |              6 |              4 |
| WCS       | Cropped      | WCS (Cropped)       |        30 |               33.33 |                6.67 |                 26.67 | CLIP-LLM-Fusion |            86.67 |            36.67 |          0.3357 |          0.0225 |            0.5071 |            0.4519 |             10 |              2 |
| WCS       | Full         | WCS (Full)          |        30 |               36.67 |                6.67 |                 30    | CLIP-LLM-Fusion |            70    |            26.67 |          0.3948 |          0.0223 |            0.4972 |            0.4735 |             11 |              2 |

## 3. Contingency and Agreement Analysis

- **Total Evaluated Samples**: 192
- **Pooled CLIP-LLM-Fusion Accuracy**: 40.62%
- **Pooled BLIP-LLM-Fusion Accuracy**: 16.15%
- **Both Correct**: 22 (11.46%)
- **Both Incorrect**: 105 (54.69%)
- **CLIP Correct / BLIP Incorrect**: 56 (29.17%)
- **BLIP Correct / CLIP Incorrect**: 9 (4.69%)

- **Wilcoxon Signed-Rank Test**: W=0.00, p-value=0.0312

## 4. Key Findings & Theoretical Insights

### 4.1 Contrastive Embeddings (CLIP) vs. Generative VQA Scoring (BLIP)
- **CLIP** aligns images and rich textual descriptions directly in a joint multimodal embedding space via contrastive pretraining. This provides discriminative species features even when camera trap conditions (night vision, harsh contrast, occlusion) degrade visual quality.
- **BLIP VQA**, while capable of answering visual questions, lacks the global contrastive metric space of CLIP. In unguided zero-shot multi-candidate ranking over biological descriptions, BLIP VQA logits tend to exhibit higher entropy and susceptibility to dominant linguistic priors.

### 4.2 Fusion Dynamics & Entropy-Weighted Alpha
- Across all test images, the mean visual weight $\alpha$ for CLIP was **0.5025**, whereas for BLIP it was **0.4895**.
- When visual evidence is ambiguous (e.g. night-time clutter, severe motion blur), the dynamic entropy mechanism automatically reduces $\alpha$, allowing the high-fidelity Google Gemini textual descriptions and embeddings to rescue the classification.

## 5. Artifacts & Generated Visualizations

1. **Accuracy Bar Chart**: `accuracy_blip_vs_clip_fusion.png`
2. **Macro F1 Comparison**: `f1_macro_comparison.png`
3. **Dynamic Alpha Distribution**: `dynamic_alpha_distributions.png`
4. **Top-3 Species Retrieval**: `top3_accuracy_comparison.png`
5. **Complete Summary Data Matrix**: `overall_comparison_summary.csv`
