# WildMatch: Zero-Shot Wildlife Species Classification

WildMatch is a zero-shot species classification system for wildlife camera trap images. The project implements multimodal approaches for identifying animal species without requiring labeled training data, enabling comprehensive comparison of pure vision models, vision-language fusion, and multi-provider LLM strategies.

---

## 🚀 Unified CLI Application (`app.py`)

All classification pipelines, model combinations, and datasets are centralized into a single, unified entry point: **`app.py`**.

```bash
python3 app.py --dataset serengeti --image_type full --vlm blip --llm gemini-3.5-flash-lite
```

### Supported Parameters:
- **`--dataset`**: `serengeti`, `caltech`, `wcs` (default: `serengeti`)
- **`--image_type`**: `full`, `cropped` (default: `full`)
- **`--vlm`**: `blip`, `clip` (default: `blip`)
- **`--llm`**: `gemini-3.5-flash-lite`, `gpt-4o-mini`, `none` (default: `gemini-3.5-flash-lite`)
- **`--samples`**: Number of images to evaluate (default: `20`, use `-1` or `0` for all)
- **`--alpha`**: Static visual weight in `[0.0, 1.0]` (default: `None`, uses dynamic entropy-based weighting)
- **`--no_dynamic_alpha`**: Disable dynamic entropy weighting and fall back to static alpha
- **`--output`**: Custom path for saving predictions CSV
- **`--verbose`**: Enable detailed per-image diagnostic output

---

## 🎯 Running Models Stand-Alone (Pure Visual / No Fusion)

To run **BLIP** or **CLIP** in pure visual mode without generating VLM descriptions or requiring an LLM/API key, pass **`--llm none`**:

### CLI Usage:

#### 1. BLIP Stand-Alone (Zero-Shot VQA Candidate Ranking)
```bash
python3 app.py --dataset serengeti --image_type full --vlm blip --llm none
```

#### 2. CLIP Stand-Alone (Zero-Shot Visual Embeddings)
```bash
python3 app.py --dataset serengeti --image_type full --vlm clip --llm none
```

> **Note:** Stand-alone mode runs **100% locally and offline**. No `GOOGLE_API_KEY` or `OPENAI_API_KEY` is required.

### Python API Usage:

#### Using `run_wildmatch`:
```python
from src.runner import run_wildmatch

accuracy, df_predictions = run_wildmatch(
    dataset="serengeti",
    image_type="full",
    vlm="blip",      # or "clip"
    llm="none",      # disables LLM fusion
    samples=20,
)
print(f"Stand-alone Accuracy: {accuracy:.2%}")
```

#### Using Pipelines Directly:
```python
from pipelines import WildMatchBLIP, WildMatchCLIP
from src.utils import load_json

# 1. Load Knowledge Base
kb = load_json("data/serengeti/knowledge_base.json")

# 2. Instantiate pipeline
pipeline = WildMatchBLIP()  # or WildMatchCLIP()

# 3. Predict single image
result = pipeline.predict(
    image_path="data/serengeti/images/.../sample.jpg",
    knowledge_base=kb,
    verbose=True,
)

print("Predicted Species:", result["prediction"])
print("Confidence:", result["confidence"])
```

---

## 🖼️ Image Preprocessing Standard (224x224)

Whenever any model receives an image (BLIP, CLIP, Google Gemini, OpenAI GPT, etc.), it is automatically resized to **224x224 pixels** using high-quality Lanczos resampling (`Image.Resampling.LANCZOS`).
- Standardized across `src/models/blip.py`, `src/models/clip.py`, and `src/models/vlm.py`.
- Minimizes token consumption for external API calls and matches vision encoder architectures.

---

## Project Approaches

### Approach 1: WildMatch-BLIP-LLM-Fusion

**Pipeline Overview:**
Combines BLIP visual candidate likelihood ranking with textual LLM descriptions and embeddings using dynamic entropy-based weighting.

**Execution:**
```bash
# BLIP + Google Gemini (default)
python3 app.py --dataset serengeti --image_type full --vlm blip --llm gemini-3.5-flash-lite

# BLIP + OpenAI GPT-4o-mini
python3 app.py --dataset serengeti --image_type full --vlm blip --llm gpt-4o-mini
```

**Key Components:**
- **Visual Path (BLIP)**: Evaluates conditional log-likelihood of candidate species names and synonyms via VQA decoder cross-attention.
- **Textual Path (LLM)**: Generates detailed visual descriptions and computes semantic similarity against Wikipedia Knowledge Base embeddings.
- **Dynamic Entropy Fusion**: Weight $\alpha$ is calculated on a per-sample basis from distribution entropy: higher visual certainty increases visual weight, and vice versa.

---

### Approach 2: WildMatch-CLIP-LLM-Fusion

**Pipeline Overview:**
Fuses zero-shot CLIP visual embeddings with textual LLM predictions using dynamic entropy-based weighting.

**Execution:**
```bash
# CLIP + Google Gemini (default)
python3 app.py --dataset serengeti --image_type full --vlm clip --llm gemini-3.5-flash-lite

# CLIP + OpenAI GPT-4o-mini
python3 app.py --dataset caltech --image_type cropped --vlm clip --llm gpt-4o-mini
```

**Key Components:**
- **Visual Path (CLIP)**: ViT-L/14 image embeddings compared with species description text embeddings via cosine similarity.
- **Textual Path (LLM)**: Detailed caption generation and embedding similarity matching.
- **Dynamic Entropy Fusion**: Dynamically balances visual and textual scores based on relative certainty.

---

### Approach 3: WildMatch-BLIP (Stand-Alone Baseline)

**Pipeline Overview:**
Pure BLIP visual candidate ranking for zero-shot species classification without language model generation.

**Execution:**
```bash
python3 app.py --dataset serengeti --image_type full --vlm blip --llm none
```

**Key Components:**
- **Model**: `Salesforce/blip-vqa-base`
- **Scoring**: Min-max normalized log-likelihood across species candidate tokens.
- **No API Required**: Fast, cost-effective, local inference.

---

### Approach 4: WildMatch-CLIP (Stand-Alone Baseline)

**Pipeline Overview:**
Pure CLIP visual similarity for zero-shot classification without LLM captioning.

**Execution:**
```bash
python3 app.py --dataset serengeti --image_type full --vlm clip --llm none
```

**Key Components:**
- **Model**: `ViT-L/14`
- **Scoring**: Cosine similarity between image embeddings and species descriptions.
- **No API Required**: Fast, cost-effective, local inference.

---

## Strategy Comparison

| Feature | BLIP-LLM Fusion | CLIP-LLM Fusion | BLIP Stand-Alone | CLIP Stand-Alone |
|---------|-----------------|-----------------|------------------|------------------|
| **Visual Modality** | BLIP VQA Ranking | CLIP Embeddings | BLIP VQA Ranking | CLIP Embeddings |
| **Textual Modality** | Gemini / GPT Embeddings | Gemini / GPT Embeddings | None | None |
| **Decision Method** | Dynamic Entropy Fusion | Dynamic Entropy Fusion | Max Visual Score | Max Visual Score |
| **Input Resolution**| 224x224 (Lanczos) | 224x224 (Lanczos) | 224x224 (Lanczos) | 224x224 (Lanczos) |
| **Requires API Key**| Yes (Google / OpenAI)| Yes (Google / OpenAI)| **No** (Local) | **No** (Local) |
| **Speed** | Medium | Medium | Fast | Very Fast |
| **Primary Use** | High-accuracy inference | High-accuracy inference| Stand-alone baseline | Stand-alone baseline |

---

## Automated Pipelines & Benchmark Studies

### Batch Pipeline Runner (`pipeline.sh`)
Execute standard benchmark suites across all three datasets (`serengeti`, `caltech`, `wcs`) and modalities (`full`, `cropped`):

```bash
bash pipeline.sh
```

### Statistical Comparative Study (`scripts/compare_blip_vs_clip_fusion.py`)
Run a multi-dataset comparative benchmark with Wilcoxon signed-rank tests, entropy distribution analysis, and automated boxplot generation:

```bash
python3 scripts/compare_blip_vs_clip_fusion.py --dataset all --image_type all --samples_per_class 5
```

---

## Output

Predictions are saved as CSV files in the `results/predictions/` directory following the naming convention:
`{dataset}_{image_type}_{vlm}_{llm}_predictions.csv`

Columns:
- `image_path`: Full path to the evaluated image
- `image_id`: Image filename
- `true_species`: Ground truth species label
- `predicted_species`: Model prediction
- `confidence`: Prediction confidence score
- `correct`: Boolean indicating match with ground truth
- `visual_scores`: Serialized dictionary of visual scores
- `fusion_scores`: Serialized dictionary of fused scores (in fusion mode)
- `alpha`: Dynamic visual weight applied (in fusion mode)
- `entropy`: Distribution entropy diagnostics (in fusion mode)

---

## Prerequisites & Installation

- Python 3.8+
- PyTorch & Torchvision: `pip install torch torchvision`
- Transformers & HuggingFace: `pip install transformers`
- OpenAI CLIP: `pip install openai-clip`
- Google GenAI SDK: `pip install google-genai` (for Gemini models)
- OpenAI SDK: `pip install openai` (for GPT models)
- Utilities: `pip install pillow numpy pandas scipy scikit-learn matplotlib seaborn tqdm python-dotenv`

### API Keys (`.env`):
When using fusion models, configure keys in a `.env` file at the root:
```ini
GOOGLE_API_KEY=your_gemini_api_key_here
OPENAI_API_KEY=your_openai_api_key_here
```

---

## Project Structure

```
WildMatch/
├── app.py                           # Unified CLI Application (centralized entry point)
├── pipeline.sh                      # Shell automation script for benchmarks
├── requirements.txt                 # Dependencies
├── README.md                        # Project documentation
├── GEMINI.md                        # Assistant rules and image standards
│
├── config/                          # YAML / pipeline configuration files
│   └── clip_llm_fusion.yaml
│
├── data/                            # Datasets and knowledge bases
│   ├── serengeti/
│   ├── wcs/
│   └── caltech/
│
├── pipelines/                       # Modular prediction pipelines
│   ├── base.py                      # Base pipeline definition
│   ├── fusion.py                    # Multimodal fusion (WildMatchFusionPipeline)
│   └── visual.py                    # Pure visual baselines (WildMatchVisualPipeline)
│
├── results/                         # Prediction outputs and comparative study plots
│   ├── predictions/
│   └── comparative_study/
│
├── scripts/                         # Standalone benchmarks and analysis scripts
│   └── compare_blip_vs_clip_fusion.py
│
├── src/                             # Core library
│   ├── runner.py                    # Unified execution engine and dispatcher
│   ├── knowledge_base.py            # Wikipedia-based KB construction
│   ├── utils.py                     # Centralized math (entropy, alpha) & normalization
│   ├── models/                      # Unified model interfaces (224x224 standard)
│   │   ├── blip.py                  # BLIP VQA candidate ranking interface
│   │   ├── clip.py                  # CLIP image/text embedding interface
│   │   └── vlm.py                   # Vision-Language Model interface (Gemini / GPT)
│   └── matchers/                    # Deduplicated species matchers
│       ├── base.py                  # BaseMatcher (shared normalization & ranking)
│       ├── fusion.py                # BaseFusionMatcher (shared entropy fusion & embeddings)
│       ├── visual.py                # Pure visual matchers (BLIPMatcher, CLIPMatcher)
│       └── text.py                  # Text prompt matcher (SpeciesMatcher)
│
└── tests/                           # Unit and integration tests
    ├── test_entropy_fusion.py
    └── test_google_models.py
```

---

## Citation

If you use this code, please reference the WildMatch project and its methodology for zero-shot wildlife species classification.
