# WildMatch - Project Instructions

## Centralized CLI Application (`app.py`)

- **Unified Entry Point:** All dataset evaluation and model fusion pipelines must be invoked through `app.py`:
  `python3 app.py --dataset <serengeti|caltech|wcs> --image_type <full|cropped> --vlm <blip|clip> --llm <gemini-3.5-flash-lite|gpt-4o-mini|none>`
- **Core Engine:** The execution logic is centralized in `src/runner.py` (`run_wildmatch()`). New pipelines or model variants should be integrated into `src/runner.py`.

## Image Preprocessing Standards

- **Mandatory Resolution (224x224 pixels):** Whenever any model receives an image (BLIP, CLIP, VLM with Gemini or GPT-4o, etc.), it MUST be resized to 224x224 pixels using Lanczos resampling (`Image.Resampling.LANCZOS`).
- Ensure all model interfaces (`src/models/blip.py`, `src/models/clip.py`, `src/models/vlm.py`) enforce this standard before encoding or querying APIs.
