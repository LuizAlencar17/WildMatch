#!/usr/bin/env bash
# ==============================================================================
# WildMatch Execution Pipeline
# Runs species classification using the unified app.py CLI
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. BLIP + Google Gemini Fusion
# ------------------------------------------------------------------------------
# python3 app.py --dataset serengeti --image_type cropped --vlm blip --llm gemini-3.5-flash-lite
# python3 app.py --dataset caltech --image_type cropped --vlm blip --llm gemini-3.5-flash-lite
# python3 app.py --dataset wcs --image_type cropped --vlm blip --llm gemini-3.5-flash-lite

# python3 app.py --dataset serengeti --image_type full --vlm blip --llm gemini-3.5-flash-lite
# python3 app.py --dataset caltech --image_type full --vlm blip --llm gemini-3.5-flash-lite
# python3 app.py --dataset wcs --image_type full --vlm blip --llm gemini-3.5-flash-lite

# ------------------------------------------------------------------------------
# 2. CLIP + Google Gemini Fusion
# ------------------------------------------------------------------------------
# python3 app.py --dataset serengeti --image_type cropped --vlm clip --llm gemini-3.5-flash-lite
# python3 app.py --dataset caltech --image_type cropped --vlm clip --llm gemini-3.5-flash-lite
# python3 app.py --dataset wcs --image_type cropped --vlm clip --llm gemini-3.5-flash-lite

# python3 app.py --dataset serengeti --image_type full --vlm clip --llm gemini-3.5-flash-lite
# python3 app.py --dataset caltech --image_type full --vlm clip --llm gemini-3.5-flash-lite
# python3 app.py --dataset wcs --image_type full --vlm clip --llm gemini-3.5-flash-lite

# ------------------------------------------------------------------------------
# 3. OpenAI GPT-4o-mini Fusion (Optional)
# ------------------------------------------------------------------------------
# python3 app.py --dataset serengeti --image_type full --vlm blip --llm gpt-4o-mini
# python3 app.py --dataset serengeti --image_type full --vlm clip --llm gpt-4o-mini

# ------------------------------------------------------------------------------
# 4. Pure Visual Baselines (No API key required)
# ------------------------------------------------------------------------------
python3 app.py --dataset serengeti --image_type cropped --vlm blip --llm none
python3 app.py --dataset serengeti --image_type full --vlm blip --llm none

python3 app.py --dataset serengeti --image_type cropped --vlm clip --llm none
python3 app.py --dataset serengeti --image_type full --vlm clip --llm none

python3 app.py --dataset wcs --image_type cropped --vlm blip --llm none
python3 app.py --dataset wcs --image_type full --vlm blip --llm none

python3 app.py --dataset wcs --image_type cropped --vlm clip --llm none
python3 app.py --dataset wcs --image_type full --vlm clip --llm none

python3 app.py --dataset caltech --image_type cropped --vlm blip --llm none
python3 app.py --dataset caltech --image_type full --vlm blip --llm none

python3 app.py --dataset caltech --image_type cropped --vlm clip --llm none
python3 app.py --dataset caltech --image_type full --vlm clip --llm none


python3 app.py --dataset serengeti --image_type full --vlm blip --llm none
python3 app.py --dataset serengeti --image_type full --vlm clip --llm none
# ==============================================================================
# 5. Comparative Benchmark Study
# ==============================================================================
# python3 scripts/compare_blip_vs_clip_fusion.py --dataset all --image_type all --samples_per_class 5
