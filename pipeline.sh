python main_blip.py --dataset "serengeti" --image_type "cropped"
python main_blip.py --dataset "caltech" --image_type "cropped"
python main_blip.py --dataset "wcs" --image_type "cropped"

python main_clip.py --dataset "serengeti" --image_type "cropped"
python main_clip.py --dataset "caltech" --image_type "cropped"
python main_clip.py --dataset "wcs" --image_type "cropped"

python main_blip.py --dataset "serengeti" --image_type "full"
python main_blip.py --dataset "caltech" --image_type "full"
python main_blip.py --dataset "wcs" --image_type "full"

python main_clip.py --dataset "serengeti" --image_type "full"
python main_clip.py --dataset "caltech" --image_type "full"
python main_clip.py --dataset "wcs" --image_type "full"

# python main_blip_fusion.py --dataset "serengeti" --image_type "cropped"
# python main_blip_fusion.py --dataset "caltech" --image_type "cropped"
# python main_blip_fusion.py --dataset "wcs" --image_type "cropped"

# python main_clip_fusion.py --dataset "serengeti" --image_type "cropped"
# python main_clip_fusion.py --dataset "caltech" --image_type "cropped"
# python main_clip_fusion.py --dataset "wcs" --image_type "cropped"

# python main.py --dataset "serengeti" --image_type "cropped"
# python main.py --dataset "caltech" --image_type "cropped"
# python main.py --dataset "wcs" --image_type "cropped"

# python main_blip_fusion.py --dataset "serengeti" --image_type "full"
# python main_blip_fusion.py --dataset "caltech" --image_type "full"
# python main_blip_fusion.py --dataset "wcs" --image_type "full"

# python main_clip_fusion.py --dataset "serengeti" --image_type "full"
# python main_clip_fusion.py --dataset "caltech" --image_type "full"
# python main_clip_fusion.py --dataset "wcs" --image_type "full"

# python main.py --dataset "serengeti" --image_type "full"
# python main.py --dataset "caltech" --image_type "full"
# python main.py --dataset "wcs" --image_type "full"

# ==============================================================================
# Comparative Study: BLIP-LLM-Fusion vs. CLIP-LLM-Fusion (Google Gemini Text)
# ==============================================================================
# Run complete comparative benchmark across all datasets and modalities:
# python compare_blip_vs_clip_fusion.py --dataset all --image_type all --samples_per_class 5