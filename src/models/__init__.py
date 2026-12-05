"""
Model interfaces for WildMatch: BLIP, CLIP, and Vision-Language Models (Gemini, GPT).
"""

from .blip import BLIPInterface, build_candidate_answers, SPECIES_SYNONYMS
from .clip import CLIPInterface
from .vlm import VisualDescriptionGenerator

__all__ = [
    "BLIPInterface",
    "CLIPInterface",
    "VisualDescriptionGenerator",
    "build_candidate_answers",
    "SPECIES_SYNONYMS",
]
