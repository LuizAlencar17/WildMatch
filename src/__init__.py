"""
WildMatch: Zero-Shot Wildlife Species Classification Toolkit.
"""

__version__ = "2.0.0"

from .runner import run_wildmatch, get_pipeline
from .knowledge_base import KnowledgeBaseBuilder
from .utils import (
    load_json,
    save_json,
    compute_distribution_entropy,
    compute_dynamic_alpha,
    normalize_score_dict,
)
from .models import (
    BLIPInterface,
    CLIPInterface,
    VisualDescriptionGenerator,
)
from .matchers import (
    BaseMatcher,
    BaseFusionMatcher,
    BLIPMatcher,
    CLIPMatcher,
    BLIPLLMFusionMatcher,
    CLIPLLMFusionMatcher,
    SpeciesMatcher,
)

__all__ = [
    "run_wildmatch",
    "get_pipeline",
    "KnowledgeBaseBuilder",
    "load_json",
    "save_json",
    "compute_distribution_entropy",
    "compute_dynamic_alpha",
    "normalize_score_dict",
    "BLIPInterface",
    "CLIPInterface",
    "VisualDescriptionGenerator",
    "BaseMatcher",
    "BaseFusionMatcher",
    "BLIPMatcher",
    "CLIPMatcher",
    "BLIPLLMFusionMatcher",
    "CLIPLLMFusionMatcher",
    "SpeciesMatcher",
]
