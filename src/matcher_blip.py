"""
BLIP-only Matcher.
Uses BLIP VQA question-answering and candidate answer ranking for zero-shot species matching.
"""

import numpy as np
from typing import Dict, List, Optional
from .blip_interface import BLIPInterface


# Curated synonyms and natural names for camera-trap wildlife datasets
SPECIES_SYNONYMS = {
    # Caltech
    "raccoon": ["raccoon", "procyon lotor"],
    "coyote": ["coyote", "wolf", "canid"],
    "deer": ["deer", "stag", "doe", "fawn"],
    "rabbit": ["rabbit", "hare", "bunny"],
    "bobcat": ["bobcat", "lynx", "wildcat"],
    "bird": ["bird", "quail", "crow"],
    "squirrel": ["squirrel", "chipmunk"],
    "rodent": ["rodent", "rat", "mouse", "groundhog"],
    "skunk": ["skunk"],
    "lizard": ["lizard", "reptile", "gecko"],
    # Serengeti
    "hyenaspotted": ["hyena", "spotted hyena"],
    "gazellethomsons": ["gazelle", "thomson's gazelle", "antelope"],
    "warthog": ["warthog", "wild boar", "pig"],
    "guineafowl": ["guinea fowl", "guineafowl", "bird"],
    "dikdik": ["dik-dik", "dikdik", "small antelope"],
    "hartebeest": ["hartebeest", "antelope"],
    "impala": ["impala", "antelope", "gazelle"],
    "zebra": ["zebra"],
    "elephant": ["elephant"],
    "giraffe": ["giraffe"],
    "buffalo": ["buffalo", "water buffalo", "bison"],
    "ostrich": ["ostrich", "bird"],
    "cheetah": ["cheetah"],
    "baboon": ["baboon", "monkey"],
    "hippopotamus": ["hippopotamus", "hippo"],
    # WCS
    "equus quagga": ["plains zebra", "zebra"],
    "bos taurus": ["cattle", "cow", "bull"],
    "loxodonta africana": ["african bush elephant", "elephant"],
    "mitu tuberosum": ["razor-billed curassow", "curassow", "bird"],
    "macaca nemestrina": ["southern pig-tailed macaque", "macaque", "monkey"],
    "tapirus terrestris": ["south american tapir", "tapir"],
    "argusianus argus": ["great argus", "pheasant", "bird"],
    "psophia leucoptera": ["pale-winged trumpeter", "white-winged trumpeter", "trumpeter", "bird"],
    "panthera onca": ["jaguar", "panther", "big cat"],
    "hystrix brachyura": ["malayan porcupine", "porcupine"],
}


class BLIPMatcher:
    """Match species using BLIP VQA candidate ranking."""

    def __init__(
        self,
        blip_model: str = "Salesforce/blip-vqa-base",
        normalize_scores: bool = True,
        blip_prefix: str = "a camera trap image of an animal. ",
        question: str = "what animal is this?",
        eval_method: str = "rank",
    ):
        """
        Initialize BLIP Matcher.

        Args:
            blip_model: BLIP model variant (default: "Salesforce/blip-vqa-base")
            normalize_scores: If True, normalize scores to [0, 1] range
            blip_prefix: Prefix for BLIP text encoding (legacy support)
            question: Natural language question for VQA scoring
            eval_method: Evaluation method ('rank' or 'generate')
        """
        self.blip = BLIPInterface(model_name=blip_model)
        self.normalize_scores = normalize_scores
        self.blip_prefix = blip_prefix
        self.question = question
        self.eval_method = eval_method

    def normalize_score_dict(self, scores: Dict[str, float]) -> Dict[str, float]:
        """
        Normalize scores to [0, 1] range.

        Args:
            scores: Dictionary of species -> score

        Returns:
            Normalized scores
        """
        if not scores:
            return scores

        values = np.array(list(scores.values()))
        min_val = values.min()
        max_val = values.max()

        if max_val - min_val == 0:
            return {k: 1.0 for k in scores.keys()}

        return {k: float((v - min_val) / (max_val - min_val)) for k, v in scores.items()}

    def build_candidate_answers(
        self, knowledge_base: Dict[str, Dict]
    ) -> Dict[str, List[str]]:
        """
        Build candidate answers for each species in the knowledge base.
        """
        class_answers = {}
        for species_name, species_info in knowledge_base.items():
            answers = [species_name.lower()]

            # Add domain synonyms if available
            sp_key = species_name.lower().replace("-", "").replace("_", "")
            if species_name.lower() in SPECIES_SYNONYMS:
                answers.extend(SPECIES_SYNONYMS[species_name.lower()])
            elif sp_key in SPECIES_SYNONYMS:
                answers.extend(SPECIES_SYNONYMS[sp_key])

            # Add Wikipedia title if available
            if isinstance(species_info, dict) and "wikipedia_title" in species_info:
                wiki_title = str(species_info["wikipedia_title"]).lower().strip()
                if wiki_title and wiki_title not in answers:
                    answers.append(wiki_title)

            # Deduplicate maintaining order
            class_answers[species_name] = list(dict.fromkeys(answers))
        return class_answers

    def compute_scores(
        self, image_path: str, knowledge_base: Dict[str, Dict]
    ) -> Dict[str, float]:
        """
        Compute species scores using BLIP VQA candidate ranking.

        Args:
            image_path: Path to image
            knowledge_base: Knowledge base dictionary with species info

        Returns:
            Dictionary of species -> score
        """
        class_answers = self.build_candidate_answers(knowledge_base)
        raw_scores = self.blip.compute_vqa_scores(
            image_path=image_path,
            class_answers=class_answers,
            question=self.question,
        )

        if self.normalize_scores:
            return self.normalize_score_dict(raw_scores)
        return raw_scores

    def match(
        self, image_path: str, knowledge_base: Dict[str, Dict]
    ) -> Dict:
        """
        Perform species matching using BLIP VQA candidate scoring.

        Args:
            image_path: Path to image
            knowledge_base: Knowledge base dictionary

        Returns:
            Dictionary with prediction, confidence, and scores
        """
        scores = self.compute_scores(image_path, knowledge_base)

        if not scores:
            return {
                "prediction": None,
                "confidence": 0.0,
                "visual_scores": {},
            }

        best_species = max(scores, key=scores.get)
        best_score = scores[best_species]

        # Top 5 matches for diagnostics
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_matches = [
            {"species": sp, "score": sc} for sp, sc in sorted_scores[:5]
        ]

        return {
            "prediction": best_species,
            "confidence": float(best_score),
            "visual_scores": scores,
            "top_matches": top_matches,
        }
