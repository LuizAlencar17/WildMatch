"""
BLIP interface for zero-shot species classification and multimodal scoring.
Provides unified access to BLIP models via VQA candidate ranking and text generation.
"""

import re
from typing import List, Dict, Union, Optional
import numpy as np
from PIL import Image

try:
    import torch
    from transformers import AutoProcessor, BlipForImageTextRetrieval, BlipForQuestionAnswering
except ImportError:
    torch = None
    AutoProcessor = None
    BlipForImageTextRetrieval = None
    BlipForQuestionAnswering = None


SPECIES_SYNONYMS: Dict[str, List[str]] = {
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
    "cheetah": ["cheetah", "leopard"],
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
    "psophia leucoptera": [
        "pale-winged trumpeter",
        "white-winged trumpeter",
        "trumpeter",
        "bird",
    ],
    "panthera onca": ["jaguar", "panther", "big cat"],
    "hystrix brachyura": ["malayan porcupine", "porcupine"],
}


def build_candidate_answers(
    knowledge_base: Dict[str, Union[Dict, str]]
) -> Dict[str, List[str]]:
    """
    Build candidate natural language answers for BLIP-VQA from the Knowledge Base.
    Incorporates species identifiers, domain-specific synonyms, Wikipedia titles,
    and descriptive aliases extracted from KB summaries.

    Args:
        knowledge_base: Dictionary mapping species keys to KB entries

    Returns:
        Dictionary mapping each species key to a deduplicated list of candidate answer strings
    """
    class_answers = {}
    for species, data in knowledge_base.items():
        answers = [species.lower()]
        sp_clean = species.lower().replace("-", "").replace("_", "").replace(" ", "")

        if species.lower() in SPECIES_SYNONYMS:
            answers.extend(SPECIES_SYNONYMS[species.lower()])
        elif sp_clean in SPECIES_SYNONYMS:
            answers.extend(SPECIES_SYNONYMS[sp_clean])

        if isinstance(data, dict):
            if "wikipedia_title" in data:
                wt = str(data["wikipedia_title"]).lower().strip()
                if wt and wt not in answers:
                    answers.append(wt)
            desc = data.get("description", "") or data.get("vrs", "")
            if desc:
                aka_matches = re.findall(
                    r"(?:also|commonly)\s+known\s+as\s+(?:the\s+)?([a-zA-Z\s\-]+?)(?:,|\.|\(|\)|;)",
                    desc,
                    re.IGNORECASE,
                )
                for aka in aka_matches:
                    clean_aka = aka.strip().lower()
                    if clean_aka and len(clean_aka) < 30 and clean_aka not in answers:
                        answers.append(clean_aka)

        class_answers[species] = list(dict.fromkeys(answers))
    return class_answers


class BLIPInterface:
    """Interface for BLIP model operations supporting VQA candidate ranking and generation."""

    def __init__(
        self,
        model_name: str = "Salesforce/blip-itm-base-coco",
        device: Optional[str] = None,
    ):
        """
        Initialize BLIP interface.

        Args:
            model_name: BLIP model variant (default: "Salesforce/blip-itm-base-coco")
            device: Device to run on ("cuda", "cpu", or None for auto-detect)
        """
        if torch is None or AutoProcessor is None:
            raise ImportError(
                "PyTorch and transformers are required for BLIP. Install with: pip install torch transformers"
            )

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"Loading BLIP model: {model_name} on {self.device}")
        self.model_name = model_name
        self.processor = AutoProcessor.from_pretrained(model_name)
        if "vqa" in model_name.lower():
            self.model = BlipForQuestionAnswering.from_pretrained(model_name).to(
                self.device
            )
        else:
            self.model = BlipForImageTextRetrieval.from_pretrained(model_name).to(
                self.device
            )
        self.model.eval()
        self._prior_cache: Dict[tuple, torch.Tensor] = {}

    def encode_question(self, image: Image.Image, question: str):
        """
        Encode image and question using vision_model and multimodal text_encoder.

        Args:
            image: PIL Image
            question: Question string

        Returns:
            Tuple of (question_embeds, question_attention_mask)
        """
        with torch.no_grad():
            inputs = self.processor(images=image, text=question, return_tensors="pt").to(self.device)
            image_embeds = self.model.vision_model(pixel_values=inputs["pixel_values"])[0]
            image_mask = torch.ones(
                image_embeds.shape[:-1], dtype=torch.long, device=image_embeds.device
            )
            question_embeds = self.model.text_encoder(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_mask,
                return_dict=False,
            )[0]
            return question_embeds, inputs["attention_mask"]

    def score_answers(
        self,
        question_embeds,
        question_mask,
        answers: List[str],
    ):
        """
        Compute log P(answer | image, question) for each candidate answer string.
        Evaluates tokens using text_decoder with cross-attention to question_embeds.

        Args:
            question_embeds: Encoded question embeddings
            question_mask: Question attention mask
            answers: List of candidate answer strings

        Returns:
            Tensor of log-likelihood scores for each candidate answer
        """
        with torch.no_grad():
            tok = self.processor.tokenizer
            bos = self.model.config.text_config.bos_token_id
            sep = tok.sep_token_id
            pad = tok.pad_token_id

            seqs = [
                [bos] + tok(a, add_special_tokens=False)["input_ids"] + [sep]
                for a in answers
            ]
            max_len = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), max_len), pad, dtype=torch.long)
            mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
            for i, s in enumerate(seqs):
                ids[i, : len(s)] = torch.tensor(s)
                mask[i, : len(s)] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)

            n = len(seqs)
            out = self.model.text_decoder(
                input_ids=ids,
                attention_mask=mask,
                encoder_hidden_states=question_embeds.expand(n, -1, -1),
                encoder_attention_mask=question_mask.expand(n, -1),
            )
            logits = out.logits if hasattr(out, "logits") else out[0]
            logp = logits[:, :-1].float().log_softmax(dim=-1)
            tok_logp = logp.gather(-1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
            return (tok_logp * mask[:, 1:]).sum(dim=1)

    def get_prior_scores(
        self,
        question: str,
        flat_answers: List[str],
    ) -> "torch.Tensor":
        """
        Compute or retrieve cached prior log P(answer | neutral_image, question).
        Used for Pointwise Mutual Information (PMI) calibration to remove dataset prior bias.

        Args:
            question: VQA question string
            flat_answers: Flattened list of candidate answers

        Returns:
            Tensor of unconditioned prior log-likelihood scores
        """
        cache_key = (question, tuple(flat_answers))
        if cache_key in self._prior_cache:
            return self._prior_cache[cache_key]

        neutral_image = Image.new("RGB", (224, 224), (128, 128, 128))
        q_embeds, q_mask = self.encode_question(neutral_image, question)
        prior_scores = self.score_answers(q_embeds, q_mask, flat_answers)
        self._prior_cache[cache_key] = prior_scores
        return prior_scores

    def compute_vqa_scores(
        self,
        image_path: str,
        class_answers: Dict[str, List[str]],
        question: str = "what animal is this?",
        calibrate_prior: bool = True,
        beta: float = 0.8,
    ) -> Dict[str, float]:
        """
        Score candidate species by calculating conditional log-likelihood of answers.
        Applies Pointwise Mutual Information (PMI) calibration by default to eliminate
        language prior biases (e.g. overpredicting frequent COCO animals like giraffe/elephant).

        Args:
            image_path: Path to image
            class_answers: Dict mapping species name to list of candidate answers / synonyms
            question: VQA question prompt
            calibrate_prior: If True, subtract unconditioned prior scores (PMI scoring)
            beta: Weight for prior calibration subtraction (default: 0.8)

        Returns:
            Dict mapping each species name to its highest calibrated log-likelihood score
        """
        with torch.no_grad():
            image = (
                Image.open(image_path)
                .convert("RGB")
                .resize((224, 224), Image.Resampling.LANCZOS)
            )
            question_embeds, question_mask = self.encode_question(image, question)
            classes = sorted(list(class_answers.keys()))
            flat_answers, owner = [], []
            for c in classes:
                for a in class_answers[c]:
                    flat_answers.append(a)
                    owner.append(c)

            scores = self.score_answers(question_embeds, question_mask, flat_answers)

            if calibrate_prior:
                prior_scores = self.get_prior_scores(question, flat_answers)
                scores = scores - beta * prior_scores

            class_scores = {}
            for c in classes:
                c_scores = [scores[i] for i, o in enumerate(owner) if o == c]
                class_scores[c] = float(torch.stack(c_scores).max().item())
            return class_scores

    def generate_answer(
        self,
        image_path: str,
        question: str = "what animal is this?",
        max_new_tokens: int = 8,
    ) -> str:
        """
        Generate natural language answer for the given image and question.

        Args:
            image_path: Path to image
            question: Question prompt
            max_new_tokens: Max new tokens to generate

        Returns:
            Generated text string
        """
        with torch.no_grad():
            image = (
                Image.open(image_path)
                .convert("RGB")
                .resize((224, 224), Image.Resampling.LANCZOS)
            )
            inputs = self.processor(images=image, text=question, return_tensors="pt").to(self.device)
            outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
            return self.processor.decode(outputs[0], skip_special_tokens=True)

    @staticmethod
    def parse_label(text: str, label_mapper: Dict[str, str]) -> Optional[str]:
        """
        Parse generated text to a valid species label.

        Args:
            text: Raw generated output text
            label_mapper: Dict mapping token/phrase -> species label

        Returns:
            Parsed species label or None
        """
        t = text.lower().strip()
        if t in label_mapper:
            return label_mapper[t]
        for tok in re.findall(r"[a-z]+|\d+", t):
            if tok in label_mapper:
                return label_mapper[tok]
        return None

    def encode_image(self, image_path: str, normalize: bool = True) -> np.ndarray:
        """Encode image to BLIP projected visual embedding."""
        with torch.no_grad():
            image = Image.open(image_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            vision_outputs = self.model.vision_model(
                pixel_values=inputs.pixel_values, return_dict=True
            )
            image_features = vision_outputs[0][:, 0, :]
            if hasattr(self.model, "vision_proj"):
                image_features = self.model.vision_proj(image_features)
            if normalize:
                image_features = image_features / image_features.norm(
                    dim=-1, keepdim=True
                )
            return image_features.cpu().numpy().squeeze()

    def encode_text(
        self, text: Union[str, List[str]], normalize: bool = True
    ) -> np.ndarray:
        """Encode text to BLIP projected text embedding."""
        with torch.no_grad():
            if isinstance(text, str):
                text = [text]
            inputs = self.processor(
                text=text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)
            text_outputs = self.model.text_encoder(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                return_dict=True,
            )
            text_features = text_outputs[0][:, 0, :]
            if hasattr(self.model, "text_proj"):
                text_features = self.model.text_proj(text_features)
            if normalize:
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            embeddings = text_features.cpu().numpy()
            return embeddings.squeeze() if len(text) == 1 else embeddings

    def compute_similarity(
        self, image_embedding: np.ndarray, text_embeddings: np.ndarray
    ) -> np.ndarray:
        """Cosine similarity helper."""
        if image_embedding.ndim == 1:
            image_embedding = image_embedding.reshape(1, -1)
        if text_embeddings.ndim == 1:
            text_embeddings = text_embeddings.reshape(1, -1)
        similarities = np.dot(image_embedding, text_embeddings.T)
        return similarities.squeeze()

    def encode_knowledge_base(
        self, knowledge_base: Dict[str, Dict], prefix: str = ""
    ) -> Dict[str, np.ndarray]:
        """Helper to encode knowledge base."""
        blip_kb = {}
        for species, data in knowledge_base.items():
            text = data.get("vrs", data.get("description", ""))
            if text:
                full_text = prefix + text if prefix else text
                embedding = self.encode_text(full_text, normalize=True)
                blip_kb[species] = embedding
        return blip_kb
