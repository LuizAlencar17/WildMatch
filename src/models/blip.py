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
    from transformers import AutoProcessor, BlipForQuestionAnswering
except ImportError:
    torch = None
    AutoProcessor = None
    BlipForQuestionAnswering = None


class BLIPInterface:
    """Interface for BLIP model operations supporting VQA candidate ranking and generation."""

    def __init__(
        self,
        model_name: str = "Salesforce/blip-vqa-base",
        device: Optional[str] = None,
    ):
        """
        Initialize BLIP interface.

        Args:
            model_name: BLIP model variant (default: "Salesforce/blip-vqa-base")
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
        self.model = BlipForQuestionAnswering.from_pretrained(model_name).to(
            self.device
        )
        self.model.eval()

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

    def compute_vqa_scores(
        self,
        image_path: str,
        class_answers: Dict[str, List[str]],
        question: str = "what animal is this?",
    ) -> Dict[str, float]:
        """
        Score candidate species by calculating conditional log-likelihood of answers.

        Args:
            image_path: Path to image
            class_answers: Dict mapping species name to list of candidate answers / synonyms
            question: VQA question prompt

        Returns:
            Dict mapping each species name to its highest log-likelihood score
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
        """Helper for image encoding."""
        with torch.no_grad():
            image = (
                Image.open(image_path)
                .convert("RGB")
                .resize((224, 224), Image.Resampling.LANCZOS)
            )
            inputs = self.processor(images=image, return_tensors="pt").to(self.device)
            vision_outputs = self.model.vision_model(
                pixel_values=inputs.pixel_values, return_dict=True
            )
            image_features = vision_outputs[0][:, 0, :]
            if normalize:
                image_features = image_features / image_features.norm(
                    dim=-1, keepdim=True
                )
            return image_features.cpu().numpy().squeeze()

    def encode_text(
        self, text: Union[str, List[str]], normalize: bool = True
    ) -> np.ndarray:
        """Helper for text encoding."""
        with torch.no_grad():
            if isinstance(text, str):
                text = [text]
            inputs = self.processor(
                text=text, return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            text_outputs = self.model.text_encoder(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                return_dict=True,
            )
            text_features = text_outputs[0][:, 0, :]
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
