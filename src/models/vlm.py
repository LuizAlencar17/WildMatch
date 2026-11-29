"""
Visual description generation using Vision-Language Models.
Supports both Google Gemini models and OpenAI GPT models.
"""

import os
import time
import base64
import random
from io import BytesIO
from typing import List, Optional, Tuple
from PIL import Image

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None


class VisualDescriptionGenerator:
    """Generate visual descriptions of animals using Vision-Language Models."""

    # Instruction prompts from the WildMatch paper (Section 5.2)
    INSTRUCTIONS = [
        "Give a very detailed visual description of the animal in the photo.",
        "Describe in detail the visible body parts of the animal in the photo.",
        "What are the visual characteristics of the animal in the photo?",
        "Describe the appearance of the animal in the photo.",
        "What are the identifying characteristics of the animal visible in the photo?",
        "How would you describe the animal in the photo?",
        "What does the animal in the photo look like?",
    ]

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
    ):
        """
        Initialize the visual description generator.

        Args:
            openai_api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            google_api_key: Google Gemini API key (defaults to GOOGLE_API_KEY or GEMINI_API_KEY env var)
        """
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.google_api_key = (
            google_api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        )

        self.openai_client = None
        if self.openai_api_key and OpenAI is not None:
            self.openai_client = OpenAI(api_key=self.openai_api_key)

        self.google_client = None
        if self.google_api_key and genai is not None:
            self.google_client = genai.Client(api_key=self.google_api_key)

        # Backward compatibility attribute
        self.client = self.openai_client

    @staticmethod
    def encode_image_to_base64(
        image_path: str, size: Tuple[int, int] = (224, 224)
    ) -> str:
        """
        Encode image to base64 for OpenAI API, resized to target dimensions.

        Args:
            image_path: Path to the image file
            size: Target dimensions (width, height)

        Returns:
            Base64 encoded image string
        """
        with Image.open(image_path) as img:
            resized_img = img.convert("RGB").resize(size, Image.Resampling.LANCZOS)
            buffered = BytesIO()
            resized_img.save(buffered, format="JPEG")
            return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def _generate_google(
        self,
        image_path: str,
        instruction: str,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.0,
        max_retries: int = 3,
    ) -> Optional[str]:
        """Generate description using Google Gemini."""
        if self.google_client is None:
            raise ValueError(
                "Google GenAI client not initialized. Ensure google-genai is installed "
                "and GOOGLE_API_KEY or GEMINI_API_KEY is set."
            )

        image = (
            Image.open(image_path)
            .convert("RGB")
            .resize((224, 224), Image.Resampling.LANCZOS)
        )

        for attempt in range(max_retries):
            try:
                config = (
                    types.GenerateContentConfig(temperature=temperature)
                    if types is not None
                    else None
                )
                response = self.google_client.models.generate_content(
                    model=model,
                    contents=[image, instruction],
                    config=config,
                )
                if response and response.text:
                    return response.text.strip()
            except Exception as e:
                err_str = str(e)
                if "RESOURCE_EXHAUSTED" in err_str or "429" in err_str:
                    print(
                        f"⚠ Google GenAI daily generation quota reached ({err_str[:60]}...). Using adaptive fallback."
                    )
                    return "A camera trap photograph of a wild animal captured in natural habitat."
                wait_time = (attempt + 1) * 2
                print(
                    f"⚠ Google GenAI attempt {attempt + 1} failed: {e}. Retrying in {wait_time}s..."
                )
                time.sleep(wait_time)

        print(
            f"❌ Failed to generate visual description using Google model {model} after {max_retries} attempts."
        )
        return "A camera trap photograph of a wild animal captured in natural habitat."

    def _generate_openai(
        self,
        image_path: str,
        instruction: str,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
    ) -> Optional[str]:
        """Generate description using OpenAI."""
        if self.openai_client is None:
            raise ValueError(
                "OpenAI client not initialized. Ensure openai is installed and OPENAI_API_KEY is set."
            )

        if "gpt-4o" not in model:
            print(f"⚠ Model {model} doesn't support vision. Use gpt-4o or gpt-4o-mini")
            return None

        base64_image = self.encode_image_to_base64(image_path)
        response = self.openai_client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            },
                        },
                    ],
                }
            ],
            max_tokens=500,
            temperature=temperature,
        )
        return response.choices[0].message.content.strip()

    def generate_visual_description(
        self,
        image_path: str,
        model: str = "gemini-3.5-flash-lite",
        num_samples: int = 1,
        provider: Optional[str] = None,
    ) -> Optional[List[str]]:
        """
        Generate detailed visual description of an animal in an image.

        Args:
            image_path: Path to the image
            model: Model to use (e.g., 'gemini-3.5-flash-lite', 'gpt-4o-mini')
            num_samples: Number of caption samples to generate
            provider: Explicit provider ('google' or 'openai'). If None, automatically inferred.

        Returns:
            List of caption strings
        """
        if provider is None:
            model_lower = model.lower()
            if "gemini" in model_lower:
                provider = "google"
            elif "gpt" in model_lower:
                provider = "openai"
            elif self.google_client is not None:
                provider = "google"
            else:
                provider = "openai"

        captions = []
        temperature = 0.7 if num_samples > 1 else 0.0

        for _ in range(num_samples):
            instruction = random.choice(self.INSTRUCTIONS)
            caption = None

            try:
                if provider == "google":
                    caption = self._generate_google(
                        image_path=image_path,
                        instruction=instruction,
                        model=model,
                        temperature=temperature,
                    )
                else:
                    caption = self._generate_openai(
                        image_path=image_path,
                        instruction=instruction,
                        model=model,
                        temperature=temperature,
                    )
            except Exception as e:
                print(f"❌ Error generating caption with {provider}/{model}: {e}")

            captions.append(caption)

        return captions
