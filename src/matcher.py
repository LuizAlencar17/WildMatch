"""
LLM matching module for species identification.
Supports both Google Gemini models and OpenAI GPT models.
"""

import os
from typing import Dict, Optional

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


class SpeciesMatcher:
    """Match visual descriptions to species using LLMs."""

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        google_api_key: Optional[str] = None,
    ):
        """
        Initialize the species matcher.

        Args:
            openai_api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            google_api_key: Google Gemini API key (defaults to GOOGLE_API_KEY or GEMINI_API_KEY env var)
        """
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.google_api_key = (
            google_api_key
            or os.getenv("GOOGLE_API_KEY")
            or os.getenv("GEMINI_API_KEY")
        )

        self.openai_client = None
        if self.openai_api_key and OpenAI is not None:
            self.openai_client = OpenAI(api_key=self.openai_api_key)

        self.google_client = None
        if self.google_api_key and genai is not None:
            self.google_client = genai.Client(api_key=self.google_api_key)

        # Backward compatibility attribute
        self.client = self.openai_client

    def match_caption_to_species(
        self,
        caption: str,
        knowledge_base: Dict[str, Dict],
        model: str = "gemini-3.5-flash",
        provider: Optional[str] = None,
    ) -> Optional[str]:
        """
        Use LLM to match a visual description to the most likely species.
        Follows the prompt from Appendix G of the WildMatch paper.

        Args:
            caption: Visual description of the animal
            knowledge_base: Dict mapping species to descriptions
            model: Model to use (e.g., 'gemini-3.5-flash', 'gpt-4o-mini')
            provider: Explicit provider ('google' or 'openai'). If None, automatically inferred.

        Returns:
            Predicted species name
        """
        # Determine provider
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

        # Format knowledge base
        kb_text_lines = []
        species_names = []

        for species, data in knowledge_base.items():
            if data and data.get("description"):
                species_names.append(species)
                kb_text_lines.append(f"{species}: {data['description']}")

        kb_text = "\n\n".join(kb_text_lines)
        species_list_str = ", ".join(species_names)

        system_msg = "You are an AI expert in biology specialized in animal species identification."

        user_msg = f"""You are given a knowledge base of animal species and their visual appearance:

{kb_text}

Now you are given the following detailed description of an animal seen in a photograph:

\"\"\"{caption}\"\"\"

Task:
- Choose the single most likely species from this list: [{species_list_str}]
- Answer with exactly one of these names, nothing else.
"""

        try:
            if provider == "google":
                if self.google_client is None:
                    raise ValueError(
                        "Google GenAI client not initialized. Set GOOGLE_API_KEY or GEMINI_API_KEY."
                    )

                config = (
                    types.GenerateContentConfig(
                        system_instruction=system_msg,
                        temperature=0.0,
                    )
                    if types is not None
                    else None
                )

                response = self.google_client.models.generate_content(
                    model=model,
                    contents=user_msg,
                    config=config,
                )
                answer = response.text.strip() if response and response.text else ""

            else:
                if self.openai_client is None:
                    raise ValueError(
                        "OpenAI client not initialized. Set OPENAI_API_KEY."
                    )

                completion = self.openai_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.0,
                )
                answer = completion.choices[0].message.content.strip()

            # Post-process to ensure it's one of the species names
            if answer not in species_names:
                # Try fuzzy matching
                answer_lower = answer.lower()
                for sp in species_names:
                    if sp.lower() in answer_lower or answer_lower in sp.lower():
                        return sp
                # Default to first species if no match
                print(
                    f"⚠ Warning: LLM returned '{answer}' which is not in species list"
                )
                return species_names[0] if species_names else None

            return answer

        except Exception as e:
            print(f"❌ Error in LLM matching: {e}")
            return None
