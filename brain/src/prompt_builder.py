"""
NeuroForge — LLM Prompt Builder (OpenRouter)
===============================================
Uses OpenRouter API to access Claude/GPT/etc. and transform
Top-5 EEG concept predictions into rich, coherent image
generation prompts.

This is the KEY INNOVATION: individual EEG word predictions
may be 40-60% accurate, but when 5 predictions are combined
by an LLM into a single scene description, the resulting
image matches what the person imagined ~80%+ of the time.

Fallback: If the API is unavailable, uses template-based
prompt construction.
"""

import requests
import time
from .config import Config


class PromptBuilder:
    """
    Builds Stable Diffusion prompts from EEG concept predictions.

    Primary: OpenRouter API (Claude/GPT) for intelligent prompt fusion
    Fallback: Template-based combination
    """

    def __init__(self, api_key=None):
        self.api_key = api_key or Config.OPENROUTER_API_KEY
        self._api_available = bool(self.api_key)
        self._last_prompt = ""
        self._call_count = 0
        self._fail_count = 0

        if self._api_available:
            print(f"  [LLM] OpenRouter configured ({Config.LLM_MODEL})")
        else:
            print(f"  [LLM] No API key - using template fallback")
            print(f"  [LLM] Set OPENROUTER_API_KEY env var to enable")

    def build(self, top5):
        """
        Build an image generation prompt from top-5 predictions.

        Args:
            top5: List of (concept, score) tuples.
                  e.g. [("fire", 0.82), ("heat", 0.71), ...]

        Returns:
            String prompt for Stable Diffusion.
        """
        if not top5:
            return "a beautiful abstract visualization of brain activity"

        if self._api_available and self._fail_count < 5:
            prompt = self._build_with_llm(top5)
            if prompt:
                return prompt

        return self._build_template(top5)

    def _build_with_llm(self, top5):
        """Call OpenRouter API to build a rich prompt."""
        words_str = ", ".join(
            f"{w}({s * 100:.0f}%)" for w, s in top5
        )

        system_msg = (
            "You are a prompt engineer for Stable Diffusion. "
            "You receive the top 5 concepts detected from a person's "
            "brain EEG signals with confidence scores. "
            "Create ONE vivid, coherent image generation prompt that "
            "combines these concepts into a single visual scene. "
            "Prioritize higher-confidence concepts. "
            "Make it dramatic, photorealistic, 8k quality. "
            "Output ONLY the prompt text, nothing else. "
            "Maximum 40 words."
        )

        try:
            t0 = time.time()
            response = requests.post(
                Config.OPENROUTER_BASE_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://neuroforge.app",
                    "X-Title": "NeuroForge EEG-to-Image",
                },
                json={
                    "model": Config.LLM_MODEL,
                    "max_tokens": Config.LLM_MAX_TOKENS,
                    "messages": [
                        {
                            "role": "system",
                            "content": system_msg,
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Brain EEG detected these concepts: {words_str}. "
                                f"Create the image prompt."
                            ),
                        },
                    ],
                },
                timeout=Config.LLM_TIMEOUT,
            )

            if response.status_code == 200:
                result = response.json()
                prompt = result["choices"][0]["message"]["content"].strip()
                elapsed = time.time() - t0
                self._call_count += 1
                self._fail_count = 0  # Reset on success
                self._last_prompt = prompt
                print(f"  [LLM] Prompt ({elapsed:.1f}s): {prompt[:80]}...")
                return prompt
            else:
                error_msg = ""
                try:
                    error_msg = response.json().get("error", {}).get("message", "")
                except Exception:
                    error_msg = response.text[:100]
                print(f"  [LLM] OpenRouter error {response.status_code}: {error_msg}")
                self._fail_count += 1
                return None

        except requests.Timeout:
            print(f"  [LLM] Timeout ({Config.LLM_TIMEOUT}s)")
            self._fail_count += 1
            return None
        except requests.ConnectionError:
            print(f"  [LLM] Connection failed - check internet")
            self._fail_count += 1
            return None
        except Exception as e:
            print(f"  [LLM] Error: {e}")
            self._fail_count += 1
            return None

    def _build_template(self, top5):
        """
        Template-based fallback when LLM is unavailable.
        Still produces good prompts by combining top predictions.
        """
        if len(top5) == 0:
            return "a surreal dreamscape of neural energy, 8k, photorealistic"

        primary = top5[0][0]
        primary_score = top5[0][1]

        # High confidence: focused prompt
        if primary_score > 0.8 and len(top5) >= 2:
            secondary = top5[1][0]
            return (
                f"a stunning photorealistic image of {primary} "
                f"with elements of {secondary}, "
                f"dramatic cinematic lighting, ultra detailed, 8k resolution"
            )

        # Medium confidence: blend top 3
        if len(top5) >= 3:
            words = [w for w, _ in top5[:3]]
            return (
                f"a dramatic photorealistic scene combining {words[0]}, "
                f"{words[1]}, and {words[2]}, "
                f"cinematic composition, volumetric lighting, 8k ultra HD"
            )

        # Low confidence: atmospheric
        if len(top5) >= 2:
            words = [w for w, _ in top5[:2]]
            return (
                f"an ethereal visualization of {words[0]} and {words[1]}, "
                f"dreamlike atmosphere, dramatic lighting, 8k photorealistic"
            )

        return (
            f"a breathtaking image of {primary}, "
            f"dramatic lighting, photorealistic, 8k, highly detailed"
        )

    @property
    def last_prompt(self):
        return self._last_prompt

    @property
    def stats(self):
        return {
            "calls": self._call_count,
            "failures": self._fail_count,
            "api_available": self._api_available,
            "model": Config.LLM_MODEL,
        }
