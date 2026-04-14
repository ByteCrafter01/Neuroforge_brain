"""
NeuroForge — Image Generator
===============================
Stable Diffusion pipeline for generating images from
LLM-crafted prompts derived from EEG brain signals.

Features:
    - Lazy model loading (only loads when first image requested)
    - GPU memory optimization with float16
    - Thread-safe generation with lock
    - Placeholder fallback when SD is unavailable
    - Negative prompt for quality control
"""

import numpy as np
import torch
import cv2
import threading
import time
from .config import Config


# Negative prompt to avoid low-quality generations
NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, deformed, ugly, "
    "watermark, text, logo, signature, cropped, "
    "out of frame, worst quality, low resolution, "
    "jpeg artifacts, duplicate, morbid, mutilated"
)


class ImageGenerator:
    """
    Stable Diffusion image generation pipeline.
    Thread-safe, lazy-loaded, with graceful fallback.
    """

    def __init__(self):
        self._pipe = None
        self._loaded = False
        self._available = False
        self._lock = threading.Lock()
        self._gen_count = 0
        self._total_time = 0.0

    def load(self):
        """
        Load the Stable Diffusion pipeline.
        Called once at startup or lazily on first generate().
        """
        if self._loaded:
            return self._available

        print(f"  [SD] Loading Stable Diffusion ({Config.SD_MODEL})...")
        try:
            from diffusers import StableDiffusionPipeline

            load_kwargs = {
                "torch_dtype": Config.SD_DTYPE,
            }
            if Config.HF_TOKEN:
                load_kwargs["token"] = Config.HF_TOKEN

            self._pipe = StableDiffusionPipeline.from_pretrained(
                Config.SD_MODEL,
                **load_kwargs,
            ).to(Config.DEVICE)

            # Disable safety checker for speed (academic use)
            self._pipe.safety_checker = None
            self._pipe.requires_safety_checker = False

            # Enable memory optimizations if available
            try:
                self._pipe.enable_attention_slicing()
            except Exception:
                pass

            self._available = True
            self._loaded = True
            print(f"  [SD] Loaded on {Config.DEVICE}")
            return True

        except ImportError:
            print(f"  [SD] diffusers not installed - using placeholders")
            self._loaded = True
            return False
        except Exception as e:
            print(f"  [SD] Load failed: {e} - using placeholders")
            self._loaded = True
            return False

    def generate(self, prompt, width=None, height=None):
        """
        Generate an image from a text prompt.

        Args:
            prompt: Text description for image generation
            width: Output width (default from config)
            height: Output height (default from config)

        Returns:
            BGR numpy array (H, W, 3) uint8
        """
        if not self._loaded:
            self.load()

        width = width or Config.SD_WIDTH
        height = height or Config.SD_HEIGHT

        if not self._available or self._pipe is None:
            return self._generate_placeholder(prompt, width, height)

        with self._lock:
            try:
                t0 = time.time()

                result = self._pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    num_inference_steps=Config.SD_STEPS,
                    guidance_scale=Config.SD_GUIDANCE,
                    width=width,
                    height=height,
                )

                elapsed = time.time() - t0
                self._gen_count += 1
                self._total_time += elapsed

                img_rgb = np.array(result.images[0])
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

                print(f"  [SD] Generated in {elapsed:.1f}s "
                      f"(avg: {self._total_time / self._gen_count:.1f}s)")

                return img_bgr

            except Exception as e:
                print(f"  [SD] Generation failed: {e}")
                return self._generate_placeholder(prompt, width, height)

    def _generate_placeholder(self, prompt, width, height):
        """
        Generate a styled placeholder image when SD is unavailable.
        Shows the prompt text on a dark gradient background.
        """
        img = np.zeros((height, width, 3), dtype=np.uint8)

        # Gradient background
        for y in range(height):
            t = y / height
            r = int(10 + 25 * t)
            g = int(15 + 20 * t)
            b = int(40 + 30 * t)
            img[y, :] = (b, g, r)

        # Border glow
        cv2.rectangle(img, (4, 4), (width - 5, height - 5), (0, 180, 255), 2)

        # Title
        cv2.putText(
            img, "NEUROFORGE",
            (width // 2 - 180, 60),
            cv2.FONT_HERSHEY_SIMPLEX, 1.5,
            (0, 200, 255), 3, cv2.LINE_AA,
        )
        cv2.putText(
            img, "Image Generation",
            (width // 2 - 140, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (100, 100, 100), 1, cv2.LINE_AA,
        )

        # Prompt text (word-wrapped)
        words = prompt.split()
        lines = []
        current_line = ""
        max_chars = width // 18

        for word in words:
            if len(current_line) + len(word) + 1 > max_chars:
                lines.append(current_line.strip())
                current_line = word + " "
            else:
                current_line += word + " "
        if current_line.strip():
            lines.append(current_line.strip())

        y_start = height // 2 - len(lines) * 20
        for i, line in enumerate(lines[:8]):
            alpha = 1.0 - (i * 0.05)
            color = (
                int(200 * alpha),
                int(200 * alpha),
                int(255 * alpha),
            )
            cv2.putText(
                img, line,
                (40, y_start + i * 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                color, 1, cv2.LINE_AA,
            )

        # Brain wave decoration at bottom
        wave_y = height - 60
        pts = []
        for x in range(0, width, 3):
            t = x / width * 8 * np.pi
            y = int(wave_y + 20 * np.sin(t) * np.exp(-0.3 * abs(t - 4 * np.pi)))
            pts.append((x, y))
        for i in range(1, len(pts)):
            cv2.line(img, pts[i - 1], pts[i], (0, 150, 200), 1, cv2.LINE_AA)

        return img

    @property
    def is_available(self):
        return self._available

    @property
    def stats(self):
        avg = self._total_time / max(self._gen_count, 1)
        return {
            "available": self._available,
            "generated": self._gen_count,
            "avg_time": f"{avg:.1f}s",
        }


# Need numpy for placeholder wave
import numpy as np
