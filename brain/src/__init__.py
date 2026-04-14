"""
NeuroForge - EEG to Image Generation Engine
=============================================
World's first real-time brain-to-image system using
EEG signals, contrastive CLIP alignment, LLM prompt
fusion, and Stable Diffusion generation.

Modules:
    config          - Centralized configuration
    arduino         - Hardware serial communication
    eeg_processor   - Signal processing pipeline
    eeg_encoder     - Neural network models
    concept_search  - FAISS semantic search
    prompt_builder  - LLM-powered prompt generation
    image_generator - Stable Diffusion pipeline
    display         - Real-time fullscreen UI
"""

__version__ = "2.0.0"
__author__ = "NeuroForge Team"
