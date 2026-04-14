"""
NeuroForge — Setup Script
Install: pip install -e .
"""

from setuptools import setup, find_packages

setup(
    name="neuroforge",
    version="2.0.0",
    description="Real-time EEG-to-Image generation using brain signals",
    long_description=open("README.md").read() if __import__("os").path.exists("README.md") else "",
    long_description_content_type="text/markdown",
    author="NeuroForge Team",
    python_requires=">=3.9",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy>=1.24.0",
        "diffusers>=0.25.0",
        "transformers>=4.35.0",
        "accelerate>=0.25.0",
        "safetensors>=0.4.0",
        "faiss-cpu>=1.7.4",
        "mne>=1.5.0",
        "scipy>=1.11.0",
        "pyserial>=3.5",
        "opencv-python>=4.8.0",
        "matplotlib>=3.7.0",
        "scikit-learn>=1.3.0",
        "joblib>=1.3.0",
        "tqdm>=4.66.0",
        "requests>=2.31.0",
    ],
    entry_points={
        "console_scripts": [
            "neuroforge=neuroforge_final:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
