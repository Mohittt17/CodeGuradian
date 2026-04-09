"""
setup.py — LLM Code Review Assistant
"""

from setuptools import setup, find_packages

setup(
    name="llm-code-review-assistant",
    version="1.0.0",
    description="LLM-Powered Automated Code Review using fine-tuned CodeLlama",
    author="ML Engineer",
    python_requires=">=3.11",
    packages=find_packages(exclude=["tests*", "notebooks*", "scripts*"]),
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.38.0",
        "peft>=0.9.0",
        "trl>=0.8.0",
        "fastapi>=0.109.0",
        "uvicorn[standard]>=0.27.0",
        "pydantic>=2.5.0",
        "streamlit>=1.32.0",
        "requests>=2.31.0",
        "pyyaml>=6.0.1",
        "scikit-learn>=1.4.0",
        "numpy>=1.26.0",
    ],
    entry_points={
        "console_scripts": [
            "code-review-api=api.main:app",
        ]
    },
)
