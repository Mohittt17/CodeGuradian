"""
Model Loader — Inference Engine
=================================
Loads fine-tuned CodeLlama adapter weights with 4-bit quantization.
Supports both GPU (BitsAndBytes) and CPU fallback.
Implements singleton pattern to avoid reloading between requests.
"""

from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Optional

import torch
import yaml
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline,
)
from peft import PeftModel

logger = logging.getLogger(__name__)

_MODEL_INSTANCE: Optional["ModelLoader"] = None


def get_model() -> "ModelLoader":
    """Singleton accessor — call this from API routes."""
    global _MODEL_INSTANCE
    if _MODEL_INSTANCE is None:
        _MODEL_INSTANCE = ModelLoader()
        _MODEL_INSTANCE.load()
    return _MODEL_INSTANCE


class ModelLoader:
    """
    Manages model lifecycle: load → generate → unload.

    Priority
    --------
    1. Fine-tuned adapter at `adapter_path`
       (loads base + merges LoRA weights)
    2. Base model only (for demo / testing without fine-tuned weights)
    """

    def __init__(self, config_path: str = "./configs/model_config.yaml") -> None:
        with open(config_path) as f:
            self.cfg = yaml.safe_load(f)

        self.base_model_name:  str  = self.cfg["base_model"]["name"]
        self.adapter_path:     str  = self.cfg["inference"]["adapter_path"]
        self.cache_dir:        str  = self.cfg["inference"].get("cache_dir", "./models/cache")
        self.device_map:       str  = self.cfg["inference"].get("device_map", "auto")
        self.max_new_tokens:   int  = self.cfg["generation"]["max_new_tokens"]
        self.temperature:      float= self.cfg["generation"]["temperature"]
        self.top_p:            float= self.cfg["generation"]["top_p"]
        self.rep_penalty:      float= self.cfg["generation"].get("repetition_penalty", 1.1)

        self.tokenizer: Optional[AutoTokenizer]          = None
        self.model:     Optional[AutoModelForCausalLM]   = None
        self.pipe:      Optional[any]                    = None
        self._loaded:   bool                             = False

    # ------------------------------------------------------------------

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Load model and tokenizer (call once at server startup)."""
        qcfg   = self.cfg.get("quantization", {})
        use_4bit = qcfg.get("load_in_4bit", True) and torch.cuda.is_available()

        bnb_config = None
        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            logger.info("Loading model with 4-bit QLoRA quantization (GPU)")
        else:
            logger.info("Loading model in FP32 (CPU fallback — may be slow)")

        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
            cache_dir=self.cache_dir,
        )
        self.tokenizer.pad_token    = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            quantization_config=bnb_config,
            device_map=self.device_map if use_4bit else "cpu",
            torch_dtype=torch.bfloat16 if use_4bit else torch.float32,
            trust_remote_code=True,
            cache_dir=self.cache_dir,
        )

        # Merge LoRA adapter if fine-tuned weights exist
        if Path(self.adapter_path).exists():
            logger.info("Loading LoRA adapter from %s", self.adapter_path)
            self.model = PeftModel.from_pretrained(base_model, self.adapter_path)
            logger.info("LoRA adapter merged ✓")
        else:
            logger.warning(
                "Adapter not found at %s — using base model only. "
                "Run `scripts/train_model.py` to fine-tune first.",
                self.adapter_path,
            )
            self.model = base_model

        self.model.eval()

        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            torch_dtype=torch.bfloat16 if use_4bit else torch.float32,
            device_map=self.device_map if use_4bit else None,
        )

        self._loaded = True
        logger.info("Model ready ✓  [%s]", self.base_model_name)

    def generate(self, prompt: str) -> str:
        """Run inference and return generated text (completion only)."""
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        outputs = self.pipe(
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            repetition_penalty=self.rep_penalty,
            do_sample=self.temperature > 0,
            return_full_text=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        return outputs[0]["generated_text"].strip()

    def unload(self) -> None:
        """Free GPU memory."""
        del self.model
        del self.tokenizer
        del self.pipe
        self.model = self.tokenizer = self.pipe = None
        self._loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Model unloaded and memory freed.")
