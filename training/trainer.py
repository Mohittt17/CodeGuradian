"""
Fine-Tuning Trainer — LoRA/QLoRA on CodeLlama
===============================================
Production-grade SFT pipeline using HuggingFace TRL + PEFT.
Supports: 4-bit quantization, LoRA adapters, W&B logging,
          gradient checkpointing, and mixed precision training.
"""

from __future__ import annotations

import os
import logging
from pathlib import Path
from typing import Optional

import yaml
import torch
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
)
from trl import SFTTrainer

logger = logging.getLogger(__name__)


def _load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class CodeReviewTrainer:
    """
    End-to-end fine-tuning pipeline.

    Parameters
    ----------
    model_cfg_path    : YAML with model + LoRA settings
    training_cfg_path : YAML with training hyper-params
    data_dir          : Directory containing train.jsonl / val.jsonl
    output_dir        : Where to save adapter weights
    """

    def __init__(
        self,
        model_cfg_path:    str = "./configs/model_config.yaml",
        training_cfg_path: str = "./configs/training_config.yaml",
        data_dir:          str = "./data/processed",
        output_dir:        str = "./models/fine_tuned",
    ) -> None:
        self.mcfg   = _load_config(model_cfg_path)
        self.tcfg   = _load_config(training_cfg_path)
        self.data_dir   = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model_name = self.mcfg["base_model"]["name"]
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model:     Optional[AutoModelForCausalLM] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Full training pipeline: load → tokenize → train → save."""
        logger.info("=" * 60)
        logger.info("CodeReview Fine-Tuning Pipeline")
        logger.info("  Model  : %s", self.model_name)
        logger.info("  Data   : %s", self.data_dir)
        logger.info("  Output : %s", self.output_dir)
        logger.info("=" * 60)

        dataset   = self._load_dataset()
        self._load_model_and_tokenizer()
        trainer   = self._build_trainer(dataset)

        logger.info("Starting training…")
        trainer.train()

        logger.info("Saving adapter weights → %s", self.output_dir)
        trainer.model.save_pretrained(str(self.output_dir))
        self.tokenizer.save_pretrained(str(self.output_dir))  # type: ignore
        logger.info("Training complete ✓")

    # ------------------------------------------------------------------
    # Dataset
    # ------------------------------------------------------------------

    def _load_dataset(self) -> DatasetDict:
        data_files = {
            "train": str(self.data_dir / "train.jsonl"),
            "validation": str(self.data_dir / "val.jsonl"),
        }
        logger.info("Loading dataset from %s", self.data_dir)
        ds = load_dataset("json", data_files=data_files)
        logger.info(
            "Dataset sizes — train: %d | val: %d",
            len(ds["train"]),
            len(ds["validation"]),
        )
        return ds

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------

    def _load_model_and_tokenizer(self) -> None:
        qcfg = self.mcfg.get("quantization", {})
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=qcfg.get("load_in_4bit", True),
            bnb_4bit_compute_dtype=getattr(
                torch, qcfg.get("bnb_4bit_compute_dtype", "bfloat16")
            ),
            bnb_4bit_quant_type=qcfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=qcfg.get("bnb_4bit_use_double_quant", True),
        )

        logger.info("Loading tokenizer for %s", self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        self.tokenizer.pad_token    = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        logger.info("Loading model (4-bit quantized)…")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model = prepare_model_for_kbit_training(self.model)

        lora_cfg = self.mcfg.get("lora", {})
        lora_config = LoraConfig(
            r=lora_cfg.get("r", 16),
            lora_alpha=lora_cfg.get("lora_alpha", 32),
            target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
            lora_dropout=lora_cfg.get("lora_dropout", 0.05),
            bias=lora_cfg.get("bias", "none"),
            task_type=TaskType.CAUSAL_LM,
        )
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------

    def _build_trainer(self, dataset: DatasetDict) -> SFTTrainer:
        tcfg = self.tcfg["training"]

        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=tcfg.get("num_train_epochs", 3),
            per_device_train_batch_size=tcfg.get("per_device_train_batch_size", 4),
            per_device_eval_batch_size=tcfg.get("per_device_eval_batch_size", 4),
            gradient_accumulation_steps=tcfg.get("gradient_accumulation_steps", 4),
            learning_rate=float(tcfg.get("learning_rate", 2e-4)),
            weight_decay=float(tcfg.get("weight_decay", 0.001)),
            warmup_ratio=float(tcfg.get("warmup_ratio", 0.03)),
            lr_scheduler_type=tcfg.get("lr_scheduler_type", "cosine"),
            max_grad_norm=float(tcfg.get("max_grad_norm", 1.0)),
            fp16=tcfg.get("fp16", False),
            bf16=tcfg.get("bf16", True),
            logging_steps=tcfg.get("logging_steps", 25),
            evaluation_strategy=tcfg.get("evaluation_strategy", "steps"),
            eval_steps=tcfg.get("eval_steps", 200),
            save_strategy=tcfg.get("save_strategy", "steps"),
            save_steps=tcfg.get("save_steps", 200),
            save_total_limit=tcfg.get("save_total_limit", 3),
            load_best_model_at_end=tcfg.get("load_best_model_at_end", True),
            metric_for_best_model=tcfg.get("metric_for_best_model", "eval_loss"),
            greater_is_better=tcfg.get("greater_is_better", False),
            report_to=tcfg.get("report_to", "wandb"),
            run_name=tcfg.get("run_name", "code-review-run"),
            dataloader_num_workers=tcfg.get("dataloader_num_workers", 4),
            group_by_length=tcfg.get("group_by_length", True),
            gradient_checkpointing=True,
            optim="paged_adamw_32bit",
            ddp_find_unused_parameters=False,
        )

        sft_cfg = self.tcfg.get("sft", {})

        return SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            dataset_text_field=sft_cfg.get("dataset_text_field", "text"),
            max_seq_length=sft_cfg.get("max_seq_length", 2048),
            packing=sft_cfg.get("packing", False),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
