"""
Train Model Script
===================
Usage:
    python scripts/train_model.py [--model-config configs/model_config.yaml]
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from training.trainer import CodeReviewTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune CodeLlama for code review")
    parser.add_argument("--model-config",    default="./configs/model_config.yaml")
    parser.add_argument("--training-config", default="./configs/training_config.yaml")
    parser.add_argument("--data-dir",        default="./data/processed")
    parser.add_argument("--output-dir",      default="./models/fine_tuned")
    args = parser.parse_args()

    try:
        import torch
        gpu_available = torch.cuda.is_available()
        if gpu_available:
            logger.info("GPU: %s (%s)", torch.cuda.get_device_name(0),
                        f"{torch.cuda.get_device_properties(0).total_memory // (1024**3)} GB")
        else:
            logger.warning("No GPU detected. Training will be very slow on CPU.")
    except ImportError:
        logger.warning("PyTorch not installed. Cannot check GPU.")

    logger.info("Starting fine-tuning pipeline…")
    trainer = CodeReviewTrainer(
        model_cfg_path=args.model_config,
        training_cfg_path=args.training_config,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
    )
    trainer.run()
    logger.info("Training complete! Adapter saved to %s", args.output_dir)


if __name__ == "__main__":
    main()
