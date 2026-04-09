"""
Generate Dataset Script
========================
Usage:
    python scripts/generate_dataset.py [--max-prs 500] [--repos apache/spark]
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.github_collector import GitHubCollector
from data.dataset_generator import DatasetGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Generate training dataset")
    parser.add_argument("--max-prs",    type=int, default=300,   help="Max PRs per repo")
    parser.add_argument("--target",     type=int, default=80_000, help="Target dataset size")
    parser.add_argument("--skip-github", action="store_true",     help="Skip GitHub collection (use existing raw data)")
    parser.add_argument("--repos",      nargs="+", default=None,  help="Repos to collect from")
    args = parser.parse_args()

    # 1. Collect from GitHub
    if not args.skip_github:
        token = os.environ.get("GITHUB_TOKEN", "")
        if not token:
            logger.warning("GITHUB_TOKEN not set. GitHub collection will fail.")
        else:
            logger.info("Starting GitHub data collection…")
            collector = GitHubCollector(token=token)
            total     = collector.collect_all(
                repos=args.repos,
                max_prs_per_repo=args.max_prs,
            )
            logger.info("GitHub collection: %d PR records saved.", total)

    # 2. Generate + augment dataset
    logger.info("Generating training dataset (target: %d)…", args.target)
    gen = DatasetGenerator(target_size=args.target)
    train_n, val_n, test_n = gen.generate()

    logger.info("=" * 50)
    logger.info("Dataset Generation Complete")
    logger.info("  Train : %d", train_n)
    logger.info("  Val   : %d", val_n)
    logger.info("  Test  : %d", test_n)
    logger.info("  Total : %d", train_n + val_n + test_n)
    logger.info("=" * 50)


if __name__ == "__main__":
    main()
