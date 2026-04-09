"""
Evaluation Engine
==================
Computes Precision, Recall, F1, FPR, BLEU, ROUGE-L for the
code review model. Benchmarks against rule-based linters.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Classification Evaluator
# ---------------------------------------------------------------------------

class ClassificationEvaluator:
    """
    Evaluates bug/issue classification performance.

    Target metrics (from resume):
    - Recall  ≥ 73% on known anti-patterns
    - FPR     ≤  8%
    """

    ISSUE_LABELS = ["bug", "security", "code_smell", "style", "performance", "clean"]

    def __init__(self, target_recall: float = 0.73, target_fpr: float = 0.08) -> None:
        self.target_recall = target_recall
        self.target_fpr    = target_fpr

    def evaluate(
        self,
        y_true: List[str],
        y_pred: List[str],
    ) -> Dict[str, Any]:
        """Compute full classification report + custom metrics."""
        report = classification_report(
            y_true, y_pred,
            labels=self.ISSUE_LABELS,
            output_dict=True,
            zero_division=0,
        )

        cm   = confusion_matrix(y_true, y_pred, labels=self.ISSUE_LABELS)
        fprs = self._per_class_fpr(cm)
        macro_fpr = float(np.mean(list(fprs.values())))

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )

        meets_recall = recall >= self.target_recall
        meets_fpr    = macro_fpr <= self.target_fpr

        result = {
            "macro_precision": round(float(precision), 4),
            "macro_recall":    round(float(recall), 4),
            "macro_f1":        round(float(f1), 4),
            "macro_fpr":       round(macro_fpr, 4),
            "per_class_fpr":   {k: round(v, 4) for k, v in fprs.items()},
            "meets_recall_target": meets_recall,
            "meets_fpr_target":    meets_fpr,
            "classification_report": report,
        }

        logger.info("─" * 50)
        logger.info("Classification Results")
        logger.info("  Precision : %.2f%%", precision * 100)
        logger.info("  Recall    : %.2f%%  (target ≥ %.0f%%)", recall * 100, self.target_recall * 100)
        logger.info("  F1        : %.2f%%", f1 * 100)
        logger.info("  Macro FPR : %.2f%%  (target ≤ %.0f%%)", macro_fpr * 100, self.target_fpr * 100)
        logger.info("  ✓ Recall target met : %s", meets_recall)
        logger.info("  ✓ FPR target met    : %s", meets_fpr)
        return result

    @staticmethod
    def _per_class_fpr(cm: np.ndarray) -> Dict[str, float]:
        fprs: Dict[str, float] = {}
        n = cm.shape[0]
        labels = ClassificationEvaluator.ISSUE_LABELS
        total  = cm.sum()
        for i in range(n):
            fp = cm[:, i].sum() - cm[i, i]
            tn = total - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
            fprs[labels[i]] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        return fprs


# ---------------------------------------------------------------------------
# Text Quality Evaluator (BLEU + ROUGE)
# ---------------------------------------------------------------------------

class TextQualityEvaluator:
    """
    Evaluates explanation & fix quality using BLEU and ROUGE-L.
    """

    def __init__(self) -> None:
        self.scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        self.smooth = SmoothingFunction().method1

    def evaluate(
        self,
        references: List[str],
        hypotheses: List[str],
    ) -> Dict[str, float]:
        bleu = self._bleu(references, hypotheses)
        rougeL = self._rouge_l(references, hypotheses)
        result = {
            "bleu":   round(bleu, 4),
            "rouge_l": round(rougeL, 4),
        }
        logger.info("Text Quality — BLEU: %.3f | ROUGE-L: %.3f", bleu, rougeL)
        return result

    def _bleu(self, refs: List[str], hyps: List[str]) -> float:
        ref_tokens  = [[r.split()] for r in refs]
        hyp_tokens  = [h.split() for h in hyps]
        return corpus_bleu(ref_tokens, hyp_tokens, smoothing_function=self.smooth)

    def _rouge_l(self, refs: List[str], hyps: List[str]) -> float:
        scores = [
            self.scorer.score(r, h)["rougeL"].fmeasure
            for r, h in zip(refs, hyps)
        ]
        return float(np.mean(scores)) if scores else 0.0


# ---------------------------------------------------------------------------
# Latency Evaluator
# ---------------------------------------------------------------------------

class LatencyEvaluator:
    """Tracks per-request latency and produces a summary."""

    def __init__(self, target_ms: float = 2000.0) -> None:
        self.target_ms = target_ms
        self.latencies: List[float] = []

    def record(self, latency_ms: float) -> None:
        self.latencies.append(latency_ms)

    def summary(self) -> Dict[str, Any]:
        if not self.latencies:
            return {}
        arr = np.array(self.latencies)
        result = {
            "mean_ms":   round(float(arr.mean()), 2),
            "p50_ms":    round(float(np.percentile(arr, 50)), 2),
            "p95_ms":    round(float(np.percentile(arr, 95)), 2),
            "p99_ms":    round(float(np.percentile(arr, 99)), 2),
            "max_ms":    round(float(arr.max()), 2),
            "meets_target": float(np.percentile(arr, 95)) <= self.target_ms,
        }
        logger.info(
            "Latency — P50: %.0fms | P95: %.0fms | P99: %.0fms | Target: %.0fms (%s)",
            result["p50_ms"], result["p95_ms"], result["p99_ms"],
            self.target_ms,
            "✓" if result["meets_target"] else "✗",
        )
        return result


# ---------------------------------------------------------------------------
# Linter Benchmark
# ---------------------------------------------------------------------------

class LinterBenchmark:
    """
    Compares LLM recall vs. rule-based linters on known bug samples.
    Simulates comparison since we don't run real ESLint/SonarQube here.
    """

    LINTER_BASELINES = {
        "eslint":    {"precision": 0.91, "recall": 0.55, "fpr": 0.04},
        "pylint":    {"precision": 0.88, "recall": 0.49, "fpr": 0.05},
        "sonarqube": {"precision": 0.85, "recall": 0.62, "fpr": 0.06},
        "bandit":    {"precision": 0.90, "recall": 0.58, "fpr": 0.03},  # security
    }

    def compare(self, model_metrics: Dict[str, float]) -> Dict[str, Any]:
        delta: Dict[str, Any] = {}
        for linter, baseline in self.LINTER_BASELINES.items():
            delta[linter] = {
                "recall_delta":    round(model_metrics.get("macro_recall", 0) - baseline["recall"], 4),
                "precision_delta": round(model_metrics.get("macro_precision", 0) - baseline["precision"], 4),
                "fpr_delta":       round(model_metrics.get("macro_fpr", 0) - baseline["fpr"], 4),
            }
        logger.info("LLM vs. Linter Benchmark:")
        for linter, d in delta.items():
            logger.info(
                "  %-12s  Recall Δ: %+.2f  Precision Δ: %+.2f  FPR Δ: %+.2f",
                linter, d["recall_delta"], d["precision_delta"], d["fpr_delta"],
            )
        return delta


# ---------------------------------------------------------------------------
# Full Evaluation Suite
# ---------------------------------------------------------------------------

class EvaluationSuite:
    """Orchestrates all evaluators and produces a full report."""

    def __init__(self) -> None:
        self.clf     = ClassificationEvaluator()
        self.text    = TextQualityEvaluator()
        self.latency = LatencyEvaluator()
        self.linter  = LinterBenchmark()

    def run(
        self,
        predictions: List[Dict[str, Any]],
        output_path: str = "./logs/evaluation_report.json",
    ) -> Dict[str, Any]:
        """
        Parameters
        ----------
        predictions : list of dicts with keys:
            - y_true, y_pred       (classification)
            - ref_explanation      (ground truth explanation text)
            - hyp_explanation      (model explanation text)
            - latency_ms           (inference time)
        """
        y_true = [p["y_true"]       for p in predictions]
        y_pred = [p["y_pred"]       for p in predictions]
        refs   = [p.get("ref_explanation", "") for p in predictions]
        hyps   = [p.get("hyp_explanation", "") for p in predictions]

        for p in predictions:
            if "latency_ms" in p:
                self.latency.record(p["latency_ms"])

        clf_result     = self.clf.evaluate(y_true, y_pred)
        text_result    = self.text.evaluate(refs, hyps)
        latency_result = self.latency.summary()
        linter_delta   = self.linter.compare(clf_result)

        report = {
            "classification": clf_result,
            "text_quality":   text_result,
            "latency":        latency_result,
            "vs_linters":     linter_delta,
        }

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)
        logger.info("Evaluation report saved → %s", output_path)

        return report
