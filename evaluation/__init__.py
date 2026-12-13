"""Evaluation module - Deterministic ground-truth dataset, RAGAS-inspired metrics, and benchmarking."""

from evaluation.dataset import generate_deterministic_ground_truth_dataset
from evaluation.metrics import EvaluationMetrics

__all__ = [
    "generate_deterministic_ground_truth_dataset",
    "EvaluationMetrics",
]
