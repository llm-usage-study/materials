"""Adapted distributional estimator for estimating LLM-modified text across multiple journals and sections.

Public API:
  AdaptedEstimator   Fit and score corpora with steps A, B, C, D and E (each switchable; all five on by default).
  estimate_share     Maximum-likelihood share alpha in [0, 1] from sentence log probabilities.
  mean_lr_minus_1    Unconstrained mean likelihood ratio minus 1 (diagnostic beside alpha).
  article_bootstrap  Article-cluster bootstrap 95 percent intervals for alpha and R - 1.
  prepare_corpus     Build the internal sentence table and sparse word matrices from DataFrames.
  tokenize_sentence  Lowercase word tokenizer matching Liang et al. (2025).
"""
from .estimator import (
    APPARATUS,
    CITATION,
    KAPPA_D,
    KAPPA_E,
    KAPPA_P,
    SHRINK_A,
    WINSOR_PCT,
    WORD,
    AdaptedEstimator,
    article_bootstrap,
    citation_by_sentence,
    citation_only,
    estimate_share,
    half_of,
    mean_lr_minus_1,
    prepare_corpus,
    tokenize_sentence,
)

__all__ = [
    "APPARATUS",
    "CITATION",
    "KAPPA_D",
    "KAPPA_E",
    "KAPPA_P",
    "SHRINK_A",
    "WINSOR_PCT",
    "WORD",
    "AdaptedEstimator",
    "article_bootstrap",
    "citation_by_sentence",
    "citation_only",
    "estimate_share",
    "half_of",
    "mean_lr_minus_1",
    "prepare_corpus",
    "tokenize_sentence",
]
