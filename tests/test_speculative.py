"""Tests for the speculative decoding study's maths. No models needed."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import speculative as sp  # noqa: E402


def test_processed_matches_generation_rules():
    z = np.linspace(-5, 5, 100)
    seen = np.zeros(100, bool)
    p = sp.processed(z, seen, temperature=1.0, top_k=3)
    assert p.sum() == pytest.approx(1)
    assert np.count_nonzero(p) == 3
    assert np.argmax(p) == 99
    seen[99] = True  # the repetition penalty divides a positive logit by 1.2
    assert sp.processed(z, seen, 1.0, top_k=3)[99] < p[99]


def test_acceptance_bounds():
    p = np.array([0.5, 0.5, 0.0])
    assert sp.acceptance(p, p) == pytest.approx(1)
    assert sp.acceptance(p, np.array([0.0, 0.0, 1.0])) == 0
    assert sp.acceptance(p, np.array([1.0, 0.0, 0.0])) == pytest.approx(0.5)


def test_ngram_guess():
    assert sp.ngram_guess([1, 2, 3, 9, 1, 2]) == 3
    assert sp.ngram_guess([1, 2, 3]) is None
    assert sp.ngram_guess([5, 6]) is None


def test_expected_speedup():
    # A perfect free draft with free verification gives k + 1 tokens per step.
    assert sp.expected_speedup(1.0, 4, 0.0, 1.0) == 5
    # A useless draft only adds cost.
    assert sp.expected_speedup(0.0, 3, 0.1, 1.5) == pytest.approx(1 / 1.8)
    # Standard formula: (1 - a^(k+1)) / (1 - a) tokens per iteration.
    assert sp.expected_speedup(0.5, 2, 0.0, 1.0) == pytest.approx(1.75)
