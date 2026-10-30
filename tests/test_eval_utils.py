"""Tests for the scoring helpers in src/eval_utils.py (CPU). Run: pytest tests"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from eval_utils import _bbox_iou, corpus_bleu4, mean_iou, parse_prediction  # noqa: E402


def test_parse_binary():
    assert parse_prediction("binary", "Yes.") == "yes"
    assert parse_prediction("binary", "no, there is none") == "no"
    assert parse_prediction("binary", "yesterday cannot") is None


def test_parse_mcq():
    assert parse_prediction("mcq", "d") == "d"
    assert parse_prediction("mcq", "c, c, c, c") == "c"
    assert parse_prediction("mcq", "The answer is c)") == "c"  # leading 't' is not a-e
    assert parse_prediction("mcq", "xyz") is None


def test_bleu4():
    ref = "this image shows coniferous forest and water bodies in finland"
    assert corpus_bleu4([(ref, ref)]) == 1.0
    assert corpus_bleu4([("completely unrelated words here", ref)]) == 0.0
    assert corpus_bleu4([]) is None


def test_iou():
    assert _bbox_iou("[0 0, 10 10]", "[0 0, 10 10]") == 1.0
    assert abs(_bbox_iou("[0 0, 10 10]", "[5 0, 15 10]") - 50 / 150) < 1e-9
    assert _bbox_iou("no box", "[0 0, 10 10]") == 0.0
    assert mean_iou([("[0 0, 10 10]", "[0 0, 10 10]"), ("none", "[0 0, 1 1]")]) == 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: PASSED")
