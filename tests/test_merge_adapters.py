"""Tests for src/merge_adapters.py (NumPy only, CPU). Run: pytest tests"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from merge_adapters import merge_states  # noqa: E402

ALPHA = 32
KEY_A = "base_model.model.layers.0.q_proj.lora_A.weight"
KEY_B = "base_model.model.layers.0.q_proj.lora_B.weight"
KEY_P = "base_model.model.s1_projection.modules_to_save.default.weight"


def _random_states(n: int, rank: int = 8, d_out: int = 24, d_in: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    return [{
        KEY_A: rng.standard_normal((rank, d_in)).astype(np.float32),
        KEY_B: rng.standard_normal((d_out, rank)).astype(np.float32),
        KEY_P: rng.standard_normal((d_out, d_in)).astype(np.float32),
    } for _ in range(n)]


def _delta(state, rank):
    return (ALPHA / rank) * state[KEY_B].astype(np.float64) @ state[KEY_A].astype(np.float64)


def test_svd_full_rank_reproduces_average_update():
    states = _random_states(4)
    w = np.full(4, 0.25)
    merged = merge_states(states, [f"s{i}" for i in range(4)], "svd", w, scale=1.0, r_out=32, log=lambda *_: None)
    expected = sum(wk * _delta(st, 8) for wk, st in zip(w, states))
    assert np.allclose(_delta(merged, 32), expected, atol=1e-4)


def test_svd_scale_sums_updates():
    states = _random_states(2, seed=1)
    w = np.full(2, 0.5)
    merged = merge_states(states, ["a", "b"], "svd", w, scale=2.0, r_out=16, log=lambda *_: None)
    expected = _delta(states[0], 8) + _delta(states[1], 8)
    assert np.allclose(_delta(merged, 16), expected, atol=1e-4)


def test_avg_averages_factors_and_projections():
    states = _random_states(3, seed=2)
    w = np.array([0.5, 0.25, 0.25])
    merged = merge_states(states, ["a", "b", "c"], "avg", w, log=lambda *_: None)
    for key in (KEY_A, KEY_B, KEY_P):
        assert np.allclose(merged[key], sum(wk * st[key] for wk, st in zip(w, states)), atol=1e-6)


def test_projection_copy_by_index():
    states = _random_states(2, seed=3)
    merged = merge_states(states, ["a", "b"], "svd", np.full(2, 0.5), r_out=16, projections="1", log=lambda *_: None)
    assert np.array_equal(merged[KEY_P], states[1][KEY_P])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: PASSED")
