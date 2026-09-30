"""Tests for the multi-seed-per-iteration path: experiment field, seed list,
median, and the pure per-question consensus logic."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from benchmark.core.experiment import parse_experiment_text
from benchmark.tools.session import _finetune_seed_list, _median


def _load_consensus_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "eval" / "consensus_predictions.py"
    spec = importlib.util.spec_from_file_location("consensus_predictions", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- experiment field ------------------------------------------------------

def test_finetune_seeds_defaults_to_one():
    exp = parse_experiment_text("profile: p\ntasks: [t]\n")
    assert exp.finetune_seeds == 1


def test_finetune_seeds_parsed():
    exp = parse_experiment_text("profile: p\ntasks: [t]\nfinetune_seeds: 3\n")
    assert exp.finetune_seeds == 3


@pytest.mark.parametrize("bad", ["0", "-1", "true", "1.5", "'3'"])
def test_finetune_seeds_invalid_rejected(bad):
    with pytest.raises(ValueError):
        parse_experiment_text(f"profile: p\ntasks: [t]\nfinetune_seeds: {bad}\n")


# --- seed list / median ----------------------------------------------------

def test_seed_list_single_is_none():
    assert _finetune_seed_list(1) == [None]
    assert _finetune_seed_list(0) == [None]


def test_seed_list_multi_is_deterministic():
    assert _finetune_seed_list(3) == [42, 123, 7]
    # first seed is the HF default so 1-seed and N-seed share that draw
    assert _finetune_seed_list(2)[0] == 42


def test_seed_list_caps():
    with pytest.raises(ValueError):
        _finetune_seed_list(999)


def test_median():
    assert _median([0.30, 0.35, 0.30]) == 0.30
    assert _median([]) == 0.0
    assert abs(_median([0.2, 0.4]) - 0.3) < 1e-9


# --- pure consensus logic --------------------------------------------------

def test_compute_consensus_majority():
    mod = _load_consensus_module()
    # 3 seeds, 4 questions: q1 all-right, q2 2/3, q3 1/3, q4 0/3.
    per_seed = {
        "42":  {1: True,  2: True,  3: True,  4: False},
        "123": {1: True,  2: True,  3: False, 4: False},
        "7":   {1: True,  2: False, 3: False, 4: False},
    }
    block = mod.compute_consensus(per_seed, answers={1: "A", 2: "B", 3: "C", 4: "D"})
    # consensus correct only for q1 (3/3) and q2 (2/3) -> 2/4
    assert block["consensus_accuracy"] == 0.5
    assert block["n_questions"] == 4
    # unanimous: q1 (all right) and q4 (all wrong)
    assert block["n_unanimous"] == 2
    assert block["per_seed_accuracy"] == {"42": 0.75, "123": 0.5, "7": 0.25}
    by_idx = {q["index"]: q for q in block["per_question"]}
    assert by_idx[1]["consensus_correct"] and by_idx[1]["unanimous"]
    assert by_idx[2]["consensus_correct"] and not by_idx[2]["unanimous"]
    assert not by_idx[3]["consensus_correct"]
    assert not by_idx[4]["consensus_correct"] and by_idx[4]["unanimous"]
    assert by_idx[2]["answer"] == "B"
