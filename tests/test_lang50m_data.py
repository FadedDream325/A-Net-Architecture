"""Train and validation bytes must come from separate raw corpus slices."""

import pytest
import torch

from experiments.anet_v2.lang50m import run


@pytest.mark.parametrize("budget", [13, 100], ids=["truncate", "repeat"])
def test_make_tasks_splits_raw_corpus_before_resizing(monkeypatch, budget):
    corpus = bytes(range(1, 21))
    monkeypatch.setattr(run, "load_bytes", lambda: {"text": corpus})

    train, val = run.make_tasks(budget)["text"]

    train_size = int(budget * 0.9)
    assert train.dtype == val.dtype == torch.uint8
    assert bytes(train.tolist()) == (corpus[:18] * budget)[:train_size]
    assert bytes(val.tolist()) == (corpus[18:] * budget)[:budget - train_size]
