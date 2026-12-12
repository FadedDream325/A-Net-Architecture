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


def test_get_batch_can_pair_samples_without_consuming_global_rng():
    tokens = torch.arange(256, dtype=torch.uint8)
    global_rng = torch.random.get_rng_state()
    x, y = run.get_batch(tokens, 8, 12, "cpu", generator=torch.Generator().manual_seed(2026))
    paired_x, paired_y = run.get_batch(
        tokens, 8, 12, "cpu", generator=torch.Generator().manual_seed(2026),
    )

    assert torch.equal(x, paired_x)
    assert torch.equal(y, paired_y)
    assert torch.equal(torch.random.get_rng_state(), global_rng)


def test_code_file_split_keeps_validation_files_out_of_training(monkeypatch, tmp_path):
    (tmp_path / "a.py").write_bytes(b"A" * 12)
    (tmp_path / "b.py").write_bytes(b"B" * 15)
    (tmp_path / "c.py").write_bytes(b"C" * 12)
    (tmp_path / "shakespeare.txt").write_bytes(b"abcd")
    (tmp_path / "math.txt").write_bytes(b"1234")
    monkeypatch.setattr(run, "DATA", tmp_path)

    train, val = run.make_tasks(200, code_file_split=True)["code"]

    assert set(train.tolist()) == set(b"AB\n")
    assert val.tolist() == list(b"C" * 20)


def test_named_holdout_keeps_multiple_full_files_out_of_training(monkeypatch, tmp_path):
    for name, token in (("a.py", b"A"), ("b.py", b"B"), ("c.py", b"C"), ("d.py", b"D")):
        (tmp_path / name).write_bytes(token * 12)
    (tmp_path / "shakespeare.txt").write_bytes(b"abcd")
    (tmp_path / "math.txt").write_bytes(b"1234")
    monkeypatch.setattr(run, "DATA", tmp_path)

    train_raw, files = run.load_code_holdout(["d.py", "b.py"])
    train, val = run.make_tasks(200, code_holdout=(train_raw, b"\n".join(files.values())))["code"]

    assert list(files) == ["b.py", "d.py"]
    assert set(train.tolist()) == set(b"AC\n")
    assert set(val.tolist()) == set(b"BD\n")
    with pytest.raises(ValueError, match="distinct corpus files"):
        run.load_code_holdout(["missing.py"])
