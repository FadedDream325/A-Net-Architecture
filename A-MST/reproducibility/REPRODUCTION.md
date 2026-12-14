# Reproducing A-MST R1–R4

## Verify the published evidence without a GPU

From the `A-MST/` directory, run:

```sh
python -B -S reproducibility/verify_results.py
python -B run.py --verify
python -B round4/compare.py --verify --portable
python -B round4/effects.py --verify
python -B round4/usage_audit.py --verify
```

The first command uses only the standard library. It rebuilds R1 summary evidence from the compact historical rows, checks R2 and R3 per-seed pairs and their statistics against the original model JSON, and recomputes R4 architecture comparisons and held-out errors. It binds the pre-holdout forecast to the registered SHA-256 below, its source and design, the 105 fit records, the holdout records and the reported A/B errors. It checks the arithmetic of the published predictions without rerunning the nonlinear fit.

```text
6097909f8a11d359f91f9cf99977d1c779ac724791b49ac569bc958e0b78460a
```

The R1 entry point runs the standard-library accounting, dynamics, sharing, evidence and IMDT checks in a temporary directory and compares the resulting JSON. R4's dedicated comparison, effects and usage commands use published records. With the large checkpoints absent, usage verification reuses their published byte sizes and hashes from the formal index. These checks cover record integrity and statistical recomputation. Independent forward passes require the matching evaluation inputs and weights. [R1 workflow](../R1_README.md) · [R3 report](../round3/A-MST_R3_REPORT.md) · [R4 report](../round4/A-MST_R4_REPORT.md)

## Restore the exact model and corpus inputs

1. Obtain the upstream commit ZIP and place it at `.audit/source.zip` inside `A-MST/`. The commit archive download is a candidate for the recorded file. Its complete ZIP SHA-256 must be `4699cdb7a2ef2612df0284fd16222f583949f65e11bbc003a215c83f061e146b` and its ZIP comment must be `98433df7c86d8c70b2421fd9debefd87615ca590`. The member at `A-Net-Architecture-98433df7c86d8c70b2421fd9debefd87615ca590/experiments/anet_v2/lang50m/model.py` must hash to `196c9957a9347e6d2f53e2f5ee9a2e29e036b2f699bad96699cb80a06bab4007`. ZIP packaging can change independently of Git tree content. If the download has a different ZIP hash, recover the exact historical file from the original local R1 or R2 archive, where it is stored as `A-MST/.audit/source.zip`. If no exact copy is available, use the JSON-only verification above. [Pinned commit ZIP](https://codeload.github.com/FadedDream325/A-Net-Architecture/zip/98433df7c86d8c70b2421fd9debefd87615ca590) · [Historical dependency index](../round4/HISTORY_INDEX.md)
2. Supply `round2/sources/pg1519.txt` and `round2/sources/cpython312/{inspect,pathlib,statistics}.py`. Use the recorded Gutenberg ebook 1519 snapshot and Python 3.12.10 `Lib/` files from the tagged release or matching Windows installation. The original files had CRLF line endings. For CPython files from an LF checkout, test CRLF line endings against the recorded digests. The preparation script checks exact raw bytes before any normalization. If a public mirror serves a revised Gutenberg file that fails the digest, the exact historical snapshot is required. The [R2 manifest](../round2/data/manifest.json) records each raw input hash. [Project Gutenberg ebook 1519](https://www.gutenberg.org/cache/epub/1519/pg1519.txt) · [CPython v3.12.10](https://github.com/python/cpython/tree/v3.12.10/Lib)
3. Run the following commands to create the excluded `.bin` files. The preparation scripts check the tracked manifests and refuse to replace conflicting existing content. Use an interpreter with PyTorch for R3, which reconstructs historical CPU RNG window offsets. R4 derives its sizes from R2's frozen data and evaluation exclusion rules.

```sh
python -B round2/prepare_data.py
python -B round3/prepare_data.py
python -B round4/prepare_data.py
python -B round2/prepare_data.py --verify
python -B round3/prepare_data.py --verify
python -B round4/prepare_data.py --verify
```

To check the source ZIP before creating the data, run:

```sh
python -B -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('.audit/source.zip').read_bytes()).hexdigest())"
```

## Rerun the original CPU checks and numerical analyses

After restoring the inputs, use Python with PyTorch and NumPy for the first six commands below. R4 fit verification needs NumPy and SciPy. Use `--fit-python PATH` if those packages are installed in a different interpreter.

```sh
python -B run.py --archive --verify
python -B run.py --torch --verify
python -B round2/train_pair.py --cpu-test
python -B round2/analyze_lm.py --verify
python -B round3/analyze.py --verify --portable
python -B round4/run.py --stage verify --portable --fit-python PATH
```

The unified R3/R4 verifier requires the restored archive and the R2–R4 frozen data, even with `--portable`. With `--portable` it skips local checkpoint binary checks and keeps the record, data, forecast and statistical checks. The published fit verification compares exact serialized output. Numerical libraries and platform builds can affect that equality. A mismatch requires inspection against the published forecast rather than publication of a replacement under the original digest.

Run the tests with the relevant environment and the restored source ZIP. Discovery ensures that tests with same-round imports resolve correctly.

```sh
python -B -m unittest discover -s tests
python -B -m unittest discover -s round2
python -B -m unittest discover -s round3
python -B -m unittest discover -s round4
```

R2 additionally contains standalone AdamW and selection demonstrations in `round2/adam_order.py` and `round2/selection.py`. Their entry points can write result files, so run them in a disposable copy. Formal training entry points and their resource requirements are documented per round. A newly trained model is a new replication with its own records. [R2 trainer](../round2/TRAINER.md) · [R3 registration](../round3/REGISTRATION.md) · [R4 trainer](../round4/TRAINER.md)

## Verify weights or reproduce window-level forward passes

The public records contain per-window BPC for each model's evaluated pools, along with per-state fingerprints and hashes for selected serialized checkpoints. Where original checkpoint bytes are available, restore them to the exact relative paths recorded in the JSON and verify SHA-256 before loading. The 22 checkpoint entries cover two R3 end states and 20 selected R4 states. The repository contains references and an index for these files. If no original checkpoint is available, binary identity and independent forward replay remain unverified.

Run `python -B round3/analyze.py --verify` and the R4 unified verifier without `--portable` after obtaining the local checkpoints. R3 checks file digests and the loaded state fingerprint. R4's fit path checks the referenced binary digests. Neither analyzer reruns every model's forward pass. For selected saved states, a separate replay can instantiate the pinned model with the recorded configuration, load the matching `state_dict`, and use `round2/train_pair.py`'s `evaluate` function with the exact frozen pool files and original domain/window order. For R3 use the old and new pools separately, and for R4 use the R2 new pool. A CPU replay can differ numerically from the recorded CUDA/TF32 run. No original checkpoint is available from Git for the unsaved model states. [Artifact index](../ARTIFACT_INDEX.md)
