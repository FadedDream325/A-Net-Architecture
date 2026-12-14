# A-MST R1–R4 integration record

14 December 2026 · [Research guide](README.md) · [Per-file inventory](ARTIFACT_INDEX.md) · [Distribution hashes](reproducibility/CHECKSUMS.sha256)

## Repository and scope

The research workspace contained archives and an extracted evidence tree, with no Git checkout. A fresh clone of [FadedDream325/A-Net-Architecture](https://github.com/FadedDream325/A-Net-Architecture) had a clean default branch, `main`, at `98433df7c86d8c70b2421fd9debefd87615ca590`. The live branch happened to match the pinned research revision on inspection. Future repository revisions need not match. The initial Git pack was 64.45 MiB with 410 tracked files, no A-MST subtree and no LFS tracking rules. Existing attributes govern historical corpus and result line endings.

The integration branch is `research/amst-r1-r4-integration`. Only the two repository entry points and the new A-MST tree are in scope. The MIT license, architecture implementation, dependencies, historical results and original tests remain untouched. No training jobs ran during integration.

## Source chain

| Input | SHA-256 | Treatment |
|---|---|---|
| A-MST_R1_20261214.zip | `064aa5fefcf83e7cdd026da97c901106be9d13546d7d09151804f4b45c3cf003` | R1 theory, audit, numerical experiments, tests and original evidence paths |
| A-MST_R2_20261214.zip | `f6acd1b395e0b021b563c7e810398f3a73b429d5c38a1cce3e7687abddfa0133` | R2 proofs, protocols, training and analysis records |
| A-MST_R3-R4_COMPLETE.zip | `465bcc43a7832203843228efe272581d8824f4bbdb48f798dae23a33c54685b4` | R3 and R4 plus final revisions of the shared registers |
| Historical A-Net source ZIP | `4699cdb7a2ef2612df0284fd16222f583949f65e11bbc003a215c83f061e146b` | External byte-exact input |
| V2.0 [companion DOCX](reports/A-MST_R1-R4_SUMMARY_V2.0.docx) | `5c3ca8e3632e003e9f6f608f9ed0c386045c4da18af3e8b3b41be50c6d2cf91c` | Original bytes from the author's file library. Summary precision was checked against R2, R3 and R4 records. Use those records for full precision. |

The archive inventory used the latest archived revision at each overlapping path. R1 lives directly in this directory so its tests and imports retain their relative paths. Its original entry is [R1_README.md](R1_README.md). The shared registers retain their original filenames. Joint work lives in [round4](round4/), alongside the experiments it interprets. This avoids duplicate copies. Historical package checksums apply to the original archives. Use the [distribution manifest](reproducibility/CHECKSUMS.sha256) for this checkout, from the A-MST directory.

Machine-local paths were removed from public notes and logs. The source audit and R2 reading guide point to recoverable or indexed dependencies. Original hashes and distributed hashes are distinguished in the inventory. Failure records remain, including the missing NumPy and test-import issues. No registered file was rewritten. The local attributes file suppresses Git line-ending conversion for this subtree, including original CRLF evidence and license text.

## Publication boundaries

The companion summary is secondary to registered protocols, per-seed JSON, proofs and final reports. The R2 negative result and unresolved R3 attribution remain explicit. R4 tests conditional prediction at one width. Neither organizational causation nor global exponents follow from that experiment.

The [inventory](ARTIFACT_INDEX.md) lists 22 checkpoint files totaling 5,111,010,662 bytes. Two belong to R3 and twenty to R4. All were hashed and excluded. Other exclusions include 18 binary data files, third-party corpus snapshots, duplicate ZIPs, temporary environments and caches. The CPython license is retained. No LFS objects or additional storage service were introduced. Availability of archival inputs and private IMDT source material is separate from public access to the derived evidence.

## Verification performed

- Reconciled all three archive checksums, member contents and the internal R3–R4 checksum table. Checked 24 distinct in-tree protocol targets and the external historical ZIP. Confirmed the frozen R4 prediction SHA-256 `6097909f8a11d359f91f9cf99977d1c779ac724791b49ac569bc958e0b78460a`.
- Parsed 191 JSON files. The [standard-library verifier](reproducibility/verify_results.py) reproduced the R1 means, R2 gap +0.01903045, R3 DID +0.00876035, R4 counts 95/96, 34 and 9, and held-out MAEs 0.023390 and 0.019070. The R1 no-torch check reproduced six JSON outputs, skipping one optional check in that environment.
- Ran 98 existing A-Net tests. The upstream verifier reported 97 runs, 46 Stage 4 rows and 86 evidence checksums. In an isolated research copy with restored dependencies, the 25 R1, 25 R2, 13 R3 and 12 R4 tests passed.
- Reconstructed R2, R3 and R4 data in a temporary copy from archived inputs. An initial cross-interpreter verification inherited a Python 3.12 NumPy path in Python 3.14 and failed. Clearing that temporary search path allowed the full portable verification to pass, including forecast refitting. No model weights were used to recompute forward passes in this integration.
- Checked Markdown links, local image targets, UTF-8 decoding, math delimiters and code fences. These are static checks. Individual GitHub equation layouts have not all been visually inspected. Preserved upstream whitespace in license and evidence files.

For commands, environment boundaries and unavailable inputs, see the [reproduction guide](reproducibility/REPRODUCTION.md).
