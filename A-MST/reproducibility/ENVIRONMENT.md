# Environment

Run commands from the `A-MST/` directory inside the repository. R1 uses this directory as its original project root. R2, R3 and R4 live in `round2/`, `round3/` and `round4/`.

| Task | Dependencies |
|---|---|
| Verify published results using Git files | CPython 3.11 or later, standard library only. Python 3.12 is a suitable baseline. |
| R1 source audit and tiny SGD, R2 CPU smoke test, R3 historical window reconstruction | Python with PyTorch and NumPy. R1 CPU experiments used PyTorch 2.9.1 and NumPy 2.2.6. R3 historical CPU RNG replay was checked with PyTorch 2.14.1+cpu and the formal 2.9.1+cu130 build. Source and corpus requirements are listed in the reproduction guide. |
| R4 numerical refit | Published environment used Python 3.14.6, NumPy 2.4.6 and SciPy 1.18.0. This environment can be separate from the PyTorch interpreter used to reconstruct data or run R3 checks. |
| Formal R2–R4 GPU training | Published environment used Windows 11, Python 3.12.10, PyTorch 2.9.1+cu130, NumPy 2.2.6, CUDA 13.0 and cuDNN 9.12.0 on an NVIDIA GeForce RTX 5060 Laptop GPU (compute capability 12.0, 8,518,369,280 visible bytes). R3–R4 ran single-device FP32 with TF32 enabled and AMP disabled. |

Each formal model JSON records its own environment. Driver, measured resource use and extrapolation assumptions are recorded in the R4 resource report. Replaying on different library builds, hardware or BLAS backends can change training trajectories, timings or final digits of fitted coefficients. The JSON-only verifier checks stored floating-point results and the exact bytes of the original frozen forecast, so it avoids rerunning GPU kernels and nonlinear fitting. [R4 resource estimates](../round4/RESOURCE_ESTIMATES.md)

The registered source model comes from upstream commit `98433df7c86d8c70b2421fd9debefd87615ca590`. The integration branch itself can point to a later commit. Exact fingerprint checks use the bytes stored in Git and the referenced historical archive. Preserve line endings when checking out evidence and scripts. On Windows, avoid a checkout configured to rewrite LF to CRLF for files with recorded hashes.
