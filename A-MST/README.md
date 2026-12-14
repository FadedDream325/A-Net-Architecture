# A-MST · How much of a network should tasks share?

[Architecture](../experiments/anet_v2/ARCHITECTURE.md) · [Proof register](A-MST_PROOF_REGISTER.md) · [Experiment register](A-MST_EXPERIMENT_REGISTER.md) · [Reproduce the results](reproducibility/REPRODUCTION.md) · [Artifact index](ARTIFACT_INDEX.md)

**The best split changed with width and training progress.** With the largest R4 training subset and 900 updates, 8+4 had the lowest mean loss at width 512, while 10+2 led at 768. A fitted model predicted average loss at the unseen width within 0.0191 bits per byte across four configurations, yet picked the wrong winner.

中文导读　先读[总报告](A-MST_MASTER_REPORT.md)与[符号表](A-MST_NOTATION.md)，再看[第二轮否决结果](round2/A-MST_R2_REPORT.md)、[双池复验](round3/A-MST_R3_REPORT.md)和[跨尺度实验](round4/A-MST_R4_REPORT.md)。[V2.0 汇编](reports/A-MST_R1-R4_SUMMARY_V2.0.docx)供快速阅读，统计以原始记录和分轮报告为准。

## Research overview

A-Net organizes parameters into shared blocks and task workflows. A-MST studies how this arrangement changes capacity, statistical risk, training dynamics and the cost of one prediction. The language experiments use byte prediction on text, code and math. A lower domain-average bits-per-byte score (BPC) is better.

In **8+4**, all tasks traverse eight common blocks and four blocks from one of two tails. Text and math use the first tail, code uses the second. Each task has its own output head. **10+2** keeps the same twelve-block path but shares two more blocks. At width 512 both paths use 37,501,632 active parameters. The full models store 50,177,024 and 43,970,656 unique parameters respectively. [Accounting and assumptions](A-MST-01_FORMALIZATION.md)

IMDT contributes examples of feedback and switching systems. Their stability results motivate tests of task order and optimizer history. Applying those results to language training requires a separate correspondence between the systems. [IMDT audit](IMDT_AUDIT.md) · [Joint state and switching](round4/IMDT_INTERFACE.md)

## Research questions

- When does a task-specific parameter reduce estimation risk enough to offset fewer shared observations? What does parameter copying imply about expressive capacity?
- How do task order, optimizer moments and tensor-specific step counts change subsequent updates?
- How do width, unique data, consumed positions and training cost change the preferred split?
- Where does A-Net outperform an active-parameter-matched Transformer? Would the advantage persist after a change of routing or organization?

## Mathematical foundations

**A · Proven** denotes a derivation under stated assumptions. **B · Numerically verified** denotes a computational check. **C · Experimentally observed** covers training measurements. **D · Predictive hypothesis** covers fitted models with limited validation. **E · Open hypothesis** covers mechanisms still awaiting tests. The [register](A-MST_PROOF_REGISTER.md) records scope and outstanding proof obligations.

| Result | What follows and under which conditions | Evidence |
|---|---|---|
| [P1](A-MST-01_FORMALIZATION.md) | Fix object identity, routes, cache state and shapes. Count unique storage, active tensors, references and executed operations separately. | A · [B](results/) |
| [E1](A-MST-01_FORMALIZATION.md) | Finite differentiable probes with independent affine heads yield a rank bound. Copying gives inclusion under matching widths, routes and heads. Strict improvement in risk remains open. | A |
| [D0–D3](A-MST-02_DYNAMICS.md) | A common coordinate change constrains equivalence to feedback systems. Coverage gives contraction off the common kernel for step-bounded positive semidefinite quadratics with a shared fixed point. The two-step SGD expansion assumes local Hessian regularity. The projection example fixes the step and subspaces. | A · [B](results/dynamics.json) |
| [S1–S2](A-MST-03_SCALING.md) | Independent equal-variance two-task means give a specialization threshold under squared loss and a fixed split. At fixed active size the exponent can be unidentifiable. The proposed scaling equation is a hypothesis. | A for the threshold and obstruction · D for prediction |
| [A1–A2](round2/A-MST-05_ADAMW.md) | With fixed histories, active sets, locally Lipschitz effective gradients and positive epsilon, AdamW can have a first-order task-order difference even without curvature. | A · [B](round2/results/adam_order.json) |
| [S3–S4](round2/A-MST-06_SELECTION.md) and [S5](round4/IMDT_INTERFACE.md) | Independent Gaussian coordinates give selection risks with a quota. For fixed partial overlap the change scales with squared correlation and can change sign with heterogeneity. | A · [B](round4/results/interface_check.json) |
| [I1–I4](IMDT_AUDIT.md) | The independent three-vote model has a threshold at 1/3. A derivative test is local. The two shear constructions show how switching order can alter stability under specified corrections. [Exact certificate](A-MST_PROOF_REGISTER.md) | A within these examples · [B](results/imdt.json) |
| [J1–J3](round4/IMDT_INTERFACE.md) | Shared active tensors support the leading order effect. A single merged state can lose branch history. A switch-count bound requires uniformly accurate risk estimates, a positive acceptance margin and bounded drift. | A under those conditions · E for language-model stability |

## Experimental results · C

The comparison below uses the signed gap **BPC(8+4) − BPC(10+2)**. A positive value favors 10+2. The [historical source](https://github.com/FadedDream325/A-Net-Architecture/tree/98433df7c86d8c70b2421fd9debefd87615ca590) pins the architecture and study provenance.

| Round | Design and question | Observed result and next test |
|---|---|---|
| [R1](A-MST_MASTER_REPORT.md) | Reanalyze a three-seed, 900-step baseline. Does a larger private tail help? | 8+4 scored 2.419320 versus 2.435136 for 10+2. Its extra 6.21M stored parameters motivated a [registered prediction](A-MST-04_EXPERIMENT_PROTOCOL.md) of at least 0.010 BPC improvement on a new pool. |
| [R2](round2/A-MST_R2_REPORT.md) | [Ten new pairs](round2/LM_RESULTS.md), 20 models, fixed new evaluation windows. | **Prediction rejected.** 8+4 scored 2.969933 versus 2.950903. The gap was +0.01903045 and 10+2 won 8/10. Changing both seeds and evaluation pool left the cause unresolved. |
| [R3](round3/A-MST_R3_REPORT.md) | [Ten pairs](round3/DID_RESULTS.md), seeds 2071–2080. Evaluate each trained endpoint on both pools. | The gaps were +0.018551 and +0.027312. No pair changed winner. Difference in differences +0.008760, 95% interval [−0.008911, +0.026432], exact two-sided p = 0.29297. Pool interaction remains unresolved. R4 varies width and data explicitly. |
| [R4](round4/A-MST_R4_REPORT.md) | [123 trajectories](round4/design.json), seeds 2091–2093, four splits, four primary widths, Transformer controls and an auxiliary storage match. | Six of eight width/data combinations changed their leading split from step 225 to 900. No single split dominated. The next experiment must separate heads, conditioning and tails. |

R4 uses 132,096, 264,192 or 396,288 unique bytes per domain. The code source contained only 442,335 bytes before repetition. Counting repeated bytes as new data would have inflated the independent data axis. The middle level was studied at width 384. [Window construction](round4/DATA_PROTOCOL.md) differs from R2 and R3, so absolute scores across rounds do not estimate a scale effect.

## Scaling analysis · D

Fit widths 256, 384 and 512. Freeze predictions before training at 768. Let $N_A$ denote active parameters, $N_U$ unique parameters, $D$ available bytes per domain and $D_{\mathrm{seen}}$ consumed positions including warm-up. Define

$$
x=\ln(N_A/37501632),\quad z=\ln(D/264192),\quad q=\ln(D_{\mathrm{seen}}/925696),\quad u=(N_U-N_A)/N_A .
$$

The local response surfaces fitted separately to each seed and then averaged are

$$
\widehat L_A=3.414787-0.023151x-0.019904z-0.350073q-0.208241q^2
$$

$$
\widehat L_B=3.419671-0.023203x-0.019904z-0.350073q-0.208241q^2-0.080275u+0.157007u^2 .
$$

| Held-out MAE in BPC | A · scale and consumption | B · with organization |
|---|---:|---:|
| 225 steps | 0.081173 | 0.081191 |
| 450 steps | 0.060696 | 0.060715 |
| **900 steps, primary** | **0.023390** | **0.019070** |

Both passed the [registered](round4/REGISTRATION.md) 0.10 BPC cutoff. The primary error averages four absolute errors after averaging over seeds within each configuration. B reduced it by **18.47%**. B did slightly worse at the earlier checkpoints and predicted 8+4 at 768, where 10+2 actually led. Both organization coefficient intervals include zero. Only one unseen width was tested, with the same seed set, data protocol and evaluation pool. Global power exponents remain unidentified.

[Model specification](round4/SCALING_MODEL.md) · [Frozen predictions](round4/results/predictions.json) · [SHA-256](round4/results/predictions.sha256) · [Fit diagnostics and intervals](round4/SCALING_RESULTS.md)

## Architecture advantage · C

Here a **positive** difference means Transformer BPC minus A-Net BPC favors A-Net. At 3,072 windows per domain and 900 updates, all four splits met the registered criterion at both adjacent widths below.

| Width | Transformer | 12+0 | 10+2 | 8+4 | 6+6 |
|---:|---:|---:|---:|---:|---:|
| 512 | 3.07581 | 2.99541 | 2.98546 | **2.97452** | 3.01823 |
| 768 | 3.19137 | 3.07759 | **3.02290** | 3.04014 | 3.07900 |

Across [96 comparisons](round4/EFFECTS.md), **95** had lower mean BPC for A-Net. **34** had all three paired differences positive and a positive lower bound on the paired 95% t interval. **Nine** adjacent-width pairs met that criterion for the same split, data level and step. The control was reused, checkpoints share trajectories, and no multiple-comparison correction was applied. These are exploratory local results. [Per-cell throughput, memory and storage](round4/COMPARISONS.md) distinguish activity matching from the separate near-equal-storage comparison.

## Limitations and future work · E

The 12+0 result leaves independent heads and task vectors as alternative explanations. Task heterogeneity, optimizer history and routing were not independently manipulated. Independent seeds and corpora are needed to test whether the observed advantages persist. None of the experiments establishes an advantage across all task distributions. The [1B and 2B estimates](round4/RESOURCE_ESTIMATES.md) cover memory and compute scenarios only. Neither scale has been trained here.

The [roadmap](ROADMAP.md) proposes R5 component ablations, R6 joint dynamics, R7 independent scale prediction and theory freeze, followed by R8 at 1B and R9 at 2B. [Open problems](A-MST_OPEN_PROBLEMS.md) · [Research status](STATUS.md)

## Reproducibility

From the repository root, verify the published records with the Python standard library.

```sh
python -B -S A-MST/reproducibility/verify_results.py
```

This recalculates statistics from records. Re-evaluating weights and training fresh models require additional inputs. The [reproduction guide](reproducibility/REPRODUCTION.md) separates those paths. R1 retains the original directory layout here, with its entry point in [R1_README.md](R1_README.md). The later rounds retain their original paths for hash checks.

[Environment](reproducibility/ENVIRONMENT.md) · [Checksums](reproducibility/CHECKSUMS.sha256) · [Integration report](INTEGRATION_REPORT.md) · [Project history](A-MST_PROGRESS.md)
