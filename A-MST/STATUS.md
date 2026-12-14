# Research status · 14 December 2026

[Research guide](README.md) · [Evidence grades and assumptions](A-MST_PROOF_REGISTER.md) · [Next tests](ROADMAP.md)

| Question | Current answer | What remains uncertain |
|---|---|---|
| How much does 8+4 cost? | [R1 accounting](A-MST-01_FORMALIZATION.md) gives 6,206,368 more stored parameters than 10+2 at width 512 with equal active count. | Hardware efficiency depends on the executed workload. |
| Does it win consistently? | [R2](round2/LM_RESULTS.md) rejected the original prediction. [R3](round3/DID_RESULTS.md) found no winner change in ten pairs when switching pools. | The source of the historical ranking reversal is unresolved. |
| Can loss be predicted at a new width? | [R4](round4/SCALING_RESULTS.md) passed the primary error target for both fitted surfaces. | Best split, new corpora, independent seeds and global exponents remain uncertain. |
| Can we infer a stable adaptive routing policy? | [Joint theory](round4/IMDT_INTERFACE.md) gives a merge counterexample and a conditional bound on switching. | The required estimation and drift bounds have not been established in language training. |

The [usage audit](round4/USAGE.md) counts 143 formal runs in R3 and R4 combined. R2 independently contributed 20 formal runs. R1 reanalyzed historical runs. No models were retrained for repository integration.
