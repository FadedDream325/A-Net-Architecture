# Research roadmap · proposed R5–R9

These stages are proposals. [Open problems](A-MST_OPEN_PROBLEMS.md) and [R4 limitations](round4/A-MST_R4_REPORT.md) motivate the sequence. No large-scale training results are claimed here.

| Stage | Research question | Proposed test |
|---|---|---|
| R5 · Architecture | Which component explains the local advantage? | Register the change in the 8+4 minus 10+2 gap from width 512 to 768 on fresh seeds and independent corpora. Cross task-head sharing with task embeddings. Vary routing separately and compare fixed positions with matched compute. |
| R6 · Dynamics | Does optimizer history mediate specialization? | Manipulate task similarity and momentum history separately. Measure order sensitivity, finite-horizon perturbation growth and validation loss under a fixed schedule. |
| R7 · Prediction | Does a frozen model predict another width and data level? | Expand independent training and data ranges, test identifiability, then freeze equations, intervals and ranking criteria before opening new holdouts. |
| R8 · 1B | Can predictions survive a large increase in capacity? | Separate one billion stored parameters from one billion active parameters. Record precision, optimizer, memory and offload costs before formal testing. |
| R9 · 2B | Does the advantage persist under a larger budget? | Reassess the 1B results, publish fresh predictions and compare at matched activation and storage budgets separately. |

[Memory scenarios](round4/RESOURCE_ESTIMATES.md) explain why R8 and R9 require new resource planning.
