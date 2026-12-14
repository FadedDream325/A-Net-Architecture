# A-Net v2

[简体中文](README.md) · [Architecture](experiments/anet_v2/ARCHITECTURE.md) · [Research report](experiments/anet_v2/FINAL_RESEARCH_REPORT.md) · [Reproduction guide](experiments/anet_v2/REPRODUCIBILITY.md)

A-Net v2 is a research prototype for organizing multitask model parameters into task workflows. It investigates how parameter ownership, cross-workflow calls, gradient isolation, and result reuse affect accuracy, parameter storage, and actual execution cost.

## Mathematical Foundations & Research

[A-MST research guide](A-MST/README.md) connects the A-Net architecture to parameter sharing, optimizer history and cross-scale prediction. Four rounds document both local gains and failed predictions. At 900 updates on the largest R4 subset, different splits led at widths 512 and 768, with three paired seeds per cell.

[Mathematical foundations](A-MST/A-MST_PROOF_REGISTER.md) · [Experimental validation](A-MST/A-MST_EXPERIMENT_REGISTER.md) · [Scaling analysis](A-MST/round4/SCALING_RESULTS.md) · [Reproducibility](A-MST/reproducibility/REPRODUCTION.md)

## Core mechanisms

![A-Net v2 architecture](experiments/anet_v2/figures/workflow-architecture.svg)

- **Explicit routing and ownership.** PreL1 and the static task map select active workflows. Each parameter block has a registered owner, and the call graph governs which other workflows can use it. TerminalL1 combines workflow outputs for the task.
- **Gradient isolation.** The four policies independently control gradients through auxiliary workflow outputs and cross-block outputs. Cached and uncached paths use the same primary-workflow index.
- **Result reuse.** Optional caching keys results by block, version, input, and execution configuration. Parameter updates invalidate stale results. Unique storage, active parameters, and executed operations are tracked separately.
- **Shared-Depth language variant.** A byte embedding feeds a shared causal trunk and one static, task-selected private tail. Each task has its own output head. An optional learned task vector conditions the input. The 8+4 and 10+2 variants both execute 12 blocks per request. [Structure comparison](experiments/anet_v2/figures/shared-depth-comparison.svg)

## Evidence

| Experiment | Finding |
| --- | --- |
| Synthetic Stage 1 | Full stored 0.651× the unique parameters of Independent, with mean classification accuracy 0.216 percentage points lower. It had higher batch-1 latency and lower large-batch throughput. |
| Synthetic cache tests | At width 2048, batch 256 and 75% repeated inputs, Reuse and Full took 0.68× and 0.67× their cache-off P50 latency. The batch-1 cases were slower with caching. |
| Workflow-count follow-up | At nearly equal unique storage, three-workflow Share with auxiliary gradients detached improved classification by 0.98 percentage points over two-workflow Basic. Regression MSE rose from 0.02990 to 0.04050. |
| Earlier isolated language runs | With depth and active FLOPs matched, estimates were too uncertain to establish equivalence. Code Pass@1 measured syntax parsing. |

[Stage 1](experiments/anet_v2/STAGE1_REPORT.md) · [Cache tests](experiments/anet_v2/STAGE3_REPORT.md) · [Workflow count](experiments/anet_v2/STAGE4_REPORT.md) · [Isolated evaluation](experiments/anet_v2/lang50m/PHASE1_ISOLATED_REPORT.md)

The final byte-level comparison used 900 steps and three paired seeds (2031–2033), with three complete CPython files held out from training. Lower BPC is better.

| Model | Domain mean BPC | Held-out file mean BPC | Unique / active parameters | Training peak allocated |
| --- | ---: | ---: | ---: | ---: |
| Transformer-12L | 2.5245 | 2.5998 | 37.503M / 37.503M | 1.319 GiB |
| Shared-Depth 8+4 | 2.4193 | 2.4894 | 50.177M / 37.502M | 1.465 GiB |
| Shared-Depth 10+2 | 2.4351 | 2.5191 | 43.971M / 37.502M | 1.396 GiB |

The 8+4 configuration had the lowest BPC in this comparison. The 10+2 variant used 12.4% fewer unique parameters than 8+4 and had higher warmed text latency at batch 1. Both Shared-Depth variants retained more unique parameters and used more training memory than the Transformer. The task-embedding screen yielded mixed results. Early byte-level results affected by corpus overlap are catalogued as historical evidence. [Final data and configurations](experiments/anet_v2/results/final_research/summary.json)

## Scope and reproduction

This study covers synthetic multitask experiments and short-context byte modeling on a single RTX 5060 Laptop GPU. File holdout tests are within the CPython corpus. BPC measures predictive loss and does not establish functional code correctness or broad language ability. Large-scale training and external-corpus generalization remain open.

Run the lightweight CPU checks from the repository root after installing the dependencies:

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests
python experiments/anet_v2/results/final_research/verify_evidence.py
python scripts/check_doc_links.py
```

[CUDA reproduction and commands](experiments/anet_v2/REPRODUCIBILITY.md) · [Test scopes](experiments/anet_v2/TEST_SCOPE.md) · [Contribution evidence](experiments/anet_v2/RESEARCH_CONTRIBUTIONS.md) · [Historical PDFs and DOCX](archive/README.md) · [Citation](CITATION.cff) · [License](LICENSE)
