"""在已验证的固定源码上复核记账。需要 Python 与 PyTorch。"""

import hashlib
import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from accounting import build_report, workflow


COMMIT = "98433df7c86d8c70b2421fd9debefd87615ca590"
ARCHIVE_SHA256 = "4699cdb7a2ef2612df0284fd16222f583949f65e11bbc003a215c83f061e146b"
FILES = (
    "core/accounting.py", "core/models.py", "core/parameter_block.py", "core/result_cache.py",
    "core/workflow.py", "lang50m/model.py",
)


def install_snapshot(archive, temp_root):
    with archive.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError(f"固定提交归档的 SHA-256 不符，得到 {digest}")
    package = temp_root / "amst_upstream"
    hashes = {}
    with ZipFile(archive) as source:
        for path in FILES:
            member = f"A-Net-Architecture-{COMMIT}/experiments/anet_v2/{path}"
            data = source.read(member)
            target = package / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            hashes[f"experiments/anet_v2/{path}"] = hashlib.sha256(data).hexdigest()
    return hashes


def check_workflow(models):
    config = {
        "num_tasks": 3, "in_dim": 6, "hidden_dim": 16, "workflow_out_dim": 8,
        "out_dims": [2, 1, 5], "share_mode": "block", "active_mode": "pair",
        "cache_enabled": True,
    }
    torch.manual_seed(2026)
    x = torch.randn(7, 6)
    task = 0
    model = models.ANetModel(**config).eval()
    model.set_inference_cache(True)
    execution_checks = {}
    for use_cache in (False, True):
        with torch.no_grad():
            output = model(x, task, use_cache=use_cache)
        summary = model.cost_summary()
        raw = model.last_accounting
        counts = summary["accounting"]
        calls = model.accounting.calls
        head = model.terminal.heads[task]
        head_flops = 2 * head.in_features * head.out_features
        from_calls = sum(call.flops for call in calls) + head_flops
        from_executions = sum(call.flops for call in calls if call.executed) + head_flops
        expected = workflow(6, 16, 8, [2, 1, 5], 3, task, [0, 1], "block",
                            cold_shared_hit=use_cache)
        assert summary["unique_params"] == expected["unique"]
        assert from_calls == 2 * expected["theoretical_dense_linear_macs"]
        assert from_executions == 2 * expected["executed_dense_linear_macs_model"]
        assert raw["theoretical_flops_per_sample"] == from_calls
        assert raw["actual_flops_per_sample"] == from_executions
        assert counts["theoretical_flops_per_sample"] - from_calls == head_flops
        assert counts["actual_flops_per_sample"] - from_executions == head_flops
        assert counts["active_params_per_sample"] == expected["upstream_cost_summary_active"]
        assert counts["reference_params"] == expected["upstream_cost_summary_references"]
        execution_checks["cold_cache" if use_cache else "cache_off"] = {
            "output_shape": list(output.shape), "calls": [vars(call) for call in calls],
            "unique": summary["unique_params"], "active_from_selected_elements": expected["active"],
            "active_cost_summary": counts["active_params_per_sample"],
            "theoretical_flops_one_head": from_calls,
            "theoretical_flops_cost_summary": counts["theoretical_flops_per_sample"],
            "executed_flops_one_head": from_executions,
            "executed_flops_cost_summary": counts["actual_flops_per_sample"],
            "extra_head_flops": head_flops,
        }

    def has_gradient(module):
        return any(parameter.grad is not None for parameter in module.parameters())

    gradient_checks = {}
    control = model(x, task, use_cache=False).detach()
    for isolation in ("none", "detach_aux", "detach_shared", "detach_both"):
        candidate = models.ANetModel(**config, gradient_isolation=isolation)
        candidate.load_state_dict(model.state_dict())
        output = candidate(x, task, use_cache=False)
        output.square().mean().backward()
        assert torch.equal(control, output.detach())
        gradients = {
            "prel1": has_gradient(candidate._prel1_block),
            "primary_own": has_gradient(candidate._own_blocks[0]),
            "auxiliary_own": has_gradient(candidate._own_blocks[1]),
            "unselected_own": has_gradient(candidate._own_blocks[2]),
            "shared_cross": has_gradient(candidate._cross_blocks[0]),
            "gates": candidate.terminal.gates.grad is not None,
        }
        assert gradients == {
            "prel1": True, "primary_own": True, "unselected_own": False, "gates": True,
            "auxiliary_own": isolation not in {"detach_aux", "detach_both"},
            "shared_cross": isolation not in {"detach_shared", "detach_both"},
        }
        gradient_checks[isolation] = gradients

    model.zero_grad(set_to_none=True)
    model(x, task, active_ids=[0], use_cache=False).square().mean().backward()
    assert model.terminal.gates.grad is None
    return {
        "config": config, "seed": 2026, "task": task, "input_shape": list(x.shape),
        "execution_checks": execution_checks, "gradient_presence_by_isolation": gradient_checks,
        "single_active_workflow_gate_gradient_present": model.terminal.gates.grad is not None,
    }


def check_language(models):
    expected = build_report()["language_seq128"]
    with torch.device("meta"):
        control = {
            "shared_depth_8_4": models.SharedDepthANetLM(),
            "shared_depth_10_2": models.SharedDepthANetLM(shared_blocks=10, own_blocks=2),
            "shared_depth_10_2_task_embedding": models.SharedDepthANetLM(
                shared_blocks=10, own_blocks=2, task_embedding=True
            ),
            "transformer12": models.TransformerLM(layers=12),
            "transformer16": models.TransformerLM(),
            "sparse": models.ANetLM(),
            "no_terminal": models.NoTerminalANetLM(),
            "l1_workflow_10_2": models.L1WorkflowANetLM(),
            "isolated_2_10": models.IsolatedWorkflowANetLM(),
        }
    checks = {}
    for name, model in control.items():
        counts = models.parameter_counts(model)
        numel = sum(parameter.numel() for parameter in model.parameters())
        row = expected[name]
        assert numel == counts["unique_trainable"] == row["unique"]
        assert counts["reference_parameters"] == row["upstream_reference"]
        assert counts["active_parameters_one_forward"] == row["upstream_active"]
        checks[name] = {
            "parameter_numel": numel,
            "active_upstream": counts["active_parameters_one_forward"],
            "active_task_rows_and_slots": row["active"],
            "active_upstream_minus_task_rows_and_slots": counts["active_parameters_one_forward"]
            - row["active"],
            "reference_upstream": counts["reference_parameters"],
        }
    return checks


def main():
    root = Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="amst-upstream-") as temp:
        hashes = install_snapshot(root / ".audit" / "source.zip", Path(temp))
        sys.path.insert(0, temp)
        try:
            torch.set_num_threads(1)
            core = importlib.import_module("amst_upstream.core.models")
            language = importlib.import_module("amst_upstream.lang50m.model")
            result = {
                "source_commit": COMMIT, "archive_sha256": ARCHIVE_SHA256, "source_sha256": hashes,
                "torch_version": str(torch.__version__),
                "v2_workflow_cpu": check_workflow(core),
                "language_meta": check_language(language),
            }
        finally:
            sys.path.remove(temp)
    (root / "results" / "check_upstream.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
