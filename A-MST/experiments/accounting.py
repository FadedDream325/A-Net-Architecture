"""重算 A-Net 源码的参数与前向计算口径，无第三方依赖。"""

import json
from collections import Counter
from pathlib import Path


def linear(input_width, output_width):
    return (input_width + 1) * output_width


def reuse_ratios(unique, reachable, active, path_references, task_references, shared):
    return {
        "single_path_repeat_fraction": (path_references - active) / path_references,
        "task_expansion_repeat_fraction": (task_references - reachable) / task_references,
        "shared_across_tasks_storage_fraction": shared / unique,
    }


def prototype(h, e, tasks=3, mode="anet"):
    pre, own = linear(2, h), linear(h, e) + linear(e, 2)
    cross = linear(e, e) if mode == "cross" else 0
    stored_cross = linear(e, e) if mode in {"cross", "cross_off"} else 0
    active = pre + own + cross
    unique = pre + tasks * own + stored_cross
    references = tasks * active
    shared = pre + cross if tasks > 1 else 0
    reachable = pre + tasks * own + cross
    return {
        "unique": unique, "active": active, "path_references": active,
        "task_path_references": references, "shared_across_tasks": shared,
        "unique_on_any_path": reachable,
        **reuse_ratios(unique, reachable, active, active, references, shared),
        "dense_linear_macs": 2 * h + h * e + 2 * e + (e * e if cross else 0),
        "linear_depth": 4 if cross else 3,
    }


def workflow(in_dim, h, e, out_dims, workflows, task, active, mode, rank=8,
             cold_shared_hit=False):
    """参数计数覆盖默认训练张量，active 对应去重后的工作流编号。"""
    k = len(active)
    if not k or len(set(active)) != k or any(w not in range(workflows) for w in active):
        raise ValueError("active 必须给出去重后的有效工作流编号")
    pre, own = linear(in_dim, h), linear(h, e)
    shared_cross = mode != "none"
    cross_unique = int(shared_cross) or workflows
    cross_active = int(shared_cross) or k
    r = max(1, min(rank, e))
    adapter = linear(e, r) + linear(r, e) if mode == "adapter" else 0
    gates = len(out_dims) * workflows
    gate_active = k if k > 1 else 0
    terminal = sum(linear(e, o) for o in out_dims) + gates
    head = linear(e, out_dims[task])
    active_registry = pre + (k + cross_active) * own + k * adapter
    references_registry = pre + 2 * k * own + k * adapter
    hits = k - 1 if cold_shared_hit and shared_cross else 0
    head_macs = e * out_dims[task]
    upstream_macs = in_dim * h + 2 * k * h * e + (k * e * e if adapter else 0)
    actual_macs = in_dim * h + 2 * k * h * e + k * 2 * e * r * bool(adapter) + head_macs
    return {
        "unique": pre + (workflows + cross_unique) * own + workflows * adapter + terminal,
        "active": active_registry + head + gate_active,
        "path_references": references_registry + head + gate_active,
        "all_workflow_sites_plus_terminal_storage": pre + 2 * workflows * own + workflows * adapter + terminal,
        "same_forward_repeat_elements": (k - cross_active) * own,
        "single_path_repeat_fraction": (references_registry - active_registry)
        / (references_registry + head + gate_active),
        "upstream_cost_summary_references": references_registry + terminal,
        "upstream_cost_summary_active": active_registry + head + gates,
        "upstream_cost_summary_theoretical_flops": 2 * (upstream_macs + 2 * head_macs),
        "upstream_cost_summary_actual_flops": 2 * (upstream_macs + 2 * head_macs - hits * h * e),
        "theoretical_dense_linear_macs": actual_macs,
        "executed_dense_linear_macs_model": actual_macs - hits * h * e,
        "theoretical_registry_calls": 1 + 2 * k + k * bool(adapter),
        "executed_registry_calls_model": 1 + 2 * k + k * bool(adapter) - hits,
    }


def workflow_task_expansion(in_dim, h, e, out_dims, workflows, mode, active_mode, rank=8):
    task_paths = []
    for t in range(len(out_dims)):
        primary = t % workflows
        if active_mode == "dense":
            task_paths.append(list(range(workflows)))
        elif active_mode == "pair" and workflows > 1:
            task_paths.append([primary, (primary + 1) % workflows])
        else:
            task_paths.append([primary])
    rows = [
        workflow(in_dim, h, e, out_dims, workflows, task, active, mode, rank)
        for task, active in enumerate(task_paths)
    ]
    usage = Counter(w for path in task_paths for w in path)
    own = linear(h, e)
    r = max(1, min(rank, e))
    adapter = linear(e, r) + linear(r, e) if mode == "adapter" else 0
    gates = sum(len(path) for path in task_paths if len(path) > 1)
    common = linear(in_dim, h) + (own if mode != "none" else 0)
    per_workflow = own * (2 if mode == "none" else 1) + adapter
    shared = (common if len(out_dims) > 1 else 0) + sum(
        per_workflow for count in usage.values() if count > 1
    )
    reachable = common + per_workflow * len(usage) + gates + sum(linear(e, o) for o in out_dims)
    references = sum(row["path_references"] for row in rows)
    return {
        "task_path_references": references,
        "unique_on_any_path": reachable,
        "shared_across_tasks": shared,
        **reuse_ratios(rows[0]["unique"], reachable, rows[0]["active"],
                       rows[0]["path_references"], references, shared),
    }


def causal_block(d, f):
    return 4 * d * d + 2 * d * f + 9 * d + f


def language(mode, shared=8, private=4, workflows=2, task_embedding=False, *,
             d=512, f=2000, vocab=256, seq=128, transformer_layers=12):
    # 与实验配置一致，三任务、各有效工作流可达。统一记整张词表为参与模块。
    p = causal_block(d, f)
    common = vocab * d + 2 * d
    head = linear(d, vocab)
    upstream_virtual_references = 0
    upstream_active_delta = 0
    reported_shared_blocks = 0
    gate_table = gate_active = 0
    if mode == "transformer":
        shared = active_blocks = unique_blocks = depth = transformer_layers
        shared_task_blocks = shared
        task_embedding = True
        head_count = 1
        upstream_active_delta = 2 * d
    else:
        head_count = 3
        if mode == "shared_depth":
            if not 1 <= workflows <= 3:
                raise ValueError("三任务配置须使每个工作流可达")
            unique_blocks = shared + workflows * private
            active_blocks = depth = shared + private
            reported_shared_blocks = shared
            shared_task_blocks = shared + (private if workflows < 3 else 0)
            upstream_virtual_references = shared * (workflows - 1)
        elif mode in {"sparse", "no_terminal"}:
            pre = shared_branches = 2
            private = 4
            k = 2 if mode == "sparse" else 1
            unique_blocks = pre + 3 * private + shared_branches
            active_blocks = pre + k * private + shared_branches
            depth = pre + max(private, shared_branches)
            reported_shared_blocks = shared_branches
            shared_task_blocks = unique_blocks if mode == "sparse" else pre + shared_branches
            if mode == "sparse":
                gate_table, gate_active = 9, k
                upstream_active_delta = -gate_active
                upstream_virtual_references = shared_branches
        elif mode in {"isolated", "l1_workflow"}:
            shared = 2 if mode == "isolated" else 10
            private = 10 if mode == "isolated" else 2
            unique_blocks = shared + 3 * private
            active_blocks = depth = shared + private
            shared_task_blocks = shared
            reported_shared_blocks = 8 if mode == "l1_workflow" else 0
        else:
            raise ValueError(mode)
    unique = unique_blocks * p + common + head_count * head + 3 * d * task_embedding + gate_table
    active = active_blocks * p + common + head + d * task_embedding + gate_active
    shared_elements = shared_task_blocks * p + common + (head if head_count == 1 else 0)
    reachable = unique - gate_table + 3 * gate_active
    proxy_block = 4 * d * d + 2 * d * f + 4 * seq * d + 4 * d
    linear_macs = seq * (active_blocks * (4 * d * d + 2 * d * f) + d * vocab)
    return {
        "unique": unique, "active": active, "path_references": active,
        "task_path_references": 3 * active,
        "shared_across_tasks": shared_elements, "unique_on_any_path": reachable,
        **reuse_ratios(unique, reachable, active, active, 3 * active, shared_elements),
        "upstream_unique": unique, "upstream_active": active + upstream_active_delta,
        "upstream_reference": unique + p * upstream_virtual_references,
        "upstream_shared": p * reported_shared_blocks,
        "unique_blocks": unique_blocks, "executed_blocks": active_blocks, "serial_block_depth": depth,
        "upstream_active_flops_proxy_per_token": active_blocks * proxy_block + 2 * d * vocab,
        "upstream_reference_flops_proxy_per_token": unique_blocks * proxy_block + 2 * d * vocab,
        "dense_matmul_macs_per_sequence": linear_macs + active_blocks * 2 * seq * seq * d,
        "causal_triangle_matmul_macs_per_sequence": linear_macs + active_blocks * seq * (seq + 1) * d,
    }


def build_report():
    widths = {"small": (256, 128), "medium": (896, 448), "large": (1792, 896)}
    return {
        "source_commit": "98433df7c86d8c70b2421fd9debefd87615ca590",
        "prototype": prototype(64, 32),
        "scaling": {
            scale: {mode: prototype(h, e, mode=mode) for mode in ("anet", "cross", "cross_off")}
            for scale, (h, e) in widths.items()
        },
        "workflow_example": {
            f"{mode}_{label}": workflow(6, 16, 8, [2, 1, 5], 3, 0, active, mode,
                                        cold_shared_hit=cache)
            for mode in ("none", "block", "adapter")
            for label, active, cache in (("sparse", [0], False), ("pair", [0, 1], False),
                                         ("pair_cold_cache", [0, 1], True),
                                         ("dense", [0, 1, 2], False))
        },
        "workflow_example_task_expansion": {
            f"{mode}_{active_mode}": workflow_task_expansion(
                6, 16, 8, [2, 1, 5], 3, mode, active_mode
            )
            for mode in ("none", "block", "adapter")
            for active_mode in ("sparse", "pair", "dense")
        },
        "language_seq128": {
            "shared_depth_8_4": language("shared_depth"),
            "shared_depth_10_2": language("shared_depth", shared=10, private=2),
            "shared_depth_10_2_task_embedding": language("shared_depth", shared=10, private=2,
                                                         task_embedding=True),
            "transformer12": language("transformer"),
            "transformer16": language("transformer", transformer_layers=16),
            "sparse": language("sparse"),
            "no_terminal": language("no_terminal"),
            "l1_workflow_10_2": language("l1_workflow"),
            "isolated_2_10": language("isolated"),
        },
    }


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1] / "results" / "accounting.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(build_report(), indent=2) + "\n", encoding="utf-8")
