import torch

from experiments.anet_v2.lang50m.model import SharedDepthANetLM, parameter_counts


def test_explicit_task_map_routes_gradients_to_the_selected_workflow():
    model = SharedDepthANetLM(d=16, heads=2, ffn=32, shared_blocks=1, own_blocks=1,
                              workflow_map=(0, 0, 1), task_embedding=True)
    model(torch.randint(0, 256, (2, 8)), 2).square().mean().backward()

    assert all(p.grad is None for p in model.workflows[0].parameters())
    assert all(p.grad is not None for p in model.workflows[1].parameters())
    assert torch.count_nonzero(model.task_embedding.grad[:2]) == 0
    assert torch.count_nonzero(model.task_embedding.grad[2]) > 0


def test_task_embedding_starts_at_the_same_logits_and_counts_one_active_row():
    options = dict(d=16, heads=2, ffn=32, shared_blocks=1, own_blocks=1)
    torch.manual_seed(2026)
    plain = SharedDepthANetLM(**options)
    torch.manual_seed(2026)
    conditioned = SharedDepthANetLM(**options, task_embedding=True)
    tokens = torch.randint(0, 256, (2, 8))

    assert torch.equal(plain(tokens, 0), conditioned(tokens, 0))
    baseline = parameter_counts(plain)
    stats = parameter_counts(conditioned)
    assert stats["unique_trainable"] - baseline["unique_trainable"] == 3 * 16
    assert stats["active_parameters_one_forward"] - baseline["active_parameters_one_forward"] == 16
