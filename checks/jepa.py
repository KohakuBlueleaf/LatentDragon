"""Semantic JEPA term: complementary masks, no hidden value reaching the predictor, gradient
routing as configured, and a run that trains, logs both routings' gradients and resumes.

Run after changing `latent/jepa.py` or how the task hands states to latent terms.

    python checks/jepa.py
"""

import json

import torch
from _tiny import SCRIPT, knobs, run_checks, run_dir_of, train, write_images
from masked import F16_ARCH
from resume import assert_identical, crash_after_first_save, saved

from latentdragon.latent.jepa import (
    Predictor,
    SemanticJepaTerm,
    complementary_keep,
    jepa_loss,
)
from latentdragon.training.entry import run

TINY_PREDICTOR = {"dim": 16, "depth": 2, "num_heads": 2, "ffn_dim": 32}


def predictor(channels: int = 8) -> Predictor:
    torch.manual_seed(0)
    return Predictor(channels, **TINY_PREDICTOR).double()


def term_spec(**options) -> dict:
    """A JEPA term on the tiny f16 model: a 2x2 grid, one cell per mask square."""
    return {"name": "semantic_jepa", "unit": 1, "predictor": TINY_PREDICTOR, **options}


def run_knobs(folder, term: dict, **changes) -> dict:
    return knobs(
        folder,
        ARCH=F16_ARCH,
        SIZE=32,
        TRAIN_SOURCES=[
            {"name": "image_folder", "root": write_images(folder / "d32", size=32)}
        ],
        LATENT_TERMS=[{"term": term}],
        **changes,
    )


def masks_are_complementary_halves(folder) -> None:
    """Each image shows exactly half its 4x4 squares, and the second task shows the rest."""
    keep = complementary_keep(6, (16, 16), 4, "cpu")
    first, second = keep[:6], keep[6:]
    assert keep.dtype == torch.bool and keep.shape == (12, 1, 16, 16)
    assert torch.equal(first, ~second)
    assert (first.flatten(1).sum(1) == 128).all()
    squares = first.float().unfold(2, 4, 4).unfold(3, 4, 4).flatten(-2)
    assert ((squares.sum(-1) == 0) | (squares.sum(-1) == 16)).all()
    assert not torch.equal(first[0], first[1])


def hidden_values_never_reach_the_predictor(folder) -> None:
    """Changing a hidden cell's input leaves the whole output unchanged."""
    net = predictor()
    features = torch.randn(4, 8, 8, 8, dtype=torch.float64)
    keep = complementary_keep(2, (8, 8), 4, "cpu")
    changed = torch.where(keep, features, torch.randn_like(features) * 100)
    assert torch.equal(net(features, keep), net(changed, keep))
    shown = torch.where(keep, features + 1, features)
    assert not torch.equal(net(features, keep), net(shown, keep))


def routing_sends_the_gradient_where_asked(folder) -> None:
    """Every routing has the same loss; the context and the target get the configured share,
    and the reverse gradient is the residual on each cell's hidden turn."""
    net = predictor()
    values = torch.randn(2, 8, 8, 8, dtype=torch.float64)
    keep = complementary_keep(2, (8, 8), 4, "cpu")

    def routed(context_grad, target_grad):
        net.zero_grad()
        context = values.clone().requires_grad_()
        target = values.clone().requires_grad_()
        loss = jepa_loss(context, target, net, keep, context_grad, target_grad)
        loss.backward()
        return loss.detach(), context.grad, target.grad, net.head.weight.grad.clone()

    loss, to_context, to_target, to_predictor = routed(1.0, 1.0)
    for context_grad, target_grad in ((1, 0), (0, 1), (0, 0), (0.5, 0.5)):
        other, context, target, head = routed(context_grad, target_grad)
        assert torch.allclose(other, loss)
        assert torch.allclose(head, to_predictor)
        for got, full, share in (
            (context, to_context, context_grad),
            (target, to_target, target_grad),
        ):
            if share == 0:
                assert got is None
            else:
                assert torch.allclose(got, share * full)

    # Reverse: (target - prediction) / (channels * hidden cells), on the task that hides it
    with torch.no_grad():
        pred = net(torch.cat([values, values]), keep)
    residual = (torch.cat([values, values]) - pred) * ~keep / (8 * (~keep).sum())
    assert torch.allclose(to_target, residual[:2] + residual[2:])
    assert to_target.abs().sum(1).flatten(1).gt(0).all()


def gradient_ramps_while_the_predictor_trains(folder) -> None:
    """The representation gradient is off before `grad_start` and full after the ramp."""
    term = SemanticJepaTerm(grad_start=10, grad_ramp=4)
    assert [term.ramp(step) for step in (0, 9, 10, 11, 13, 50)] == [
        0.0,
        0.0,
        0.25,
        0.5,
        1.0,
        1.0,
    ]
    assert SemanticJepaTerm().ramp(0) == 1.0
    try:
        SemanticJepaTerm(space="latent")
    except ValueError as err:
        assert "space" in str(err)
    else:
        raise AssertionError("an unbuilt space was accepted")


def run_trains_logs_gradients_and_resumes(folder) -> None:
    """A reverse run and a predictor-only run train; the gradient log holds both routings; the
    predictor is saved with the term, outside the model; a crashed run resumes exactly.
    """
    options = dict(MAX_STEPS=4, EMA_DECAY=0.9)
    reverse = term_spec(context_grad=0.0, target_grad=1.0, grad_every=1, grad_ramp=2)
    whole = train(run_knobs(folder / "whole", reverse, **options))
    rows = [json.loads(line) for line in (whole / "metrics.jsonl").open()]
    last = rows[-1]
    for key in ("loss", "unexplained", "grad_share", "recon_grad_norm"):
        assert f"train/jepa/{key}" in last, key
    for route in ("forward", "reverse"):
        for key in ("grad_norm", "grad_ratio", "grad_cosine"):
            assert (
                last[f"train/jepa/{route}_{key}"] == last[f"train/jepa/{route}_{key}"]
            )
    assert (
        rows[0]["train/jepa/grad_share"] == 0.5 and last["train/jepa/grad_share"] == 1
    )

    weights = saved(whole, "trainable.safetensors")
    assert any(key.startswith("latent_terms.0.predictor.") for key in weights)
    assert not any("predictor" in key for key in weights if key.startswith("model."))
    assert not any("predictor" in key for key in saved(whole, "ema.safetensors"))

    crashed = run_knobs(folder / "crashed", reverse, **options)
    run_dir = run_dir_of(crashed)
    crash_after_first_save(crashed)
    run(dict(crashed, RESUME=str(run_dir)), str(SCRIPT))
    for name in ("trainable.safetensors", "ema.safetensors"):
        assert_identical(saved(whole, name), saved(run_dir, name))

    # Predictor only: the model trains as if the term were absent. The predictor shares the
    # model's optimizer bundle, so the gradient clip is off here: its norm counts in the clip
    idle = term_spec(context_grad=0.0, target_grad=0.0, grad_every=1)
    free = dict(options, GRAD_CLIP=0.0)
    alone = train(run_knobs(folder / "idle", idle, **free))
    plain = train(dict(run_knobs(folder / "plain", idle, **free), LATENT_TERMS=[]))
    first, second = (saved(r, "trainable.safetensors") for r in (alone, plain))
    for key, value in second.items():
        assert torch.equal(value, first[key]), key


if __name__ == "__main__":
    run_checks(
        masks_are_complementary_halves,
        hidden_values_never_reach_the_predictor,
        routing_sends_the_gradient_where_asked,
        gradient_ramps_while_the_predictor_trains,
        run_trains_logs_gradients_and_resumes,
    )
