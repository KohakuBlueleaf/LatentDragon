"""DragonScale patch (`DRAGONSCALE` knob): free scales removed, gains trained and saved as
model parameters, resume exact, and exports baked back to stock weights with the same output.

Run after changing `model/runtime/scale_patch.py`, the build order in `training/build/assemble.py`
or the export script. Needs the `scale` extra.

    python checks/scale_patch.py
"""

import json

import dragonscale as ds
import torch
from _tiny import SCRIPT, knobs, run_checks, run_dir_of, train, write_images
from masked import F16_ARCH
from masked import TERM as MAE_TERM
from resume import assert_identical, crash_after_first_save, saved
from safetensors.torch import load_file

from latentdragon.latent.mae import sample_keep
from latentdragon.model import build_autoencoder
from latentdragon.model.runtime.scale_patch import (
    Traced,
    apply_scale_patch,
    baked_state,
    example_input,
    scale_session,
)
from latentdragon.training.checkpoint import latest
from latentdragon.training.checkpoint.partial import checkpoint_weights
from latentdragon.training.entry import run

OPTIONS = {"gains": "selective"}


def patched_model():
    torch.manual_seed(0)
    model = build_autoencoder(F16_ARCH)
    return model, apply_scale_patch(model, OPTIONS)


def shaken(model) -> None:
    """Move every parameter off its init, so gains and raw rows are not at their start."""
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for param in model.parameters():
            param.mul_(1 + 0.3 * torch.randn(param.shape, generator=generator))
            param.add_(0.05 * torch.randn(param.shape, generator=generator))


def run_knobs(folder, **changes) -> dict:
    return knobs(
        folder,
        ARCH=F16_ARCH,
        SIZE=32,
        TRAIN_SOURCES=[
            {"name": "image_folder", "root": write_images(folder / "d32", size=32)}
        ],
        DRAGONSCALE=OPTIONS,
        **changes,
    )


def patch_removes_free_scales(folder) -> None:
    """The stock model has free scales that change a hidden state; the patched one has none
    that hold at every size, and the gains are parameters of the model."""
    torch.manual_seed(0)
    stock = build_autoencoder(F16_ARCH)
    before = ds.analysis.free_scales(Traced(stock), example_input(stock, 3))
    assert len(before.changing) > 10, len(before.changing)

    model, session = patched_model()
    after = ds.analysis.free_scales(Traced(model), example_input(model, 3))
    assert all(not direction.exact for direction in after.changing), after.describe()
    assert len(after.changing) <= 1 and not after.unknown

    gains = {name for name, _ in model.named_parameters() if name.endswith(".gain")}
    assert gains and len(gains) == len(session.gains())
    assert gains <= set(model.state_dict())
    assert scale_session(model) is session


def baked_state_is_the_same_function(folder) -> None:
    """A stock model loaded with `baked_state` gives the patched model's output."""
    model, _ = patched_model()
    shaken(model)
    model.eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = model({"x": x})[0]["x"]
        state = baked_state(F16_ARCH, model.state_dict(), OPTIONS)
        stock = build_autoencoder(F16_ARCH).eval()
        stock.load_state_dict(state, strict=True)
        assert not any(key.endswith(".gain") for key in state)
        assert torch.allclose(stock({"x": x})[0]["x"], expected, atol=1e-5)


def masked_walk_stays_sparse(folder) -> None:
    """The patched encoder's masked walk still never reads a masked pixel."""
    model, _ = patched_model()
    shaken(model)
    encoder = model.encoder.double().eval()
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(2, 3, 64, 64, dtype=torch.float64, generator=generator)
    keep = sample_keep(2, (4, 4), 0.5, generator=generator).double()
    hidden = 1 - keep.repeat_interleave(16, -2).repeat_interleave(16, -1)
    other = x + hidden * torch.randn_like(x) * 100
    first, second = encoder.masked_features(x, keep), encoder.masked_features(
        other, keep
    )
    assert torch.equal(first, second)


def run_trains_with_a_term_and_saves_gains(folder) -> None:
    """A patched run with the MAE term and gradient checkpointing trains and saves its gains
    in the weights and the EMA."""
    run_dir = train(
        run_knobs(
            folder,
            EMA_DECAY=0.9,
            GRAD_CKPT=True,
            LATENT_TERMS=[{"term": {"name": "mae", **MAE_TERM}}],
        )
    )
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").open()]
    assert any("train/mae/loss" in row for row in rows)
    for name in ("trainable.safetensors", "ema.safetensors"):
        assert any(key.endswith(".gain") for key in saved(run_dir, name)), name


def crashed_run_resumes_exactly(folder) -> None:
    """A patched run that dies after its first checkpoint resumes to the same end, bit for bit."""
    options = dict(MAX_STEPS=4, EMA_DECAY=0.9, GRAD_CKPT=True)
    whole = train(run_knobs(folder / "whole", **options))
    crashed = run_knobs(folder / "crashed", **options)
    run_dir = run_dir_of(crashed)
    crash_after_first_save(crashed)
    run(dict(crashed, RESUME=str(run_dir)), str(SCRIPT))
    for name in ("trainable.safetensors", "ema.safetensors"):
        assert_identical(saved(whole, name), saved(run_dir, name))


def export_of_a_run_loads_into_the_stock_model(folder) -> None:
    """The export path's bake: a run's checkpoint becomes stock weights of the same output."""
    run_dir = train(run_knobs(folder))
    checkpoint = latest(run_dir / "checkpoints")
    config = json.loads((run_dir / "config.json").read_text())
    state = checkpoint_weights(checkpoint, True)

    model, _ = patched_model()
    model.load_state_dict(state, strict=True)
    stock = build_autoencoder(F16_ARCH)
    stock.load_state_dict(
        baked_state(F16_ARCH, state, config["DRAGONSCALE"]), strict=True
    )
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = model.eval()({"x": x})[0]["x"]
        assert torch.allclose(stock.eval()({"x": x})[0]["x"], expected, atol=1e-5)


def stock_weights_are_refused_as_init(folder) -> None:
    """`INIT_FROM` a stock checkpoint into a patched run is an error, not a silent rescale."""
    stock_run = train(dict(run_knobs(folder / "stock"), DRAGONSCALE=None))
    checkpoint = latest(stock_run / "checkpoints")
    assert not any(
        k.endswith(".gain") for k in load_file(str(checkpoint / "ema.safetensors"))
    )
    try:
        train(run_knobs(folder / "patched", INIT_FROM=str(checkpoint)))
    except ValueError as err:
        assert "stock weights" in str(err), err
    else:
        raise AssertionError("stock weights were accepted")


def kept_gain_keeps_a_kl_head(folder) -> None:
    """A KL latent with a split head: the mean conv gets unit rows without a gain, `keep_gains`
    leaves the logvar conv a gain per row that starts at zero, no exact free scale is added,
    and the bake gives the same function."""
    latent = {**F16_ARCH["latent"], "inner": "kl", "split_head": True}
    arch = {**F16_ARCH, "latent": latent}
    options = {**OPTIONS, "keep_gains": r"model\.latent\.down_extra"}
    torch.manual_seed(0)
    model = build_autoencoder(arch)
    apply_scale_patch(model, options)
    state = model.state_dict()
    assert "latent.down_extra.gain" in state and "latent.down.gain" not in state
    after = ds.analysis.free_scales(Traced(model), example_input(model, 3))
    assert all(not direction.exact for direction in after.changing), after.describe()

    x = torch.randn(2, 3, 32, 32)
    logvar = model.latent.down_extra(model.encoder.tensor(x))
    assert logvar.abs().max() == 0

    shaken(model)
    model.eval()
    with torch.no_grad():
        expected = model({"x": x})[0]["x"]
        stock = build_autoencoder(arch).eval()
        stock.load_state_dict(
            baked_state(arch, model.state_dict(), options), strict=True
        )
        assert torch.allclose(stock({"x": x})[0]["x"], expected, atol=1e-5)

    try:
        apply_scale_patch(build_autoencoder(arch), {**OPTIONS, "keep_gains": "nothing"})
    except ValueError as err:
        assert "matches no layer" in str(err), err
    else:
        raise AssertionError("a pattern without layers was accepted")


if __name__ == "__main__":
    run_checks(
        patch_removes_free_scales,
        baked_state_is_the_same_function,
        masked_walk_stays_sparse,
        run_trains_with_a_term_and_saves_gains,
        crashed_run_resumes_exactly,
        export_of_a_run_loads_into_the_stock_model,
        stock_weights_are_refused_as_init,
        kept_gain_keeps_a_kl_head,
    )
