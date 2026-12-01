"""DragonScale patch: unit-row weights, with a gain only where the loss sees the scale.

`apply_scale_patch` traces one forward of the autoencoder, finds its free scales and patches
every weight in place; the model then trains raw weights and gains, under its own state dict
keys plus `<layer>.gain`. `baked_state` turns such a state back into the stock weights of the
same architecture, for export. Needs the `dragonscale` package (the `scale` extra).
"""

import dataclasses
import re

import torch
import torch.nn as nn

from latentdragon.model.core.build import build_autoencoder
from latentdragon_common.log import get_logger

try:
    import dragonscale as ds
except ImportError:
    ds = None

log = get_logger(__name__)

# The session keeps a weak reference to the traced wrapper, so the model holds it here
HOLDER = "_scale_patch"


class Traced(nn.Module):
    """The autoencoder as one tensor-to-tensor call, the form the tracer reads."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        slots, _ = self.model({self.model.encoder.input: x})
        return next(iter(slots.values()))


def example_input(model: nn.Module, channels: int) -> torch.Tensor:
    """Two random images at twice the encoder's spatial scale, enough for every stage."""
    encoder = model.encoder
    if getattr(encoder, "temporal_scale", 1) != 1:
        raise ValueError("the DragonScale patch traces image models only")
    size = encoder.spatial_scale * 2
    generator = torch.Generator().manual_seed(0)
    return torch.randn(2, channels, size, size, generator=generator)


def apply_scale_patch(model: nn.Module, options: dict, channels: int = 3):
    """Patch `model` in place with `dragonscale.patch_model(**options)`; returns the session.

    `channels` is the signal's channel count, for the example input the tracer runs.
    `options["keep_gains"]` is this module's own: a regex of layer paths (as the patch log names
    them, `model.latent.down`) that keep a gain per row whatever the analysis decides. The trace
    follows the reconstruction only, so it cannot see a scale that only a latent loss reads,
    such as the mean and logvar rows under a KL.

    Call it on the fresh CPU model, before compile, EMA and the optimizer are built: the gains
    it adds are ordinary parameters of the patched layers. The grouped launch hooks the traced
    wrapper, which training never calls, so it is off.
    """
    if ds is None:
        raise ImportError(
            "DRAGONSCALE needs the dragonscale package (the `scale` extra)"
        )
    options = dict(options)
    keep = options.pop("keep_gains", None)
    launch = {
        name: options.pop(name) for name in ("backend", "group") if name in options
    }
    traced = Traced(model)
    x = example_input(model, channels)
    before = ds.analysis.free_scales(traced, x)
    plan = ds.analysis.suggest(traced, x, **options)
    if keep is not None:
        full = ds.analysis.suggest(traced, x, **{**options, "gains": "all"})
        plan = with_kept_gains(plan, full, keep)
    plan = ds.analysis.absorb_plan(traced, plan, x)
    session = ds.apply(traced, plan, **{"group": False, **launch})
    after = ds.analysis.free_scales(traced, x)
    vars(model)[HOLDER] = (traced, session)
    log.info(
        "scale patch",
        layers=len(session.patched),
        gains=len(session.gains()),
        before=before.describe().splitlines()[0],
        after=after.describe().splitlines()[0],
    )
    return session


def with_kept_gains(plan, full, pattern: str):
    """`plan` with the layers matching `pattern` taken from `full`, the plan that keeps every
    gain; a pattern that matches no layer raises."""
    kept = {
        layer.path: layer for layer in full.layers if re.fullmatch(pattern, layer.path)
    }
    if not kept:
        raise ValueError(f"DRAGONSCALE keep_gains {pattern!r} matches no layer")
    moved = [source for source, _ in plan.moves if source in kept]
    if moved:
        raise ValueError(f"keep_gains layers had their rows moved by the plan: {moved}")
    layers = tuple(kept.get(layer.path, layer) for layer in plan.layers)
    return dataclasses.replace(plan, layers=layers)


def scale_session(model: nn.Module):
    """The session of a patched model, or None."""
    held = vars(model).get(HOLDER)
    return None if held is None else held[1]


def baked_state(arch: dict, state: dict, options: dict) -> dict:
    """The stock-key state of `arch` equal in output to the patched `state`."""
    model = build_autoencoder(arch)
    session = apply_scale_patch(model, options, arch["encoder"].get("in_channels", 3))
    model.load_state_dict(state, strict=True)
    session.bake()
    del vars(model)[HOLDER]
    return {key: value.detach().clone() for key, value in model.state_dict().items()}
