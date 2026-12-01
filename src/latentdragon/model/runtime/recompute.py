"""In-place model mechanics; none of them changes state dict keys."""

from collections.abc import Sequence
from functools import partial

import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from latentdragon.model.nn.blocks import Block
from latentdragon.model.runtime.compile import compile_wrapper


def _plain(forward):
    """The undecorated function behind a `compile_wrapper` forward."""
    return getattr(forward, "__wrapped__", forward)


def recomputed(block: Block, method: str = "forward"):
    """`block.<method>` checkpointed, compiled as one graph under the `module` scope.

    The block's own compiled forward would hide its ops from the checkpoint, so the plain
    method goes in and the recompute fuses into the backward kernels.
    """
    plain = partial(_plain(getattr(type(block), method)), block)
    return compile_wrapper(
        partial(checkpoint, plain, use_reentrant=False), scope="module"
    )


def apply_recompute(module: nn.Module, only: Sequence[str] | None = None) -> int:
    """Swap blocks' `forward`, and their masked walk where they have one, for checkpointed
    callables; returns how many blocks were wrapped.

    `only` limits it to blocks under those module paths of `module` (`decoder`,
    `decoder.stages.5`); `None` takes every block. Latent terms that walk blocks of their own
    go through here too.
    """
    wrapped = 0
    for name, block in module.named_modules():
        if not isinstance(block, Block):
            continue
        if only is not None and not any(under(name, path) for path in only):
            continue
        wrapped += 1
        if "forward" not in vars(block):
            block.forward = recomputed(block)
        if type(block).masked is not Block.masked and "masked" not in vars(block):
            block.masked = recomputed(block, "masked")
    return wrapped


def under(name: str, path: str) -> bool:
    """Whether the module `name` is `path` or inside it."""
    return name == path or name.startswith(f"{path}.")
