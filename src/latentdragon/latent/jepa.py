"""Feature JEPA on the encoder output, as the `semantic_jepa` latent term.

The image is encoded once. The feature grid is split per image into two complementary halves of
`unit x unit` squares; a transformer predictor, shared by both halves, fills each hidden half
from the visible one, so every cell is a target exactly once. `grad_scale` routes the gradient:
`context_grad` scales what reaches the encoder through the predictor's input, `target_grad` what
reaches it through the target, and the predictor itself always trains at full strength.
"""

import torch
import torch.nn as nn
from torch import Tensor

from latentdragon.latent.context import LatentCtx
from latentdragon.latent.mae import sample_keep
from latentdragon.latent.terms import LATENT_TERM, LatentTerm
from latentdragon.model.core import tree
from latentdragon.model.nn.layers import SwiGLU
from latentdragon.model.runtime.compile import SETUP

SPACES = ("feature",)
# Gradient multipliers (context, target) of the two pure routings
ROUTES = {"forward": (1.0, 0.0), "reverse": (0.0, 1.0)}


def grad_scale(x: Tensor, gamma: float) -> Tensor:
    """`x` in the forward pass, `gamma` times its gradient in the backward."""
    if gamma == 0:
        return x.detach()
    if gamma == 1:
        return x
    return x.detach() + gamma * (x - x.detach())


def rope_2d(height: int, width: int, head_dim: int, device) -> tuple[Tensor, Tensor]:
    """Cos and sin of 2D rotary angles, `(height * width, head_dim // 2)` each.

    Half of the rotation pairs turn with the row, half with the column.
    """
    pairs = head_dim // 4
    freqs = 1.0 / (10000 ** (torch.arange(pairs, device=device) / pairs))
    rows = torch.arange(height, device=device)[:, None] * freqs
    cols = torch.arange(width, device=device)[:, None] * freqs
    angles = torch.cat(
        [
            rows[:, None, :].expand(height, width, pairs),
            cols[None, :, :].expand(height, width, pairs),
        ],
        dim=-1,
    ).reshape(height * width, 2 * pairs)
    return angles.cos(), angles.sin()


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate the `(even, odd)` channel pairs of `(B, heads, N, head_dim)` by the angles."""
    even, odd = x[..., 0::2], x[..., 1::2]
    turned = torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1)
    return turned.flatten(-2)


class PredictorBlock(nn.Module):
    """Pre-norm self-attention with 2D RoPE, then a pre-norm SwiGLU."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.num_heads = num_heads
        self.attn_norm = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.ffn_norm = nn.RMSNorm(dim)
        self.ffn = SwiGLU(dim, ffn_dim, dim)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        batch, count, dim = x.shape
        qkv = self.qkv(self.attn_norm(x))
        qkv = qkv.view(batch, count, 3, self.num_heads, dim // self.num_heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        attended = nn.functional.scaled_dot_product_attention(
            rotate(query, cos, sin), rotate(key, cos, sin), value
        )
        x = x + self.proj(attended.transpose(1, 2).reshape(batch, count, dim))
        return x + self.ffn(self.ffn_norm(x))


class Predictor(nn.Module):
    """Fills the hidden cells of a `(B, C, h, w)` grid from the visible ones.

    The input projection is pointwise; hidden cells are replaced by a learned token right after
    it, so no hidden value reaches the attention. The head writes raw target coordinates.
    """

    def __init__(
        self,
        in_channels: int,
        dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        ffn_dim: int = 1152,
    ):
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 4:
            raise ValueError(f"dim {dim} over {num_heads} heads needs a head dim / 4")
        self.head_dim = dim // num_heads
        self.embed = nn.Linear(in_channels, dim)
        self.mask_token = nn.Parameter(torch.zeros(dim))
        nn.init.normal_(self.mask_token, std=0.02)
        self.blocks = nn.ModuleList(
            PredictorBlock(dim, num_heads, ffn_dim) for _ in range(depth)
        )
        self.norm = nn.RMSNorm(dim)
        self.head = nn.Linear(dim, in_channels)

    def forward(self, features: Tensor, keep: Tensor) -> Tensor:
        """`keep` is `(B, 1, h, w)`, true where the cell is visible."""
        batch, channels, height, width = features.shape
        tokens = self.embed(features.flatten(2).transpose(1, 2))
        visible = keep.flatten(2).transpose(1, 2)
        tokens = torch.where(visible, tokens, self.mask_token.to(tokens.dtype))
        cos, sin = rope_2d(height, width, self.head_dim, features.device)
        for block in self.blocks:
            tokens = block(tokens, cos.to(tokens.dtype), sin.to(tokens.dtype))
        out = self.head(self.norm(tokens))
        return out.transpose(1, 2).reshape(batch, channels, height, width)


def complementary_keep(batch: int, grid: tuple[int, int], unit: int, device) -> Tensor:
    """`(2B, 1, h, w)` bool masks: a random half of the squares, then the other half."""
    squares = (grid[0] // unit) * (grid[1] // unit)
    if squares % 2:
        raise ValueError(f"{squares} mask squares cannot split into two equal halves")
    keep = sample_keep(batch, grid, 0.5, unit, device)
    return torch.cat([keep, 1 - keep], dim=0).bool()


def hidden_half_mse(pred: Tensor, target: Tensor, keep: Tensor) -> Tensor:
    """Channel-mean half squared error, averaged over the hidden cells."""
    per_cell = 0.5 * (pred.float() - target.float()).square().mean(1, keepdim=True)
    hidden = ~keep
    return (per_cell * hidden).sum() / hidden.sum()


def jepa_loss(
    context: Tensor,
    target: Tensor,
    predictor,
    keep: Tensor,
    context_grad: float,
    target_grad: float,
) -> Tensor:
    """Both complementary tasks in one predictor call; `keep` is `(2B, 1, h, w)`."""
    seen = grad_scale(context, context_grad)
    goal = grad_scale(target, target_grad)
    pred = predictor(torch.cat([seen, seen]), keep)
    return hidden_half_mse(pred, torch.cat([goal, goal]), keep)


@LATENT_TERM.register("semantic_jepa")
class SemanticJepaTerm(LatentTerm):
    """Predict the hidden half of the encoder output from the visible half.

    `context_grad` and `target_grad` are the gradient multipliers on the two sides: (1, 0) is
    forward, (0, 1) reverse, (0, 0) trains the predictor only. Both ramp linearly from zero over
    `grad_ramp` steps starting at `grad_start`, while the predictor trains from step 0. `unit` is
    the mask square in cells, `predictor` holds `Predictor` keywords, and every `grad_every`
    steps the term logs its gradient at the encoder output next to the reconstruction's
    (0 never). The predictor trains with the model and is never exported.
    """

    requires = ("encoder",)

    def __init__(
        self,
        space: str = "feature",
        context_grad: float = 0.0,
        target_grad: float = 1.0,
        unit: int = 4,
        grad_start: int = 0,
        grad_ramp: int = 0,
        grad_every: int = 0,
        predictor: dict | None = None,
        slot: str = "h",
    ):
        super().__init__()
        if space not in SPACES:
            raise ValueError(f"semantic_jepa space {space!r} is not one of {SPACES}")
        self.context_grad = context_grad
        self.target_grad = target_grad
        self.unit = unit
        self.grad_start = grad_start
        self.grad_ramp = grad_ramp
        self.grad_every = grad_every
        self.slot = slot
        self.predictor_spec = dict(predictor or {})
        self.predictor: Predictor | None = None
        self._predict = None

    def bind(self, model: torch.nn.Module) -> None:
        """Size the predictor from the encoder output and compile it with the model."""
        self.predictor = Predictor(model.encoder.out_channels, **self.predictor_spec)
        self._predict = self.predictor
        if SETUP.scope == "model":
            self._predict = torch.compile(self.predictor, **SETUP.kwargs())

    def ramp(self, step: int) -> float:
        """The share of the representation gradient let through at `step`."""
        progress = (step - self.grad_start + 1) / max(self.grad_ramp, 1)
        return min(max(progress, 0.0), 1.0)

    def forward(self, ctx: LatentCtx) -> tuple:
        feature = ctx.states["encoder"][self.slot]
        batch, _, height, width = feature.shape
        keep = complementary_keep(batch, (height, width), self.unit, feature.device)
        share = self.ramp(ctx.step)
        loss = jepa_loss(
            feature,
            feature,
            self._predict,
            keep,
            share * self.context_grad,
            share * self.target_grad,
        )

        # Loss against predicting each channel's mean: 1 is no better, 0 is exact
        spread = 0.5 * feature.detach().float().var(dim=(0, 2, 3)).mean()
        logs = {
            "train/jepa/loss": loss.detach(),
            "train/jepa/unexplained": loss.detach() / (spread + 1e-12),
            "train/jepa/grad_share": torch.tensor(share, device=feature.device),
        }
        if self.grad_every > 0 and ctx.step % self.grad_every == 0:
            logs.update(self.gradient_logs(feature, keep, ctx))
        return loss, logs

    def gradient_logs(self, feature: Tensor, keep: Tensor, ctx: LatentCtx) -> dict:
        """What each routing would send to the feature at full strength, whatever this run
        uses: its gradient norm, the reconstruction's, their ratio and their cosine."""
        if ctx.fake is None:
            return {}
        recon = tree.grad(ctx.fake, feature, grad_outputs=ctx.seed, retain_graph=True)
        logs = {"train/jepa/recon_grad_norm": recon.float().norm()}
        for name, (context_grad, target_grad) in ROUTES.items():
            probe = jepa_loss(
                feature, feature, self._predict, keep, context_grad, target_grad
            )
            logs.update(route_logs(name, torch.autograd.grad(probe, feature)[0], recon))
        return logs


def route_logs(name: str, own: Tensor, recon: Tensor) -> dict:
    """Norm of one routing's gradient, its ratio to the reconstruction's, and their cosine."""
    own, recon = own.float().flatten(), recon.float().flatten()
    return {
        f"train/jepa/{name}_grad_norm": own.norm(),
        f"train/jepa/{name}_grad_ratio": own.norm() / (recon.norm() + 1e-12),
        f"train/jepa/{name}_grad_cosine": nn.functional.cosine_similarity(
            own, recon, dim=0
        ),
    }
