"""Self alignment: the latent keeps the structure of the encoder's own output, VA-VAE style.

The teacher is the main pass's encoder output with no gradient; the student is the latent the
bottleneck writes from it. Two VA-VAE losses tie them per image: a marginal cosine between a
1x1 projection of the student and the teacher at every cell, and a marginal match of the two
cell-by-cell cosine matrices. The projection trains with the model and is never exported.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from latentdragon.latent.context import LatentCtx
from latentdragon.latent.terms import LATENT_TERM, LatentTerm


def cell_cosines(x: Tensor, center: bool) -> Tensor:
    """(B, C, h, w) -> (B, hw, hw) cosine of every cell pair within each image, fp32."""
    cells = x.float().flatten(2).transpose(1, 2)
    if center:
        cells = cells - cells.mean(1, keepdim=True)
    cells = F.normalize(cells, dim=-1)
    return cells @ cells.transpose(1, 2)


@LATENT_TERM.register("self_vf")
class SelfAlignTerm(LatentTerm):
    """VA-VAE's VF loss with the encoder output as its own teacher.

    `teacher_slot` and `student_slot` name the encoder-output and latent slots. `cos_margin` and
    `dist_margin` are VA-VAE's m1 and m2: cells whose cosine is within `1 - cos_margin`, and
    cell pairs whose cosines differ by less than `dist_margin`, get no gradient. `center`
    removes each image's mean cell before the cosine matrices, so a shared direction in the
    teacher does not flatten them. The loss is `cos_weight * cos + dist_weight * dist`.
    """

    requires = ("encoder",)

    def __init__(
        self,
        teacher_slot: str = "h",
        student_slot: str = "z",
        cos_margin: float = 0.5,
        dist_margin: float = 0.25,
        cos_weight: float = 1.0,
        dist_weight: float = 1.0,
        center: bool = True,
    ):
        super().__init__()
        self.teacher_slot = teacher_slot
        self.student_slot = student_slot
        self.cos_margin = cos_margin
        self.dist_margin = dist_margin
        self.cos_weight = cos_weight
        self.dist_weight = dist_weight
        self.center = center
        self.proj: torch.nn.Conv2d | None = None

    def bind(self, model: torch.nn.Module) -> None:
        """Size the student-to-teacher projection from the encoder output and bottleneck."""
        latent = model.latent
        if not hasattr(latent, "down"):
            raise ValueError(
                "self_vf needs a `bottleneck` latent def to size its student"
            )
        student = latent.down.out_channels // latent.inner.input_factor
        teacher = model.encoder.out_channels
        self.proj = torch.nn.Conv2d(student, teacher, 1)

    def forward(self, ctx: LatentCtx) -> tuple:
        target = ctx.states["encoder"][self.teacher_slot].detach()
        student = ctx.states["latent"][self.student_slot]

        # Per cell: the projected student points along the teacher, up to the margin
        cosine = F.cosine_similarity(self.proj(student).float(), target.float(), dim=1)
        cos_loss = F.relu(1 - self.cos_margin - cosine).mean()

        # Per cell pair: the student's cosine matrix matches the teacher's, up to the margin
        gap = cell_cosines(student, self.center) - cell_cosines(target, self.center)
        dist_loss = F.relu(gap.abs() - self.dist_margin).mean()

        loss = self.cos_weight * cos_loss + self.dist_weight * dist_loss
        logs = {
            "train/self_vf/loss": loss.detach(),
            "train/self_vf/cos_loss": cos_loss.detach(),
            "train/self_vf/dist_loss": dist_loss.detach(),
            "train/self_vf/cosine": cosine.detach().mean(),
            "train/self_vf/dist_gap": gap.detach().abs().mean(),
        }
        return loss, logs
