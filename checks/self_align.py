"""Self alignment: the `self_vf` term scores the latent against the encoder output's own
structure, sends no gradient into its teacher, respects its margins, ignores a shared teacher
direction when centering, and trains in a run next to the `mae` term.

Run after changing `latent/self_align.py` or the states the task hands to latent terms.

    python checks/self_align.py
"""

import json

import torch
from _tiny import knobs, run_checks, train, write_images
from masked import F16_ARCH
from masked import TERM as MAE_TERM
from safetensors.torch import load_file

from latentdragon.latent import LatentCtx
from latentdragon.latent.self_align import SelfAlignTerm, cell_cosines
from latentdragon.model import build_autoencoder


def bound_term(**spec) -> SelfAlignTerm:
    """A term bound to the f16 check model: 4-channel student, 16-channel teacher."""
    torch.manual_seed(0)
    term = SelfAlignTerm(**spec)
    term.bind(build_autoencoder(F16_ARCH))
    return term.double()


def ctx_of(teacher: torch.Tensor, student: torch.Tensor) -> LatentCtx:
    states = {"encoder": {"h": teacher}, "latent": {"z": student}}
    return LatentCtx({}, None, 0, states=states)


def projection_sized_from_model(folder) -> None:
    """The projection maps the bottleneck's latent width to the encoder output width."""
    term = bound_term()
    assert (term.proj.in_channels, term.proj.out_channels) == (4, 16)


def matched_student_scores_zero(folder) -> None:
    """A student with the teacher's cosine matrix and a projection onto it: zero loss."""
    term = bound_term()
    teacher = torch.randn(2, 16, 4, 4, dtype=torch.float64)
    basis = torch.linalg.qr(torch.randn(16, 16, dtype=torch.float64))[0]
    # The first 4 channels of an orthogonal rotation keep all of a rank-4 teacher
    low_rank = torch.einsum("bchw,cd->bdhw", teacher[:, :4], basis[:4])
    student = torch.einsum("bdhw,dc->bchw", low_rank, basis[:4].T)
    with torch.no_grad():
        term.proj.weight.copy_(basis[:4].T[..., None, None])
        term.proj.bias.zero_()
    loss, logs = term(ctx_of(low_rank, student))
    assert loss.abs() < 1e-12, logs


def teacher_gets_no_gradient(folder) -> None:
    """Only the student and the projection get gradient; the teacher is held."""
    term = bound_term()
    teacher = torch.randn(2, 16, 4, 4, dtype=torch.float64, requires_grad=True)
    student = torch.randn(2, 4, 4, 4, dtype=torch.float64, requires_grad=True)
    loss, _ = term(ctx_of(teacher, student))
    loss.backward()
    assert teacher.grad is None
    assert student.grad.abs().amax() > 0 and term.proj.weight.grad.abs().amax() > 0


def margins_silence_small_gaps(folder) -> None:
    """With margins wide enough, a mismatched student gets no loss and no gradient."""
    term = bound_term(cos_margin=2.0, dist_margin=2.0)
    teacher = torch.randn(2, 16, 4, 4, dtype=torch.float64)
    student = torch.randn(2, 4, 4, 4, dtype=torch.float64, requires_grad=True)
    loss, _ = term(ctx_of(teacher, student))
    loss.backward()
    assert loss == 0 and torch.equal(student.grad, torch.zeros_like(student.grad))


def centering_ignores_a_shared_direction(folder) -> None:
    """A vector added to every cell of an image leaves the centered cosine matrix unchanged."""
    teacher = torch.randn(2, 16, 4, 4, dtype=torch.float64)
    shifted = teacher + torch.randn(2, 16, 1, 1, dtype=torch.float64) * 10
    # fp32 inside: the shift costs a few bits
    assert torch.allclose(
        cell_cosines(teacher, True), cell_cosines(shifted, True), atol=1e-5
    )
    assert not torch.allclose(
        cell_cosines(teacher, False), cell_cosines(shifted, False)
    )


def term_trains_in_a_run(folder) -> None:
    """A run with `mae` and `self_vf` logs both and checkpoints the projection, not exports."""
    run_dir = train(
        knobs(
            folder,
            ARCH=F16_ARCH,
            SIZE=32,
            TRAIN_SOURCES=[
                {"name": "image_folder", "root": write_images(folder / "d32", size=32)}
            ],
            LATENT_TERMS=[
                {"term": {"name": "mae", **MAE_TERM}},
                {"term": {"name": "self_vf"}},
            ],
        )
    )
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").open()]
    for key in ("train/mae/loss", "train/self_vf/cos_loss", "train/self_vf/dist_loss"):
        assert any(key in row for row in rows), key
    saved = load_file(str(next(run_dir.rglob("trainable.safetensors"))))
    assert "latent_terms.1.proj.weight" in saved
    assert not any("proj" in key for key in saved if key.startswith("model.latent"))


if __name__ == "__main__":
    run_checks(
        projection_sized_from_model,
        matched_student_scores_zero,
        teacher_gets_no_gradient,
        margins_silence_small_gaps,
        centering_ignores_a_shared_direction,
        term_trains_in_a_run,
    )
