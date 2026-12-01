"""Resume and checkpoint behavior: an interrupted run continues exactly, and a critic switched
on at a checkpoint (`RESUME_FRESH`) continues exactly like a run that had it idle all along.
"""

import torch
from _tiny import SCRIPT, TINY_ARCH, TINY_CRITIC, knobs, run_checks, run_dir_of, train
from safetensors.torch import load_file

from latentdragon.training.callbacks.validation import CheckpointCallback
from latentdragon.training.checkpoint import latest
from latentdragon.training.entry import run

OPTIONS = dict(
    MAX_STEPS=4,
    EMA_DECAY=0.9,
    GRAD_ACC=2,
    GAN_SCHEME={"name": "taming", "disc_start": 0},
    CRITIC=TINY_CRITIC,
)

# The tiny model with a KL latent: the encoder emits mean and logvar
KL_ARCH = {
    **TINY_ARCH,
    "encoder": {**TINY_ARCH["encoder"], "out_channels": 8},
    "latent": "kl",
}


def saved(run_dir, name: str) -> dict:
    """One tensor file of the run's newest checkpoint."""
    return load_file(str(latest(run_dir / "checkpoints") / name))


def assert_identical(first: dict, second: dict) -> None:
    assert set(first) == set(second)
    for key, value in first.items():
        assert torch.equal(value, second[key]), key


def crash_after_first_save(values: dict) -> None:
    """Train until the first checkpoint is written, then die as a kill would."""
    save = CheckpointCallback.on_step_end

    def crash(self, state, batch=None):
        save(self, state, batch)
        raise KeyboardInterrupt

    CheckpointCallback.on_step_end = crash
    try:
        train(values)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("the run was expected to crash")
    finally:
        CheckpointCallback.on_step_end = save


def crashed_run_ends_like_an_uninterrupted_one(folder) -> None:
    whole = train(knobs(folder / "whole", **OPTIONS))

    crashed = knobs(folder / "crashed", **OPTIONS)
    run_dir = run_dir_of(crashed)
    crash_after_first_save(crashed)
    run(dict(crashed, RESUME=str(run_dir)), str(SCRIPT))

    for name in ("trainable.safetensors", "ema.safetensors"):
        assert_identical(saved(whole, name), saved(run_dir, name))


def changed_knob_is_refused_on_resume(folder) -> None:
    values = knobs(folder)
    run_dir = train(values)

    try:
        run(dict(values, LR=1.0, RESUME=str(run_dir)), str(SCRIPT))
    except SystemExit as err:
        assert "resume drift on LR" in str(err)
    else:
        raise AssertionError("a changed knob was accepted")


def failed_save_keeps_the_last_good_checkpoint(folder) -> None:
    values = knobs(folder, CKPT_EVERY=1)
    checkpoints = run_dir_of(values) / "checkpoints"
    checkpoints.mkdir(parents=True)

    # a file where step 2 wants its folder makes that write fail
    (checkpoints / "step_00000002.partial").write_text("in the way")

    train(values)
    assert latest(checkpoints).name == "step_00000001"


def critic_switched_on_at_a_checkpoint_matches_one_idle_from_the_start(folder) -> None:
    """GAN from step 2 of a plain run's checkpoint ends bit for bit like a GAN run with
    `disc_start=2`: fresh critic init, fresh optimizer, its schedule caught up."""
    gan = dict(OPTIONS, GAN_SCHEME={"name": "taming", "disc_start": 2})
    whole = train(knobs(folder / "whole", **gan))

    plain = knobs(folder / "branch", **dict(OPTIONS, GAN_SCHEME="none", CRITIC=None))
    run_dir = run_dir_of(plain)
    crash_after_first_save(plain)
    branched = dict(
        knobs(folder / "branch", **gan),
        RESUME=str(run_dir),
        RESUME_FRESH=["critic"],
        RESUME_IGNORE=["GAN_SCHEME", "CRITIC"],
    )
    run(branched, str(SCRIPT))

    for name in ("trainable.safetensors", "ema.safetensors"):
        assert_identical(saved(whole, name), saved(run_dir, name))


def fresh_parts_are_refused_when_wrong(folder) -> None:
    """A fresh part the checkpoint already holds, or one that names nothing, is refused."""
    values = knobs(folder, **OPTIONS)
    run_dir = train(values)
    for fresh, message in ((["critic"], "already holds"), (["critc"], "no saved part")):
        try:
            run(dict(values, RESUME=str(run_dir), RESUME_FRESH=fresh), str(SCRIPT))
        except ValueError as err:
            assert message in str(err), err
        else:
            raise AssertionError(f"RESUME_FRESH={fresh} was accepted")


def encoder_held_from_a_step_stops_moving(folder) -> None:
    """`FREEZE_ENCODER_AT = 2`: two steps train everything, then the encoder and the latent
    def's encode side stay bit for bit while the decoder keeps training with the critic; a
    crashed run resumes into the same end."""
    options = dict(
        OPTIONS,
        ARCH=KL_ARCH,
        AUX_WEIGHTS={"kl": 1e-3},
        CKPT_EVERY=1,
        FREEZE_ENCODER_AT=2,
    )
    whole = train(knobs(folder / "whole", **options))
    steps = sorted((whole / "checkpoints").glob("step_*"))
    weights = [load_file(str(step / "trainable.safetensors")) for step in steps[-4:]]
    held = [key for key in weights[0] if key.startswith("model.encoder.")]
    free = [key for key in weights[0] if key.startswith("model.decoder.")]
    assert held and free

    # Step 2 still trains the encoder; steps 3 and 4 leave it alone
    assert any(not torch.equal(weights[0][key], weights[1][key]) for key in held)
    for later in weights[2:]:
        for key in held:
            assert torch.equal(weights[1][key], later[key]), key
        assert any(not torch.equal(weights[1][key], later[key]) for key in free)

    crashed = knobs(folder / "crashed", **options)
    run_dir = run_dir_of(crashed)
    crash_after_first_save(crashed)
    run(dict(crashed, RESUME=str(run_dir)), str(SCRIPT))
    for name in ("trainable.safetensors", "ema.safetensors"):
        assert_identical(saved(whole, name), saved(run_dir, name))


if __name__ == "__main__":
    run_checks(
        crashed_run_ends_like_an_uninterrupted_one,
        changed_knob_is_refused_on_resume,
        failed_save_keeps_the_last_good_checkpoint,
        critic_switched_on_at_a_checkpoint_matches_one_idle_from_the_start,
        fresh_parts_are_refused_when_wrong,
        encoder_held_from_a_step_stops_moving,
    )
