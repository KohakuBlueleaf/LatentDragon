# Stages and heads

The three arrows split the decoding side into a decoder and a head:

```text
input -> encode -> latent -> decoder -> output latent -> head -> output
```

Stage one trains everything with the first head. A later stage holds what should stay
fixed and retrains the rest. The tokens do not change, so generators trained on them stay
valid. Stages are separate runs linked by `INIT_FROM`, never one run with a phase switch.

```python
INIT_FROM = "runs/stage1/<id>/checkpoints/step_00400000"
FREEZE = ["encoder", "latent", "decoder"]
```

Freeze depth is a knob: `"decoder.stages.0"` holds one stage. Frozen parts stay in eval mode
and never enter a bundle. A frozen encoder runs under `no_grad`; the latent def and decoder do
too once everything before them is held, so a live encoder still gets its reconstruction
gradient. Weights of older runs, whose parts were named `bottleneck` and `trunk`, load under the
new names.

`INIT_FROM` reads live weights with EMA laid on top, reports loaded, skipped and missing
counts, and refuses to leave a frozen part unset. A staged run resumes with `RESUME`;
`INIT_FROM` is skipped once a checkpoint exists under `RESUME`.

To switch a critic on partway through a run, branch instead of restarting: copy the run's
checkpoint into a new run folder, resume it with the GAN knobs set, `RESUME_FRESH = ["critic"]`
and the changed knobs in `RESUME_IGNORE`. The model keeps its weights, optimizer, schedule and
data position; the critic starts from its init with a fresh optimizer and its schedule stepped
to the checkpoint's step. The run then continues bit for bit like one that had the critic idle
until that step (`checks/resume.py`).

To hold the encoder from a step on inside one run, set `FREEZE_ENCODER_AT`. From that step the
encoder and the latent def's encode run without gradient, so their weights and the tokens stop
moving while the decoder and head keep training, for example once the critic starts:

```python
FREEZE_ENCODER_AT = 50000
```

The held weights stay in the optimizer, the EMA and the checkpoint under their own keys, so a
run resumes on either side of the step. Latent losses (`kl`, `vq`) stop counting once held, and
latent terms that train the encoder are refused (`checks/resume.py`).

Why the split: at VQ compression much of the output is generated, not reconstructed, and
adversarial training has not been shown to help the latent. Separating them lets one latent
serve many heads. A head registers in `HEAD`, names the objective it pairs with in its
`objective` attribute, and reads the decoder's slots. `needs_pixels` is the slot for a refiner:
the task passes `pixel_source(features)` to the head. No knob configures a source yet, so
config checks refuse such a head.
