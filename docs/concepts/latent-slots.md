# Latent slots

Two kinds of latent work touch training differently.

| Slot | Contract | Fits |
| --- | --- | --- |
| `LATENT_VIEW` | `(x, latent, step) -> (x', latent')`, extra decode and recon | equivariance, masking |
| `LATENT_TERM` | `(LatentCtx) -> (loss, logs)`, no decode | alignment, regularizers |
| `TEACHER` | frozen `features(x)` of the data slots, never checkpointed | feature models |
| `WEIGHTING` | `fixed`, `scheduled`, `adaptive` | term weights |

A view declares `adversarial` (the critic sees it), `codebook_safe` (it stays on the
codebook) and `domains`. Each view has its own recon pass, so views may change resolution. A
term declares `requires`, `teacher` and `group`. Owned parameters train and checkpoint but
never reach exports. A term that runs its own passes (the `mae` term's masked encoder walk)
gets the uncompiled model once in `bind(model)`, before it moves to the device, and keeps the
parts it calls as plain attributes so their parameters stay the model's; `post_step(step, sync)`
runs once per optimizer step after the weight EMA, for term state shared across ranks.

Terms and latent def losses share one path: live scalars in the composed backward, reaching
the encoder without passing through `x_hat`. Seed logic is unchanged by them.

Config checks refuse work that cannot act: encoder-side terms with a frozen encoder, views
with decoder and head frozen, and non-codebook-safe views on a latent def with a codebook unless
`ALLOW_OFF_CODEBOOK`. `LatentCtx` carries the data slots, the `Encoded` record (its latent def's
`raw` view is the mean of a `kl`), the reconstruction with its seeds, and `states`: the main
pass's slot-boundary values by the part that wrote them, `encoder` (before the latent def),
`latent` and `decoder` (the output latent the head reads). A term reads any of them, and
`parts_of(spec)` names the parts it trains for the freeze check.

## State RMS

`state_rms` pulls the per-position RMS of a state toward `target`, as a loss instead of a norm.
Its knobs: `at` (`encoder`, `latent`, `decoder`), `slot` (one slot path, or every float
tensor), `target`, `groups` (channel groups, each with its own RMS) and `channel_dim`.

```python
LATENT_TERMS = [
    # Output latent: holds the decoder's scale against the head's
    {"term": {"name": "state_rms", "at": "decoder"},
     "weight": {"name": "fixed", "weight": 0.01}},
    # Encoder output before a partition-wise RMS-normed vq: groups = partitions
    {"term": {"name": "state_rms", "at": "encoder", "groups": 16},
     "weight": {"name": "fixed", "weight": 0.01}},
]
```

Its logs are `train/state_rms/<at>/<slot>_loss` and `_rms`; `encoder_output/` and
`output_latent/` log the mean, std and largest magnitude of both states on metrics steps.

## Self alignment

`self_vf` is VA-VAE's VF loss with the encoder output as its own teacher, held with no
gradient. The student is the latent a `bottleneck` writes from it. Per cell, a 1x1 projection of
the student (owned by the term, never exported) should point along the teacher, a marginal
cosine `relu(1 - cos_margin - cos)`; per cell pair within an image, the student's cosine matrix
should match the teacher's, `relu(|gap| - dist_margin)`. `center` removes each image's mean cell
before the matrices, so a direction every cell shares does not flatten them.

```python
LATENT_TERMS = [
    {"term": {"name": "self_vf", "cos_margin": 0.5, "dist_margin": 0.25, "center": True},
     "weight": {"name": "fixed", "weight": 0.1}},
]
```

Its logs are `train/self_vf/loss`, `cos_loss`, `dist_loss`, `cosine` and `dist_gap`.

## Semantic JEPA

`semantic_jepa` predicts the encoder output from itself. The image is encoded once, the feature
grid is split per image into two complementary halves of `unit x unit` squares, and a transformer
predictor (owned by the term, never exported) fills each hidden half from the visible one, so
every cell is a target once. The loss is the channel-mean half squared error on hidden cells.

`context_grad` and `target_grad` scale the gradient that reaches the encoder through the
predictor's input and through the target: `(1, 0)` is forward, `(0, 1)` reverse, `(0, 0)` trains
the predictor only. Both ramp in over `grad_ramp` steps from `grad_start`; the predictor trains
at full strength from step 0.

```python
LATENT_TERMS = [
    {"term": {"name": "semantic_jepa", "context_grad": 0.0, "target_grad": 1.0, "unit": 4,
              "predictor": {"dim": 384, "depth": 6, "num_heads": 6, "ffn_dim": 1152},
              "grad_ramp": 5000, "grad_every": 100}},
]
```

Its logs are `train/jepa/loss`, `unexplained` (the loss against predicting each channel's mean)
and `grad_share`. Every `grad_every` steps it also logs what each routing would send to the
encoder output at full strength, next to reconstruction's gradient there:
`{forward,reverse}_grad_norm`, `_grad_ratio` and `_grad_cosine`, and `recon_grad_norm`. The
predictor shares the model's optimizer bundle, so its gradient counts in the bundle's clip norm
(`checks/jepa.py`).

No EQ-VAE ships, and no VA-VAE with an external teacher. They are expected to arrive as one
view and one term.
