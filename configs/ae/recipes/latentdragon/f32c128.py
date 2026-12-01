"""LatentDragon F32C128: 200k steps on four GPUs with MSE + LPIPS + DINOv3 ViT feature loss and
a KL of 1e-6, under the DragonScale patch. At step 50k the taming GAN starts and the encoder is
held, so the latent stops moving while the decoder sharpens.

The released weights were trained with this recipe on a mix of about 40M images at 640 px;
`data/imagenet.py` stands in for it, so point `TRAIN_SOURCES` at your own folders. Needs the
`scale` extra.

kogine run scripts/train/ae.py --config configs/ae/recipes/latentdragon/f32c128.py
"""

from kohakuengine import use_config
from sensecraft import Term

use_config("../../data/imagenet.py")
use_config("../../precision/fp16.py")
use_config("../../arch/latentdragon/f32c128.py")
REDUCE_DTYPE = None  # fp16 compute, fp32 gradient wire

# Run identity and data loading
WANDB_PROJECT = "LatentDragon-img"
NAME = "latentdragon_f32c128"
SIZE = 256
DEVICES = [0, 1, 2, 3]
NUM_WORKERS = 16

# Reconstruction losses, auxiliary weights and the adversarial setup
LOSS_CONFIGS = [
    Term("mse"),
    # shift=16: a random crop per step moves VGG's deepest pool grid and DINO's patch grid
    Term("lpips", 0.1, net="vgg", monitor=False, shift=16),
    Term("dino_vit", 250, model="base", use_gram=False, shift=16),
]
# KL is summed over the latent and meaned over the batch
AUX_WEIGHTS = {"vq": 0.0, "kl": 1e-6}
GAN_SCHEME = {
    "name": "taming",
    "disc_start": 50000,
    "disc_weight": 0.5,
    "gen_adv_loss": "hinge",
    "disc_loss": "hinge",
    "adaptive_weight": True,
    "adaptive_clip": (0.1, 10000.0),
}
CRITIC = {
    "name": "modern_patchgan",
    "ndf": 64,
    "n_layers": 3,
    "norm": "layer",
    "use_spectral_norm": False,
}
LATENT_TERMS = []
# Once the GAN starts, the encoder and the latent's mean and logvar convs get no gradient
FREEZE_ENCODER_AT = 50000

# Loop length and memory
# Per GPU per step (256 in total), split into GRAD_ACC micro-batches of 32
BATCH_SIZE = 64
GRAD_ACC = 2
EPOCHS = 0
MAX_STEPS = 200000
GRAD_CLIP = 1.0
# The GAN phase holds both micro-batches' graphs, which fits a 32 GB card only with the
# high-res blocks checkpointed: encoder f2 and decoder f2, f1
GRAD_CKPT = ["encoder.stages.0", "decoder.stages.4", "decoder.stages.5"]
# DragonScale: unit-row weights, a gain only where the loss sees the scale. The mean conv gets
# unit rows without a gain. The logvar conv keeps a gain per row, which starts at 0 (logvar 0):
# only the KL and the sampling read it, and the trace sees neither
DRAGONSCALE = {"gains": "selective", "keep_gains": r"model\.latent\.down_extra"}
COMPILE = "model"
COMPILE_LOSS = True

# Optimizer, schedule and EMA
# The critic is stock weights, so it trains at 1e-4
LR = 2e-3
LR_SCALES = {"critic": 0.05}
BETAS = (0.5, 0.95)
WEIGHT_DECAY = 0.0
# Warmup-stable-decay: 1k warmup, flat to 150k, cosine to 1% over the last 50k
SCHEDULER_CONFIG = {
    "mode": "composer",
    "schedules": [
        {"mode": "constant", "warmup": 1000, "end": 150000},
        {"mode": "cosine", "min_value": 0.01, "end": 200000},
    ],
}
EMA_DECAY = 0.999

# Validation, checkpoint and sample cadence (steps)
VAL_EVERY = 10000
CKPT_EVERY = 10000
SAMPLE_EVERY = 2000
