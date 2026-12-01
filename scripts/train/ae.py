"""Train an autoencoder. Every knob is an UPPER_CASE global; defaults are a CPU smoke run.

kogine run scripts/train/ae.py --config configs/ae/recipes/latentmaid/0222.py
"""

from typing import Literal

from latentdragon.training.entry import run

# --- run ---
NAME = "smoke"
RUNS_DIR = "runs"
RUN_ID: str | None = None
SEED = 20090220
DEVICES: list[int | str] = ["cpu"]  # e.g. [0, 1, 2, 3]
PRECISION = "bf16"  # bf16 | fp16 | fp32 | bf16-true | fp16-true
CPU_THREADS = 2  # intra-op threads per rank; data workers are separate
WANDB_PROJECT: str | None = None  # None turns wandb off; the run name is NAME
WANDB_RUN_ID: str | None = None  # continue this wandb run
WANDB_RESUME: str | None = (
    None  # None | allow | must | never; allow when a run id is set
)
WANDB_OFFLINE = False  # keep the run local; `wandb sync` uploads it later
WANDB_WATCH = 0  # log gradient and parameter histograms every N steps; 0 is off
SUMMARY_DEPTH = 2  # module summary rows down to this depth; 1 is Lightning's default
DIST_TIMEOUT_HOURS = 4
RESUME: str | None = None  # a run folder to continue
RESUME_IGNORE: list[str] = []  # knobs allowed to differ on resume
RESUME_FRESH: list[str] = []  # saved parts new since the checkpoint, e.g. a critic
INIT_FROM: str | None = (
    None  # weights for a new stage: a safetensors file or checkpoint folder
)
FREEZE: list[str] = []  # model paths held fixed, e.g. ["encoder", "latent", "decoder"]
# From this step the encoder and the latent def's encode get no gradient; 0 never
FREEZE_ENCODER_AT = 0

# --- data ---
TRAIN_SOURCES: list[dict] = []  # e.g. [{"name": "image_folder", "root": "..."}]
VAL_SOURCE: dict | None = None
SIZE = 256
NUM_WORKERS = 8
VAL_WORKERS = 4
VAL_BATCH_SIZE = 64

# --- model ---
# domain, encoder, latent, decoder and head, each a registry choice with its own kwargs;
# a recipe takes its own from configs/ae/arch/
ARCH = {
    "domain": "image",
    "encoder": {
        "name": "sdvae",
        "out_channels": 4,
        "stages": [[2, 8, 1]],
        "norm": "rms",
    },
    "latent": {"name": "vq", "dim": 4, "quantizer": {"name": "kohaku", "n_embed": 8}},
    "decoder": {
        "name": "sdvae",
        "in_channels": 4,
        "stages": [[2, 8, 1]],
        "norm": "rms",
    },
    "head": {
        "name": "conv",
        "in_channels": 8,
        "kernel_size": 3,
        "norm": "rms",
        "act": "mish",
    },
}
# True recomputes every block in the backward; a list only those under these model paths
GRAD_CKPT: bool | list[str] = False  # e.g. ["encoder.stages.0", "decoder.stages.5"]
DRAGONSCALE: dict | None = (
    None  # dragonscale.patch_model options; None trains stock weights
)
COMPILE: Literal["off", "function", "module", "model"] = "off"
COMPILE_MODE = "default"  # torch.compile mode
COMPILE_DYNAMIC = False
COMPILE_TUNE = False  # Inductor coordinate descent tuning
COMPILE_LOSS = False  # also compile the loss networks and the critic
CHANNELS_LAST = False  # image tensors and conv weights in channels-last layout
CUDNN_BENCHMARK = False  # cuDNN times its conv algorithms per shape
KERNELS = "auto"  # auto | eager
KERNEL_TUNE = "on"  # on times candidates on first use; off binds the first one

# --- objective ---
OBJECTIVE: str | None = None  # None selects the objective paired with the head
LOSS_CONFIGS: list | dict = []  # sensecraft terms; a dict of them per data slot
LOSS_16BIT = True  # hold the frozen loss networks in the compute dtype
AUX_WEIGHTS = {"vq": 1.0, "kl": 0.0}  # weight per latent def loss name; others take 1
GAN_SCHEME = "none"
CRITIC: dict | None = None  # e.g. {"name": "patchgan", "slot": "x"}

# --- latent slots ---
LATENT_VIEWS: list = []
LATENT_TERMS: list = []  # entries: {"term": spec, "weight": spec}
TEACHERS = {}
ALLOW_OFF_CODEBOOK = False

# --- step ---
BATCH_SIZE = 32  # per rank; GRAD_ACC splits it, it does not multiply it
GRAD_ACC = 1
MAX_STEPS = 0
EPOCHS = 0
GRAD_CLIP = 1.0
REDUCE_DTYPE: str | None = (
    None  # None | bf16 | fp16: wire dtype of the gradient all-reduce
)
REDUCER = {"name": "bucketed", "bucket_mib": 8.0}  # bucketed | flat | none

# --- optimizer ---
OPTIMIZER = "adam"
LR = 2e-4
LR_SCALES: dict = {}  # per group: encoder, latent, decoder, head, critic; others take 1
BETAS = (0.5, 0.95)
WEIGHT_DECAY = 0.0
SCHEDULER_CONFIG = {"mode": "cosine", "min_value": 0.01, "warmup": 0, "end": -1}
EMA_DECAY = 0.999  # 0 turns EMA off

# --- cadence ---
FLUSH_EVERY = 1  # rows per device-to-host copy; each step logs one step late either way
METRICS_EVERY = 1  # steps between PSNR, SSIM, latent and code-usage stats
USAGE_WINDOW = 1000  # steps a code counts as used in vq/usage_window
SAMPLE_EVERY = 1000
VAL_EVERY = 10000
CKPT_EVERY = 10000
CKPT_KEEP = 0  # 0 keeps every checkpoint
TIMING_EVERY = 0  # drain the device on every Nth step for exact phase times


def main():
    """Run training with this module's knobs."""
    return run(globals(), __file__)


if __name__ == "__main__":
    main()
