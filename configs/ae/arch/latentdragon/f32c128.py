"""LatentDragon F32C128: LatentMaid encoder and decoder around a 128-channel KL latent.

Encoder -> 512 -> bottleneck (1x1 down to 128, latent, 1x1 up to 1024) -> 1024 -> decoder.
Widths and block counts per level, f1 to f32:

    encoder  128, 128, 256, 256, 512, 512     0, 2, 2, 2, 2, 2   (no f1 stage)
    decoder   64, 128, 256, 512, 1024, 1024   2, 2, 4, 4, 4, 6

About 10M encoder and 72M decoder parameters. Swap `inner` (kl, vq, nested) to change the
latent with the same encoder and decoder.
"""

ARCH = {
    "domain": "image",
    "encoder": {
        "name": "latentmaid",
        "in_channels": 3,
        "out_channels": None,
        # (scale, hidden, mlp, blocks), pixel to latent
        "stages": [
            [2, 128, 256, 2],
            [2, 256, 512, 2],
            [2, 256, 512, 2],
            [2, 512, 1024, 2],
            [2, 512, 1024, 2],
        ],
        "norm": "layer",
        "attn": None,
        "writer_init": "output",
    },
    "latent": {
        "name": "bottleneck",
        "in_channels": 512,
        "dim": 128,
        "out_channels": 1024,
        "inner": "kl",
        # mean and logvar get a conv each
        "split_head": True,
    },
    "decoder": {
        "name": "latentmaid",
        "in_channels": 1024,
        # (scale, hidden, mlp, blocks), listed pixel to latent and run latent to pixel
        "stages": [
            [1, 64, 128, 2],
            [2, 128, 256, 2],
            [2, 256, 512, 4],
            [2, 512, 1024, 4],
            [2, 1024, 2048, 4],
            [2, 1024, 2048, 6],
        ],
        "norm": "layer",
        "attn": None,
        "writer_init": "output",
    },
    "head": {
        "name": "conv",
        "in_channels": 64,
        "out_channels": 3,
        "kernel_size": 1,
        "preserve_init": True,
        "fp32": True,
    },
}
