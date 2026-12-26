"""Reader v3 compatibility layer adapted from scrollread, MIT. See NOTICE.md."""

import hashlib
from pathlib import Path

import torch
from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
from torch import nn

WEIGHTS = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"


def checked(path):
    with Path(path).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != WEIGHTS:
            raise ValueError("Reader v3 SHA256 mismatch")
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if data["config"]["patch_size"] != [17, 384, 384]:
        raise ValueError("Unexpected Reader config")
    return data["model"]


def unet():
    return ResidualEncoderUNet(
        input_channels=32,
        n_stages=6,
        features_per_stage=[32, 64, 128, 256, 320, 320],
        conv_op=nn.Conv2d,
        kernel_sizes=[[3, 3]] * 6,
        strides=[[1, 1]] + [[2, 2]] * 5,
        n_blocks_per_stage=[1, 3, 4, 6, 6, 6],
        num_classes=1,
        n_conv_per_stage_decoder=[1] * 5,
        conv_bias=True,
        norm_op=nn.InstanceNorm2d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=False,
    )


class Reader(nn.Module):
    """grey values [batch, planes, rows, columns], scaled -> ink as log odds [batch, rows, columns]"""

    NAMES = (
        ("network.shared_encoder.", "flat.encoder."),
        ("network.shared_decoder.", "flat.decoder."),
        ("network.task_heads.ink.", "flat.decoder.seg_layers.4."),
        ("depth_fusion.features.", "stem."),
        ("depth_fusion.attention_logits.", "attention."),
    )

    def __init__(self, file):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True),
            nn.LeakyReLU(0.01, True),
            nn.Conv3d(16, 16, 3, padding=1, bias=False),
            nn.InstanceNorm3d(16, affine=True),
            nn.LeakyReLU(0.01, True),
        )
        self.attention = nn.Conv3d(16, 1, 1)
        self.flat = unet()
        stored, own = checked(file), {}
        for name, value in stored.items():
            for old, new in self.NAMES:
                name = name.replace(old, new)
            own[name] = value
            if name.startswith(
                "flat.encoder."
            ):  # the decoder holds the encoder a second time
                own[name.replace("flat.encoder.", "flat.decoder.encoder.")] = value
        missing, extra = self.load_state_dict(own, strict=False)
        unused = [
            k
            for k in missing
            if k.startswith("flat.decoder.seg_layers.") and ".4." not in k
        ]
        if extra or len(unused) != len(missing):
            raise ValueError(
                f"{file} is not a network of this kind: {extra[:3]} {missing[:3]}"
            )

    def forward(self, x):
        features = self.stem(x[:, None])
        share = self.attention(features).float().softmax(2).to(features.dtype)
        flat = torch.cat([(share * features).sum(2), features.amax(2)], 1)
        return self.flat(flat.contiguous(memory_format=torch.channels_last))[
            :, 0
        ].float()
