"""Fixed-resolution CellViT-256 shared decoder, implemented for NucTaper checkpoints."""

import torch
from torch import nn
from torch.nn import functional as F


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(384, eps=1e-6)
        self.norm2 = nn.LayerNorm(384, eps=1e-6)
        self.attn = nn.ModuleDict(
            dict(qkv=nn.Linear(384, 1152), proj=nn.Linear(384, 384))
        )
        self.mlp = nn.ModuleDict(
            dict(fc1=nn.Linear(384, 1536), fc2=nn.Linear(1536, 384))
        )

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = (
            self.attn.qkv(self.norm1(x))
            .view(b, n, 3, 6, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        weights = ((q @ k.transpose(2, 3)) / 8).softmax(-1)
        x = x + self.attn.proj((weights @ v).transpose(1, 2).reshape(b, n, c))
        return x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm2(x))))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = nn.ModuleDict(dict(proj=nn.Conv2d(3, 384, 16, stride=16)))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 384))
        self.pos_embed = nn.Parameter(torch.zeros(1, 197, 384))
        self.blocks = nn.ModuleList(Layer() for _ in range(12))
        self.norm = nn.LayerNorm(384, eps=1e-6)
        self.head = nn.Linear(384, 19)
        for p in [self.pos_embed, self.cls_token]:
            nn.init.trunc_normal_(p, std=0.02)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.trunc_normal_(layer.weight, std=0.02)
                nn.init.zeros_(layer.bias)

    def forward(self, rgb):
        patch = self.patch_embed.proj(rgb).flatten(2).transpose(1, 2)
        pos = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, 384, 14, 14)
        pos = (
            F.interpolate(pos, scale_factor=16.1 / 14, mode="bicubic")
            .flatten(2)
            .transpose(1, 2)
        )
        x = torch.cat((self.cls_token.expand(len(rgb), 1, 384), patch), 1) + torch.cat(
            (self.pos_embed[:, :1], pos), 1
        )
        skips = []
        for index, layer in enumerate(self.blocks, 1):
            x = layer(x)
            if index % 3 == 0:
                skips.append(x[:, 1:].transpose(1, 2).reshape(len(rgb), 384, 16, 16))
        return skips


class Conv(nn.Module):
    def __init__(self, a, b, up=False):
        super().__init__()
        layers = [nn.ConvTranspose2d(a, b, 2, stride=2)] if up else []
        self.block = nn.Sequential(
            *layers,
            nn.Conv2d(b if up else a, b, 3, padding=1),
            nn.BatchNorm2d(b),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


def stage(*channels, up=False):
    return nn.Sequential(*(Conv(a, b, up) for a, b in zip(channels, channels[1:])))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder0_skip = stage(3, 32, 64)
        self.decoder1_skip = stage(384, 256, 128, 128, up=True)
        self.decoder2_skip = stage(384, 256, 256, up=True)
        self.decoder3_skip = stage(384, 312, up=True)
        self.bottleneck_upsampler = nn.ConvTranspose2d(384, 312, 2, 2)
        for i, width, depth, out in [
            (3, 312, 3, 256),
            (2, 256, 2, 128),
            (1, 128, 2, 64),
        ]:
            branch = stage(width * 2, *([width] * depth))
            branch.append(nn.ConvTranspose2d(width, out, 2, 2))
            setattr(self, f"decoder{i}_upsampler", branch)
        self.decoder0_header = stage(128, 64, 64)

    def forward(self, image, skips):
        y = self.bottleneck_upsampler(skips[-1])
        for i in (3, 2, 1):
            side = getattr(self, f"decoder{i}_skip")(skips[i - 1])
            y = getattr(self, f"decoder{i}_upsampler")(torch.cat([side, y], 1))
        return self.decoder0_header(torch.cat([self.decoder0_skip(image), y], 1))


class NucTaper(nn.Module):
    """Five PanNuke classes, plus background. The two-stage readout is fitted separately."""

    def __init__(self):
        super().__init__()
        self.cellvit = nn.ModuleDict(
            dict(
                encoder=Encoder(),
                decoder=Decoder(),
                nuclei_binary_map_decoder=nn.Conv2d(64, 2, 1),
                hv_map_decoder=nn.Conv2d(64, 2, 1),
                nuclei_type_maps_decoder=nn.Conv2d(64, 6, 1),
            )
        )
        self.cellvit.encoder.requires_grad_(False)
        # Retained for strict loading of shared decoder checkpoints.
        self.composition_head = nn.Linear(384, 5)
        self.register_buffer("p_ref", torch.zeros(5))

    def forward(self, x, return_features=False, return_tokens=False):
        if x.shape[1:] != (3, 256, 256):
            raise ValueError("Expected BCHW RGB at 256 x 256")
        net = self.cellvit
        skips = net.encoder(x)
        y = net.decoder(x, skips)
        outputs = dict(
            nuclei_binary_map=net.nuclei_binary_map_decoder(y),
            hv_map=net.hv_map_decoder(y),
            nuclei_type_map=net.nuclei_type_maps_decoder(y),
        )
        if return_features:
            outputs["features"] = y
        if return_tokens:
            outputs["tokens"] = skips[-1]
        return outputs

    @classmethod
    def load(cls, path, device="cpu"):
        model = cls()
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        return model.to(device).eval()
