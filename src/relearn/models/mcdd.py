"""Independent implementation of the publicly described MCDD architecture."""

from functools import lru_cache
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34


@lru_cache(maxsize=16)
def hilbert_order(height, width):
    """Return flat grid indices in Hilbert order, omitting coordinates outside the grid."""
    if min(height, width) < 1:
        raise ValueError("Positive Hilbert grid dimensions required")
    side = 1 << (max(height, width) - 1).bit_length()
    indices = []
    for distance in range(side * side):
        x = y = 0
        scale, remaining = 1, distance
        while scale < side:
            rx = (remaining >> 1) & 1
            ry = (remaining ^ rx) & 1
            if not ry:
                if rx:
                    x, y = scale - 1 - x, scale - 1 - y
                x, y = y, x
            x += scale * rx
            y += scale * ry
            remaining >>= 2
            scale *= 2
        if y < height and x < width:
            indices.append(y * width + x)
    return tuple(indices)


def diagonal_scan(gate, update, block_size=32):
    """Compute h[t] = gate[t] * h[t-1] + update[t] with stable block prefixes."""
    length = gate.shape[-1]
    pad = (-length) % block_size
    gate, update = gate.float(), update.float()
    gate = F.pad(gate, (0, pad), value=1).unflatten(-1, (-1, block_size))
    update = F.pad(update, (0, pad)).unflatten(-1, (-1, block_size))
    product = gate.cumprod(-1)
    local = product * (update / product).cumsum(-1)
    decay, end = product[..., -1], local[..., -1]
    shift = 1
    while shift < end.shape[-1]:
        end = torch.cat((end[..., :shift], end[..., shift:] + decay[..., shift:] * end[..., :-shift]), -1)
        decay = torch.cat((decay[..., :shift], decay[..., shift:] * decay[..., :-shift]), -1)
        shift *= 2
    carry = F.pad(end[..., :-1], (1, 0))
    return (local + product * carry.unsqueeze(-1)).flatten(-2)[..., :length]


class SelectiveSSM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input = nn.Conv1d(width, 3 * width, 1)
        self.local = nn.Conv1d(width, width, 3, groups=width)
        self.output = nn.Conv1d(width, width, 1)

    def forward(self, x):
        value, dt, readout = self.input(x).chunk(3, dim=1)
        value = F.silu(self.local(F.pad(value, (2, 0))))
        gate = 0.5 + 0.49 * dt.float().sigmoid()
        state = diagonal_scan(gate, (1 - gate) * value)
        return self.output(state.to(value.dtype) * F.silu(readout))


class HilbertSSM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.forward_scan = SelectiveSSM(width)
        self.backward_scan = SelectiveSSM(width)
        self.register_buffer("order", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("inverse", torch.empty(0, dtype=torch.long), persistent=False)
        self.grid = None

    def forward(self, x):
        height, width = x.shape[-2:]
        if self.grid != (height, width):
            self.order = torch.tensor(hilbert_order(height, width), device=x.device)
            self.inverse = self.order.argsort()
            self.grid = (height, width)
        seq = x.flatten(2).index_select(-1, self.order)
        mixed = self.forward_scan(seq) + self.backward_scan(seq.flip((-1,))).flip((-1,))
        return mixed.index_select(-1, self.inverse).reshape_as(x)


class GridAttention(nn.Module):
    offsets = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1))

    def __init__(self, width):
        super().__init__()
        self.query = nn.Conv2d(width, width, 1)
        self.key = nn.Conv2d(width, width, 1)
        self.value = nn.Conv2d(width, width, 1)
        self.output = nn.Conv2d(width, width, 1)
        self.scale = width ** -0.5

    @staticmethod
    def neighbors(padded, height, width):
        for dy, dx in GridAttention.offsets:
            yield padded[..., 1 + dy:1 + dy + height, 1 + dx:1 + dx + width]

    def forward(self, x):
        height, width = x.shape[-2:]
        query = self.query(x)
        key = F.pad(self.key(x), (1, 1, 1, 1))
        valid = F.pad(torch.ones_like(x[:1, :1], dtype=torch.bool), (1, 1, 1, 1))
        logits = torch.stack([
            ((query * neighbor).sum(1, keepdim=True) * self.scale).masked_fill(~mask, -torch.inf)
            for neighbor, mask in zip(self.neighbors(key, height, width), self.neighbors(valid, height, width))
        ], dim=1)
        weights = logits.softmax(dim=1)
        value = F.pad(self.value(x), (1, 1, 1, 1))
        return self.output(sum(
            weight * neighbor for weight, neighbor in zip(weights.unbind(1), self.neighbors(value, height, width))
        ))


class AxialAttention(nn.Module):
    def __init__(self, width, groups=4):
        super().__init__()
        self.groups = groups
        group_width = width // groups
        self.axis = nn.Conv2d(group_width, group_width, 1)
        self.local = nn.Conv2d(group_width, group_width, 3, padding=1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        grouped = x.reshape(batch * self.groups, channels // self.groups, height, width)
        row = self.axis(grouped.mean(-1, keepdim=True)).sigmoid()
        column = self.axis(grouped.mean(-2, keepdim=True)).sigmoid()
        return (grouped * row * column * self.local(grouped).sigmoid()).reshape_as(x)


class CHAB(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(channels, width, 1) for channels in (64, 128, 256))
        self.attention = AxialAttention(width)
        self.channel = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(width, width, 1), nn.Sigmoid())
        self.spatial = nn.Conv2d(2, 1, 3, padding=1)

    def forward(self, features):
        size = tuple(side // 2 for side in features[-1].shape[-2:])
        shallow, middle, deep = [
            F.adaptive_avg_pool2d(project(feature), size)
            for project, feature in zip(self.projections, features)
        ]
        fused = self.attention(shallow + middle) + deep
        spatial = self.spatial(torch.cat((fused.mean(1, keepdim=True), fused.amax(1, keepdim=True)), 1))
        return fused * self.channel(fused) * spatial.sigmoid()


class NAFE(nn.Module):
    def __init__(self, width, sigma):
        super().__init__()
        self.expand = nn.Sequential(nn.Conv2d(width, 4 * width, 3, padding=1), nn.PixelShuffle(2))
        self.attention = nn.Conv2d(2, 1, 3, padding=1)
        self.noise_scale = nn.Parameter(torch.tensor(math.log(math.expm1(sigma))))

    def forward(self, x):
        x = self.expand(x)
        if self.training:
            gate = self.attention(torch.cat((x.mean(1, keepdim=True), x.amax(1, keepdim=True)), 1)).sigmoid()
            x = x + gate * F.softplus(self.noise_scale) * torch.randn_like(x)
        return x


class DecoderStage(nn.Module):
    def __init__(self, width, output_channels, sigma):
        super().__init__()
        self.upsample = NAFE(width, sigma)
        self.global_branch = HilbertSSM(width)
        self.local_branch = GridAttention(width)
        self.reconstruct = nn.Conv2d(width, output_channels, 1)

    def forward(self, x):
        x = self.upsample(x)
        x = self.global_branch(x) + self.local_branch(x)
        return x, self.reconstruct(x)


class MCDD(nn.Module):
    def __init__(self, encoder_weights=None, *, width=32, sigma=0.2, manifold_weight=1.0):
        super().__init__()
        if width < 4 or width % 4 or sigma <= 0 or manifold_weight < 0:
            raise ValueError("Width must be a positive multiple of four, sigma positive and manifold weight nonnegative")
        backbone = resnet34(weights=None)
        if encoder_weights is not None:
            backbone.load_state_dict(torch.load(encoder_weights, map_location="cpu", weights_only=True))
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.encoder = nn.ModuleList((backbone.layer1, backbone.layer2, backbone.layer3))
        self.stem.requires_grad_(False).eval()
        self.encoder.requires_grad_(False).eval()
        self.chab = CHAB(width)
        self.decoder = nn.ModuleList(DecoderStage(width, channels, sigma) for channels in (256, 128, 64))
        self.manifold = nn.ModuleList(nn.Conv2d(width, channels, 1) for channels in (64, 128, 256))
        self.manifold_weight = manifold_weight

    def train(self, mode=True):
        super().train(mode)
        self.stem.eval()
        self.encoder.eval()
        return self

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or any(size % 32 for size in image.shape[-2:]):
            raise ValueError("MCDD expects NCHW RGB with spatial dimensions divisible by 32")
        features = []
        with torch.no_grad():
            x = self.stem(image)
            for layer in self.encoder:
                x = layer(x)
                features.append(x)
        base = x = self.chab(features)
        reconstructed = []
        for stage in self.decoder:
            x, reconstruction = stage(x)
            reconstructed.append(reconstruction)
        return features, reconstructed[::-1], base

    @staticmethod
    def discrepancies(features, reconstructed):
        return [(1 - F.cosine_similarity(a, b, dim=1)).clamp_min(0) for a, b in zip(features, reconstructed)]

    def training_loss(self, output):
        features, reconstructed, base = output
        reconstruction = sum(value.mean() for value in self.discrepancies(features, reconstructed))
        manifold = sum(F.mse_loss(F.interpolate(project(base), size=feature.shape[-2:],
                                                 mode="bilinear", align_corners=False), feature)
                       for project, feature in zip(self.manifold, features))
        return {"loss": reconstruction + self.manifold_weight * manifold,
                "reconstruction": reconstruction, "manifold": manifold}

    def score_maps(self, output, size):
        features, reconstructed, _ = output
        maps = [F.interpolate(value.unsqueeze(1), size=size, mode="bilinear", align_corners=False)
                for value in self.discrepancies(features, reconstructed)]
        return torch.stack(maps).mean(0).squeeze(1)
