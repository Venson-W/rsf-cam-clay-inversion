"""Temporal encoder and diffusion network used for the three laboratory protocols."""
# DiT blocks derived from SURGIN and facebookresearch/DiT.
# Copyright (c) Meta Platforms, Inc. and affiliates. See THIRD_PARTY.txt.
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, **kwargs):
        super().__init__()
        if kwargs or dim % num_heads:
            raise ValueError("Unsupported attention settings.")
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        n, tokens, width = x.shape
        qkv = self.qkv(x).reshape(n, tokens, 3, self.num_heads,
                                  width // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(n, tokens, width))


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features or in_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features or in_features, out_features or in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class MaterialDiT(nn.Module):
    def __init__(self, width=64, depth=3, heads=4, dimensions=3):
        super().__init__()
        self.settings = dict(width=width, depth=depth, heads=heads,dimensions=dimensions)
        self.dimensions=dimensions
        self.parameter_embed = nn.Linear(1, width)
        self.parameter_identity = nn.Parameter(torch.zeros(1, dimensions, width))
        self.t_embedder = TimestepEmbedder(width)
        # Three normalized log RSF observations and their shared log-noise scale.
        self.condition_embed = nn.Sequential(nn.Linear(4, width), nn.SiLU(),
                                              nn.Linear(width, width))
        self.blocks = nn.ModuleList([DiTBlock(width, heads, mlp_ratio=2.)
                                     for _ in range(depth)])
        self.final_layer = FinalLayer(width, patch_size=1, out_channels=1)
        self.apply(self._initialize)
        nn.init.normal_(self.parameter_identity, std=.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x, timestep, context):
        tokens = self.parameter_embed(x.unsqueeze(-1)) + self.parameter_identity
        condition = self.t_embedder(timestep) + self.condition_embed(context)
        for block in self.blocks:
            tokens = block(tokens, condition)
        return self.final_layer(tokens, condition).squeeze(-1)


def encode_context(curves, time_s, velocities, centre, scale):
    """Return time-aligned [standardized friction, scaled time, log loading] tokens."""
    curves = torch.as_tensor(curves)
    if not curves.is_floating_point():
        curves = curves.float()
    if curves.ndim == 1:
        curves = curves[None]
    t, v, centre, scale = [torch.as_tensor(a, dtype=curves.dtype, device=curves.device)
                           for a in (time_s, velocities, centre, scale)]
    if curves.ndim != 2 or any(a.shape != (curves.shape[1],) for a in (t, v, centre, scale)):
        raise ValueError('Curve tokens and all normalization/protocol arrays must align.')
    if not bool((scale > 0).all()) or not bool((v > 0).all()) or not bool((t[1:] > t[:-1]).all()):
        raise ValueError('Positive scales/velocities and increasing time are required.')
    clock = 2*(t-t[0])/(t[-1]-t[0])-1
    loading = torch.log(v/v[0])
    return torch.stack(((curves-centre)/scale, clock.expand_as(curves),
                         loading.expand_as(curves)), dim=-1)


class CurveConditionEncoder(nn.Module):
    """Temporal self-attention; time and loading are explicit token coordinates."""
    def __init__(self, width=64, heads=4, depth=2):
        super().__init__()
        self.input_projection = nn.Linear(3, width)
        block = nn.TransformerEncoderLayer(width, heads, dim_feedforward=2*width,
            dropout=0., activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, num_layers=depth, enable_nested_tensor=False)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())

    def forward(self, tokens):
        return self.output(self.encoder(self.input_projection(tokens)).mean(dim=1))


class ProtocolDiT(MaterialDiT):
    """SURGIN parameter DiT with a Transformer encoding a complete finite history."""
    def __init__(self, width=64, depth=3, heads=4, dimensions=3, condition_depth=2):
        super().__init__(width, depth, heads, dimensions)
        if dimensions != 3:
            raise ValueError('This initial finite-protocol adapter has three RSCC controls.')
        self.condition_embed = CurveConditionEncoder(width, heads, condition_depth)
        self.condition_embed.apply(self._initialize)
        self.settings['condition_depth'] = condition_depth


class Diffusion:
    """Cosine forward process with the archived float64 schedule and float32 coefficients."""
    def __init__(self, steps):
        self.num_timesteps = steps
        def alpha_bar(t):
            return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = [min(1 - alpha_bar((i + 1) / steps) / alpha_bar(i / steps), 0.999)
                 for i in range(steps)]
        self.alphas_cumprod = np.cumprod(1.0 - np.array(betas, dtype=np.float64))
        self.signal = torch.from_numpy(np.sqrt(self.alphas_cumprod)).float()
        self.noise = torch.from_numpy(np.sqrt(1.0 - self.alphas_cumprod)).float()

    def q_sample(self, x_start, t, noise):
        return self.signal[t, None] * x_start + self.noise[t, None] * noise

def diffusion(steps=1000):
    return Diffusion(steps)
