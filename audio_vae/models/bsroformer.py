from __future__ import annotations

import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from einops import rearrange
import numpy as np
import librosa
from dataclasses import dataclass

from audio_vae.models.fourier import Fourier
from audio_vae.models.attention import Block
from audio_vae.models.rope import RoPE
from audio_vae.models.bandsplit import BandSplit


class BSRoformer(Fourier):
    def __init__(
        self,
        audio_channels=2,
        sample_rate=44100,
        n_fft=2048,
        hop_length=441,
        n_bands=256,
        band_dim=64,
        patch_size=[4, 4],
        register_size=1,
        register_dim=64,
        dim=768,
        n_layers=12,
        n_heads=12,
        rope_len=8192,
        **kwargs
    ) -> None:

        super().__init__(
            n_fft=n_fft, 
            hop_length=hop_length, 
            return_complex=True, 
            normalized=True
        )

        self.patch_size = patch_size
        self.register_size = register_size

        # Band split
        self.bandsplit = BandSplit(
            sr=sample_rate, 
            n_fft=n_fft, 
            n_bands=n_bands,
            in_channels=audio_channels * 2,  # real + imag
            out_channels=band_dim
        )

        self.patch = nn.Conv2d(band_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.unpatch = nn.ConvTranspose2d(dim, band_dim, kernel_size=patch_size, stride=patch_size)

        self.enc_register = nn.Parameter(0.1 * torch.randn(register_size, dim))
        self.dec_register = nn.Parameter(0.1 * torch.randn(n_bands // patch_size[1], dim))

        self.enc_proj = nn.Linear(dim, register_dim)
        self.dec_proj = nn.Linear(register_dim, dim)

        # RoPE
        self.rope = RoPE(head_dim=dim // n_heads, max_len=rope_len)

        # Transformer blocks
        self.enc_blocks = nn.ModuleList(Block(dim, n_heads) for _ in range(n_layers))
        self.dec_blocks = nn.ModuleList(Block(dim, n_heads) for _ in range(n_layers))

    def forward(self, audio: Tensor) -> Tensor:
        """Separation model.

        b: batch_size
        c: channels_num
        l: audio_samples
        t: frames_num
        f: freq_bins

        Args:
            audio: (b, c, t)

        Outputs:
            output: (b, c, t)
        """

        # --- 1. Encode ---
        # 1.1 Complex spectrum
        complex_sp = self.stft(audio)  # shape: (b, c, t, f)

        x = torch.view_as_real(complex_sp)  # shape: (b, c, t, f, 2)
        x = rearrange(x, 'b c t f k -> b (c k) t f')  # shape: (b, d, t, f)
        B = x.shape[0]
        T = x.shape[2]

        # 1.2 Pad stft
        x = self.pad_tensor(x)  # x: (b, d, t, f)

        # --- Encode ---
        x = self.bandsplit.transform(x)  # shape: (b, d, t, f)

        x = self.patch(x)  # shape: (b, d, t, f)
        x = rearrange(x, 'b d t f -> (b t) f d')
        x = self.cat_register(x, self.enc_register)  # (b*t, f, d)
        
        for block in self.enc_blocks:
            x = block(x, rope=self.rope, pos=None)
        
        x = x[:, -self.register_size :, :]  # (b*t, r, d)
        x = self.enc_proj(x)  # (b*t, r, d)
        h = rearrange(x, '(b t) r d -> b t (r d)', b=B)  # E.g., (B, 25, 64)

        # Use latent here ...

        # --- Decode ---
        x = rearrange(h, 'b t (r d) -> (b t) r d', r=self.register_size)
        x = self.dec_proj(x)  # (b*t, f, d)
        x = self.cat_register(x, self.dec_register)  # (b, t, d)

        for block in self.dec_blocks:
            x = block(x, rope=self.rope, pos=None)

        x = x[:, self.register_size :, :]
        x = rearrange(x, '(b t) f d -> b d t f', b=B)
        x = self.unpatch(x)  # shape: (b, d, t, f)

        x = self.bandsplit.inverse_transform(x)  # shape: (b, d, t, f)

        # Unpad
        x = x[:, :, 0 : T, :]
        
        # 3.3 Get complex mask
        x = rearrange(x, 'b (c k) t f -> b c t f k', k=2).contiguous()
        est_stft = torch.view_as_complex(x)  # shape: (b, c, t, f)

        # 3.6 ISTFT
        output = self.istft(est_stft)  # shape: (b, c, l) 

        return output

    def pad_tensor(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Pad a spectrum that can be evenly divided by downsample_ratio.

        Args:
            x: E.g., (b, c, t=201, f)
        
        Outpus:
            output: E.g., (b, c, t=204, f)
        """

        # Pad last frames, e.g., 201 -> 204
        pad_t = -x.shape[2] % self.patch_size[0]  # Equals to p - (T % p)
        x = F.pad(x, pad=(0, 0, 0, pad_t))

        return x

    '''
    def cat_register(self, x, register):
        reg = rearrange(register, 'f d -> 1 d 1 f')
        reg = reg.repeat(x.shape[0], 1, x.shape[2], 1)
        out = torch.cat((x, reg), dim=3)  # (b, d, t, f)
        return out
    '''
    def cat_register(self, x, register):
        reg = register[None, :, :].repeat(x.shape[0], 1, 1)
        out = torch.cat((x, reg), dim=1)  # (b, t, c)
        return out