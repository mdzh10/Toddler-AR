"""Torch-2-native MonoSelfPAB encoder adapter.

The module reproduces the encoder portion of the official SelfPAB
``TransformerEncoderNetwork`` without depending on its legacy Lightning 1.6
runtime.  Parameter names intentionally match the official checkpoint so that
the pretrained tensors can be loaded strictly and audited for numerical
parity.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn


class AbsolutePositionalEncoding(nn.Module):
    def __init__(self, d_model: int = 1500, max_len: int = 10_000) -> None:
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10_000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, length: int) -> torch.Tensor:
        return self.pe[:, :length]


class InputEmbeddingPosEncoding(nn.Module):
    def __init__(self, input_dim: int = 78, d_model: int = 1500) -> None:
        super().__init__()
        self.lin_proj_layer = nn.Linear(input_dim, d_model)
        self.pos_encoder = AbsolutePositionalEncoding(d_model=d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin_proj_layer(x) + self.pos_encoder(x.shape[1])


class MonoSelfPABEncoder(nn.Module):
    """Official four-layer encoder expressed using current PyTorch modules."""

    def __init__(
        self,
        *,
        input_dim: int = 78,
        d_model: int = 1500,
        nhead: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        n_encoder_layers: int = 4,
    ) -> None:
        super().__init__()
        self.emb = InputEmbeddingPosEncoding(input_dim=input_dim, d_model=d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            layer,
            num_layers=n_encoder_layers,
            enable_nested_tensor=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.transformer_encoder(
            self.emb(x), src_key_padding_mask=key_padding_mask
        )


class ToddlerTokenHead(nn.Module):
    """Prespecified two-layer per-token toddler activity classifier."""

    def __init__(
        self, input_dim: int = 1500, hidden_dim: int = 1028, classes: int = 5
    ) -> None:
        super().__init__()
        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.activation = nn.ReLU()
        self.output = nn.Linear(hidden_dim, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.activation(self.hidden(x)))


class MonoSelfPABToddlerClassifier(nn.Module):
    def __init__(self, encoder: MonoSelfPABEncoder, classes: int = 5) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = ToddlerTokenHead(classes=int(classes))

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.head(self.encoder(x, key_padding_mask=key_padding_mask))


def checkpoint_encoder_state(checkpoint: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Extract only official encoder tensors and checkpoint metadata."""

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["state_dict"]
    encoder_state = {
        name: value
        for name, value in state.items()
        if name.startswith(("emb.", "transformer_encoder."))
    }
    metadata = {
        "epoch": int(payload["epoch"]),
        "global_step": int(payload["global_step"]),
        "pytorch_lightning_version": payload.get("pytorch-lightning_version"),
        "hyper_parameters": payload["hyper_parameters"]["args"],
        "encoder_tensors": len(encoder_state),
        "encoder_parameters_including_positional_buffer": int(
            sum(value.numel() for value in encoder_state.values())
        ),
    }
    return encoder_state, metadata


def build_pretrained_encoder(checkpoint: Path) -> tuple[MonoSelfPABEncoder, dict[str, Any]]:
    state, metadata = checkpoint_encoder_state(checkpoint)
    encoder = MonoSelfPABEncoder()
    result = encoder.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(f"Strict encoder load failed: {result}")
    return encoder, metadata
