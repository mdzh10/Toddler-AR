"""Research-oriented deep models used by the toddler HAR benchmark.

The implementations preserve the architectures used in the prior project while
standardising their outputs for the five-class behaviour and binary transient
tasks.  Windowed models return ``[batch, classes]`` logits; dense models return
``[stages, batch, classes, time]`` logits.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    groups = min(channels, maximum)
    while channels % groups:
        groups -= 1
    return groups


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class SamePadConv2d(nn.Module):
    """TensorFlow-style SAME padding for even kernels and strided Conv2d."""

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int],
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.convolution = nn.Conv2d(
            input_channels,
            output_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        output_height = (height + self.stride[0] - 1) // self.stride[0]
        output_width = (width + self.stride[1] - 1) // self.stride[1]
        pad_height = max(
            (output_height - 1) * self.stride[0] + self.kernel_size[0] - height,
            0,
        )
        pad_width = max(
            (output_width - 1) * self.stride[1] + self.kernel_size[1] - width,
            0,
        )
        x = F.pad(
            x,
            (
                pad_width // 2,
                pad_width - pad_width // 2,
                pad_height // 2,
                pad_height - pad_height // 2,
            ),
        )
        return self.convolution(x)


class HARResidualBlock2d(nn.Module):
    """Residual feature extractor adapted from Li and Wang (Sensors, 2022)."""

    def __init__(
        self,
        filters: int = 32,
        kernel_size: tuple[int, int] = (2, 2),
        downsample_stride: tuple[int, int] = (2, 2),
    ) -> None:
        super().__init__()
        self.main_1 = SamePadConv2d(
            1, filters, kernel_size, downsample_stride, bias=False
        )
        self.norm_1 = nn.BatchNorm2d(filters)
        self.main_2 = SamePadConv2d(
            filters, filters, kernel_size, (1, 1), bias=False
        )
        self.norm_2 = nn.BatchNorm2d(filters)
        self.shortcut = SamePadConv2d(
            1, filters, kernel_size, downsample_stride, bias=False
        )
        self.shortcut_norm = nn.BatchNorm2d(filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut_norm(self.shortcut(x))
        branch = torch.relu(self.norm_1(self.main_1(x)))
        branch = self.norm_2(self.main_2(branch))
        return torch.relu(branch + residual)


class LiteratureResNetBiLSTM(nn.Module):
    """Accelerometer-only ResNet + BiLSTM window classifier.

    The residual block, 2x2 kernels, 32 filters, 64 BiLSTM units, and 0.5
    dropout follow Li and Wang, *Sensors* 2022, doi:10.3390/s22020635.
    Their multi-IMU input is adapted here to one triaxial accelerometer while
    preserving joint convolution over time and sensor axes.
    """

    def __init__(
        self,
        input_channels: int = 3,
        classes: int = 5,
        residual_filters: int = 32,
        kernel_size: tuple[int, int] = (2, 2),
        downsample_stride: tuple[int, int] = (2, 2),
        lstm_units: int = 64,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if input_channels != 3:
            raise ValueError("The toddler ResNet-BiLSTM expects XYZ acceleration")
        self.input_channels = input_channels
        self.residual = HARResidualBlock2d(
            filters=residual_filters,
            kernel_size=kernel_size,
            downsample_stride=downsample_stride,
        )
        reduced_axis_count = (input_channels + downsample_stride[1] - 1) // downsample_stride[1]
        self.bilstm = nn.LSTM(
            input_size=residual_filters * reduced_axis_count,
            hidden_size=lstm_units,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * lstm_units, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.input_channels:
            raise ValueError(f"Expected [batch,3,time], received {tuple(x.shape)}")
        # Conv2d layout: [batch, map, time, sensor_axis].
        features = self.residual(x.transpose(1, 2).unsqueeze(1))
        sequence = features.permute(0, 2, 1, 3).flatten(start_dim=2)
        _, (hidden, _) = self.bilstm(sequence)
        representation = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(self.dropout(representation))


class ConvPoolBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        pool_stride: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(
                input_channels,
                output_channels,
                kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(output_channels),
            Swish(),
            nn.MaxPool1d(pool_stride, stride=pool_stride),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ResidualBiLSTMLayer(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        output_size = 2 * hidden_size
        self.bilstm = nn.LSTM(
            input_size,
            hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.residual = (
            nn.Linear(input_size, output_size, bias=False)
            if input_size != output_size
            else nn.Identity()
        )
        self.normalisation = nn.LayerNorm(output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recurrent, _ = self.bilstm(x)
        return self.normalisation(self.residual(x) + recurrent)


class TemporalAttention(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.score = nn.Linear(channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = torch.softmax(self.score(x), dim=1)
        return (weight * x).sum(dim=1)


class MultiTaskResBiLSTM(nn.Module):
    """Windowed 1D-CNN, residual BiLSTM, and attention classifier."""

    def __init__(
        self,
        input_channels: int = 3,
        convolution_channels: tuple[int, ...] = (256, 128, 64, 32),
        kernel_size: int = 3,
        pool_stride: int = 2,
        lstm_units: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if not convolution_channels or lstm_layers < 1:
            raise ValueError("ResBiLSTM requires convolution and recurrent layers")
        blocks: list[nn.Module] = []
        in_channels = input_channels
        for out_channels in convolution_channels:
            blocks.append(
                ConvPoolBlock(
                    in_channels,
                    out_channels,
                    kernel_size,
                    pool_stride,
                    dropout,
                )
            )
            in_channels = out_channels
        self.convolution = nn.Sequential(*blocks)
        recurrent: list[nn.Module] = []
        recurrent_input = convolution_channels[-1]
        for _ in range(lstm_layers):
            recurrent.append(ResidualBiLSTMLayer(recurrent_input, lstm_units))
            recurrent_input = 2 * lstm_units
        self.recurrent = nn.ModuleList(recurrent)
        self.attention = TemporalAttention(2 * lstm_units)
        self.dropout = nn.Dropout(dropout)
        self.behaviour_head = nn.Linear(2 * lstm_units, 5)
        self.transient_head = nn.Linear(2 * lstm_units, 2)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3 or x.shape[1] != 3:
            raise ValueError(f"Expected [batch,3,time], received {tuple(x.shape)}")
        x = self.convolution(x).transpose(1, 2)
        for layer in self.recurrent:
            x = layer(x)
        representation = self.dropout(self.attention(x))
        return {
            "behaviour": self.behaviour_head(representation),
            "transient": self.transient_head(representation),
        }


class ConvGroupNormReLU(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        dropout: float,
        groups: int,
    ) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(
                input_channels,
                output_channels,
                kernel_size,
                padding=kernel_size // 2,
                bias=False,
            ),
            nn.GroupNorm(_group_count(output_channels, groups), output_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class DualDilatedLayer(nn.Module):
    """MS-TCN++ dual-dilation prediction-generation layer."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        layer_index: int,
        layer_count: int,
        groups: int,
        dropout: float,
    ) -> None:
        super().__init__()
        small = 2**layer_index
        large = 2 ** (layer_count - 1 - layer_index)
        self.small = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            dilation=small,
            padding=(kernel_size - 1) * small // 2,
            bias=False,
        )
        self.large = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            dilation=large,
            padding=(kernel_size - 1) * large // 2,
            bias=False,
        )
        self.fusion = nn.Conv1d(2 * channels, channels, 1, bias=False)
        self.normalisation = nn.GroupNorm(_group_count(channels, groups), channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch = torch.cat((self.small(x), self.large(x)), dim=1)
        branch = self.dropout(torch.relu(self.normalisation(self.fusion(branch))))
        return x + branch


class DilatedResidualLayer(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        groups: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.convolution = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            dilation=dilation,
            padding=(kernel_size - 1) * dilation // 2,
            bias=False,
        )
        self.normalisation = nn.GroupNorm(_group_count(channels, groups), channels)
        self.projection = nn.Conv1d(channels, channels, 1, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch = torch.relu(self.normalisation(self.convolution(x)))
        return x + self.dropout(self.projection(branch))


class PredictionGeneration(nn.Module):
    def __init__(
        self,
        channels: int,
        layers: int,
        kernel_size: int,
        groups: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            DualDilatedLayer(
                channels,
                kernel_size,
                index,
                layers,
                groups,
                dropout,
            )
            for index in range(layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class RefinementStage(nn.Module):
    def __init__(
        self,
        classes: int,
        channels: int,
        layers: int,
        kernel_size: int,
        groups: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(classes, channels, 1, bias=False)
        self.layers = nn.ModuleList(
            DilatedResidualLayer(
                channels,
                kernel_size,
                2**index,
                groups,
                dropout,
            )
            for index in range(layers)
        )
        self.output = nn.Conv1d(channels, classes, 1)

    def forward(self, probability: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(probability)
        for layer in self.layers:
            x = layer(x)
        return self.output(x)


class MultiTaskMSTCNPP(nn.Module):
    """Raw-signal MS-TCN++ with shared generation and task refinements."""

    def __init__(
        self,
        input_channels: int = 3,
        channels: int = 64,
        layers: int = 8,
        stages: int = 4,
        stem_kernel_size: int = 15,
        kernel_size: int = 3,
        groups: int = 8,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if layers < 1 or stages < 1:
            raise ValueError("MS-TCN++ needs at least one layer and stage")
        self.stem = ConvGroupNormReLU(
            input_channels,
            channels,
            stem_kernel_size,
            dropout,
            groups,
        )
        self.generation = PredictionGeneration(
            channels,
            layers,
            kernel_size,
            groups,
            dropout,
        )
        self.behaviour_initial = nn.Conv1d(channels, 5, 1)
        self.transient_initial = nn.Conv1d(channels, 2, 1)
        self.behaviour_refinement = nn.ModuleList(
            RefinementStage(5, channels, layers, kernel_size, groups, dropout)
            for _ in range(stages - 1)
        )
        self.transient_refinement = nn.ModuleList(
            RefinementStage(2, channels, layers, kernel_size, groups, dropout)
            for _ in range(stages - 1)
        )

    @staticmethod
    def _refine(logits: torch.Tensor, stages: nn.ModuleList) -> torch.Tensor:
        output = [logits]
        for stage in stages:
            logits = stage(torch.softmax(logits, dim=1))
            output.append(logits)
        return torch.stack(output)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3 or x.shape[1] != 3:
            raise ValueError(f"Expected [batch,3,time], received {tuple(x.shape)}")
        features = self.generation(self.stem(x))
        return {
            "behaviour": self._refine(
                self.behaviour_initial(features), self.behaviour_refinement
            ),
            "transient": self._refine(
                self.transient_initial(features), self.transient_refinement
            ),
        }


class _CanonicalDualDilatedLayer(nn.Module):
    """Published MS-TCN++ dual-dilation residual layer."""

    def __init__(
        self,
        channels: int,
        forward_dilation: int,
        backward_dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.forward_convolution = nn.Conv1d(
            channels,
            channels,
            3,
            dilation=forward_dilation,
            padding=forward_dilation,
        )
        self.backward_convolution = nn.Conv1d(
            channels,
            channels,
            3,
            dilation=backward_dilation,
            padding=backward_dilation,
        )
        self.fusion = nn.Conv1d(2 * channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch = torch.cat(
            (self.forward_convolution(x), self.backward_convolution(x)), dim=1
        )
        return x + self.dropout(torch.relu(self.fusion(branch)))


class _CanonicalDilatedResidualLayer(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.dilated = nn.Conv1d(
            channels, channels, 3, dilation=dilation, padding=dilation
        )
        self.projection = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.projection(torch.relu(self.dilated(x))))


class _CanonicalRefinementStage(nn.Module):
    def __init__(
        self,
        classes: int,
        channels: int,
        layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Conv1d(classes, channels, 1)
        self.layers = nn.ModuleList(
            _CanonicalDilatedResidualLayer(channels, 2**index, dropout)
            for index in range(layers)
        )
        self.output = nn.Conv1d(channels, classes, 1)

    def forward(self, probability: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(probability)
        for layer in self.layers:
            x = layer(x)
        return self.output(x)


class BehaviorMSTCNPP(nn.Module):
    """Acausal behavior-only MS-TCN++ scaled to toddler bout durations.

    This follows Li et al.'s prediction-generation/refinement decomposition,
    including dual dilations and probability-only refinement.  Symmetric
    padding makes every interior prediction explicitly non-causal.
    """

    def __init__(
        self,
        input_channels: int = 3,
        channels: int = 64,
        prediction_layers: int = 6,
        refinement_layers: int = 5,
        refinement_stages: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.5,
        classes: int = 5,
    ) -> None:
        super().__init__()
        if input_channels < 1 or classes < 1:
            raise ValueError("Canonical behavior MS-TCN++ requires positive input channels and classes")
        if prediction_layers < 1 or refinement_layers < 1 or refinement_stages < 1:
            raise ValueError("MS-TCN++ needs at least one layer and stage")
        if kernel_size != 3:
            raise ValueError("The canonical MS-TCN++ baseline uses kernel size 3")
        self.input_channels = int(input_channels)
        self.prediction_layers = int(prediction_layers)
        self.refinement_layers = int(refinement_layers)
        self.refinement_stages = int(refinement_stages)
        prediction_radius = sum(
            max(2 ** (prediction_layers - 1 - index), 2**index)
            for index in range(prediction_layers)
        )
        refinement_radius = sum(2**index for index in range(refinement_layers))
        self.temporal_radius = prediction_radius + refinement_stages * refinement_radius
        self.receptive_field = 2 * self.temporal_radius + 1
        self.input_projection = nn.Conv1d(input_channels, channels, 1)
        self.generation = nn.ModuleList(
            _CanonicalDualDilatedLayer(
                channels,
                forward_dilation=2 ** (prediction_layers - 1 - index),
                backward_dilation=2**index,
                dropout=dropout,
            )
            for index in range(prediction_layers)
        )
        self.initial = nn.Conv1d(channels, classes, 1)
        self.refinement = nn.ModuleList(
            _CanonicalRefinementStage(
                classes, channels, refinement_layers, dropout
            )
            for _ in range(refinement_stages)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected [batch,{self.input_channels},time], received {tuple(x.shape)}"
            )
        features = self.input_projection(x)
        for layer in self.generation:
            features = layer(features)
        logits = self.initial(features)
        outputs = [logits]
        for stage in self.refinement:
            logits = stage(torch.softmax(logits, dim=1))
            outputs.append(logits)
        return torch.stack(outputs)


class BehaviorTransientMSTCNPP(nn.Module):
    """Canonical MS-TCN++ with parallel parent and binary transient branches.

    The shared and parent modules intentionally use the same names and
    construction order as :class:`BehaviorMSTCNPP`.  Loading the common keys
    from a behavior-only state therefore gives exact parent-path parity.  Both
    ablation conditions instantiate this complete topology; setting the
    transient loss weight to zero creates the architecture-matched
    BehaviorOnly condition.
    """

    def __init__(
        self,
        input_channels: int = 3,
        channels: int = 64,
        prediction_layers: int = 6,
        refinement_layers: int = 5,
        refinement_stages: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.5,
        classes: int = 5,
    ) -> None:
        super().__init__()
        if input_channels < 1 or classes != 5:
            raise ValueError("Canonical MTL MS-TCN++ requires positive inputs and five parent classes")
        if prediction_layers < 1 or refinement_layers < 1 or refinement_stages < 1:
            raise ValueError("MS-TCN++ needs at least one layer and stage")
        if kernel_size != 3:
            raise ValueError("The canonical MS-TCN++ baseline uses kernel size 3")
        self.input_channels = int(input_channels)
        self.prediction_layers = int(prediction_layers)
        self.refinement_layers = int(refinement_layers)
        self.refinement_stages = int(refinement_stages)
        prediction_radius = sum(
            max(2 ** (prediction_layers - 1 - index), 2**index)
            for index in range(prediction_layers)
        )
        refinement_radius = sum(2**index for index in range(refinement_layers))
        self.temporal_radius = prediction_radius + refinement_stages * refinement_radius
        self.receptive_field = 2 * self.temporal_radius + 1
        self.input_projection = nn.Conv1d(input_channels, channels, 1)
        self.generation = nn.ModuleList(
            _CanonicalDualDilatedLayer(
                channels,
                forward_dilation=2 ** (prediction_layers - 1 - index),
                backward_dilation=2**index,
                dropout=dropout,
            )
            for index in range(prediction_layers)
        )
        self.initial = nn.Conv1d(channels, classes, 1)
        self.refinement = nn.ModuleList(
            _CanonicalRefinementStage(classes, channels, refinement_layers, dropout)
            for _ in range(refinement_stages)
        )
        self.transient_initial = nn.Conv1d(channels, 2, 1)
        self.transient_refinement = nn.ModuleList(
            _CanonicalRefinementStage(2, channels, refinement_layers, dropout)
            for _ in range(refinement_stages)
        )

    @staticmethod
    def _refine(logits: torch.Tensor, stages: nn.ModuleList) -> torch.Tensor:
        outputs = [logits]
        for stage in stages:
            logits = stage(torch.softmax(logits, dim=1))
            outputs.append(logits)
        return torch.stack(outputs)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3 or x.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected [batch,{self.input_channels},time], received {tuple(x.shape)}"
            )
        features = self.input_projection(x)
        for layer in self.generation:
            features = layer(features)
        parent = self._refine(self.initial(features), self.refinement)
        transient = self._refine(
            self.transient_initial(features), self.transient_refinement
        )
        return {"parent": parent, "transient": transient}


class DepthwiseDilatedResidual(nn.Module):
    def __init__(
        self,
        channels: int,
        dilation: int,
        groups: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            3,
            padding=dilation,
            dilation=dilation,
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(channels, channels, 1, bias=False)
        self.normalisation = nn.GroupNorm(_group_count(channels, groups), channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch = self.pointwise(self.depthwise(x))
        branch = self.dropout(torch.relu(self.normalisation(branch)))
        return x + branch


class DepthwiseConv(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int = 3,
        groups: int = 8,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            input_channels,
            input_channels,
            kernel_size,
            padding=kernel_size // 2,
            groups=input_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(input_channels, output_channels, 1, bias=False)
        self.normalisation = nn.GroupNorm(
            _group_count(output_channels, groups), output_channels
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(
            self.normalisation(self.pointwise(self.depthwise(x)))
        )


class UNetEncoder(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, groups: int) -> None:
        super().__init__()
        self.first = DepthwiseConv(input_channels, output_channels, groups=groups)
        self.second = DepthwiseConv(output_channels, output_channels, groups=groups)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.output_channels = output_channels

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.second(self.first(x))
        return self.pool(skip), skip


class UNetDecoder(nn.Module):
    def __init__(self, input_channels: int, output_channels: int, groups: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose1d(
            input_channels,
            output_channels,
            3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False,
        )
        self.normalisation = nn.GroupNorm(
            _group_count(2 * output_channels, groups), 2 * output_channels
        )
        self.first = DepthwiseConv(2 * output_channels, output_channels, groups=groups)
        self.second = DepthwiseConv(output_channels, output_channels, groups=groups)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        if x.shape[-1] != skip.shape[-1]:
            x = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
        x = torch.relu(self.normalisation(torch.cat((x, skip), dim=1)))
        return self.second(self.first(x))


class MultiTaskDSUNet(nn.Module):
    """Depthwise-separable temporal U-Net with two dense output heads."""

    def __init__(
        self,
        input_channels: int = 3,
        base_channels: int = 32,
        depth: int = 3,
        stem_kernel_size: int = 5,
        groups: int = 8,
        dropout: float = 0.25,
        bottleneck_dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(
                input_channels,
                base_channels,
                stem_kernel_size,
                padding=stem_kernel_size // 2,
                bias=False,
            ),
            nn.GroupNorm(_group_count(base_channels, groups), base_channels),
            nn.ReLU(inplace=True),
        )
        encoders: list[UNetEncoder] = []
        channels = base_channels
        for _ in range(depth):
            output_channels = min(2 * channels, 512)
            encoders.append(UNetEncoder(channels, output_channels, groups))
            channels = output_channels
        self.encoders = nn.ModuleList(encoders)
        self.bottleneck = nn.ModuleList(
            DepthwiseDilatedResidual(channels, dilation, groups, dropout)
            for dilation in bottleneck_dilations
        )
        decoders: list[UNetDecoder] = []
        for encoder in reversed(encoders):
            decoders.append(UNetDecoder(channels, encoder.output_channels, groups))
            channels = encoder.output_channels
        self.decoders = nn.ModuleList(decoders)
        self.dropout = nn.Dropout(dropout)
        self.behaviour_head = nn.Conv1d(channels, 5, 1)
        self.transient_head = nn.Conv1d(channels, 2, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.ndim != 3 or x.shape[1] != 3:
            raise ValueError(f"Expected [batch,3,time], received {tuple(x.shape)}")
        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for encoder in self.encoders:
            x, skip = encoder(x)
            skips.append(skip)
        for layer in self.bottleneck:
            x = layer(x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)
        x = self.dropout(x)
        behaviour = self.behaviour_head(x).unsqueeze(0)
        transient = self.transient_head(x).unsqueeze(0)
        return {"behaviour": behaviour, "transient": transient}


class PaperDepthwiseSeparableConv1d(nn.Module):
    """Depthwise/pointwise block from Lee et al. (Applied Sciences, 2025)."""

    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            input_channels,
            input_channels,
            kernel_size=3,
            padding=1,
            groups=input_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(
            input_channels, output_channels, kernel_size=1, bias=False
        )
        self.normalisation = nn.BatchNorm1d(output_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(
            self.normalisation(self.pointwise(self.depthwise(x)))
        )


class PaperDSUNetEncoder(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.first = PaperDepthwiseSeparableConv1d(
            input_channels, output_channels
        )
        self.second = PaperDepthwiseSeparableConv1d(
            output_channels, output_channels
        )
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.second(self.first(x))
        return self.pool(skip), skip


class PaperDSUNetDecoder(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose1d(
            input_channels,
            output_channels,
            kernel_size=3,
            stride=2,
            padding=1,
            output_padding=1,
            bias=False,
        )
        self.upsample_normalisation = nn.BatchNorm1d(output_channels)
        self.upsample_activation = nn.ReLU(inplace=True)
        self.first = PaperDepthwiseSeparableConv1d(
            2 * output_channels, output_channels
        )
        self.second = PaperDepthwiseSeparableConv1d(
            output_channels, output_channels
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.upsample_activation(
            self.upsample_normalisation(self.upsample(x))
        )
        if x.shape[-1] != skip.shape[-1]:
            raise ValueError(
                "Paper DSU-Net requires input lengths divisible by 16; "
                f"decoder={x.shape[-1]}, skip={skip.shape[-1]}"
            )
        return self.second(self.first(torch.cat((x, skip), dim=1)))


class BehaviorPaperDSUNet(nn.Module):
    """Paper-faithful acausal depthwise-separable U-Net for dense HAR.

    This is intentionally behavior-only. It does not include the dilated
    residual bottleneck, GroupNorm, dropout, attention, or transient head from
    the earlier runtime-only ``MultiTaskDSUNet`` implementation.
    """

    def __init__(
        self,
        input_channels: int = 3,
        classes: int = 5,
        base_channels: int = 32,
        depth: int = 4,
        stem_kernel_size: int = 5,
        transpose_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if depth != 4:
            raise ValueError("The canonical paper DSU-Net freezes depth at four")
        if stem_kernel_size != 5 or transpose_kernel_size != 3:
            raise ValueError("Canonical DSU-Net kernel geometry is frozen")
        self.input_channels = int(input_channels)
        self.classes = int(classes)
        self.depth = int(depth)
        self.stem = nn.Sequential(
            nn.Conv1d(
                input_channels,
                base_channels,
                kernel_size=stem_kernel_size,
                padding=stem_kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
        )
        widths = [base_channels * (2**index) for index in range(depth)]
        encoders: list[PaperDSUNetEncoder] = []
        channels = base_channels
        for width in widths:
            encoders.append(PaperDSUNetEncoder(channels, width))
            channels = width
        self.encoders = nn.ModuleList(encoders)
        self.bottleneck = nn.Sequential(
            PaperDepthwiseSeparableConv1d(channels, 2 * channels),
            PaperDepthwiseSeparableConv1d(2 * channels, 2 * channels),
        )
        channels *= 2
        decoders: list[PaperDSUNetDecoder] = []
        for width in reversed(widths):
            decoders.append(PaperDSUNetDecoder(channels, width))
            channels = width
        self.decoders = nn.ModuleList(decoders)
        self.classifier = nn.Conv1d(channels, classes, kernel_size=1)
        self.apply(self._initialise)

        # Exact analytical maximum support for the deepest path of this fixed
        # architecture. Even-sized pooling can make left/right support differ
        # by one sample, hence the conservative ceil radius.
        self.receptive_field = 234
        self.temporal_radius = 117

    @staticmethod
    def _initialise(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv1d, nn.ConvTranspose1d)):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected [batch,{self.input_channels},time], received {tuple(x.shape)}"
            )
        if x.shape[-1] % (2**self.depth):
            raise ValueError("Canonical DSU-Net input length must be divisible by 16")
        x = self.stem(x)
        skips: list[torch.Tensor] = []
        for encoder in self.encoders:
            x, skip = encoder(x)
            skips.append(skip)
        x = self.bottleneck(x)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)
        return self.classifier(x)


@dataclass(frozen=True)
class ModelDescription:
    name: str
    dense: bool
    learning_rate: float
    weight_decay: float
    gradient_clip: float


MODEL_DESCRIPTIONS = {
    "resbilstm": ModelDescription("ResBiLSTM", False, 1e-3, 3e-4, 1.0),
    "mstcnpp": ModelDescription("MS-TCN++", True, 3e-4, 3e-4, 1.0),
    "dsunet": ModelDescription("DSU-Net", True, 3e-4, 5e-4, 1.0),
}


def build_model(name: str) -> nn.Module:
    normalised = name.lower()
    if normalised == "resbilstm":
        return MultiTaskResBiLSTM()
    if normalised == "mstcnpp":
        return MultiTaskMSTCNPP()
    if normalised == "dsunet":
        return MultiTaskDSUNet()
    raise KeyError(f"Unknown deep model: {name}")


def trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
