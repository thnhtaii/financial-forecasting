"""Các kiến trúc mạng học sâu dự báo chuỗi thời gian bằng PyTorch: LSTM, GRU, TCN."""

import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    """Mạng LSTM nhiều tầng cho dự báo chuỗi thời gian."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class GRUForecaster(nn.Module):
    """Mạng GRU nhiều tầng cho dự báo chuỗi thời gian."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :]).squeeze(-1)


class _TemporalBlock(nn.Module):
    """Khối tích chập nhân quả (Causal Dilated Conv1D) với kết nối tắt cho TCN."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.padding = padding

        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding=padding, dilation=dilation
        )
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, padding=padding, dilation=dilation
        )
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )
        self.final_relu = nn.ReLU()

    def _chomp(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, : -self.padding] if self.padding > 0 else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.drop1(self.relu1(self._chomp(self.conv1(x))))
        out = self.drop2(self.relu2(self._chomp(self.conv2(out))))
        res = x if self.downsample is None else self.downsample(x)
        return self.final_relu(out + res)


class TCNForecaster(nn.Module):
    """Mạng Temporal Convolutional Network (TCN) cho chuỗi thời gian."""

    def __init__(
        self,
        input_size: int,
        num_channels=(32, 64),
        kernel_size: int = 3,
        dropout: float = 0.2,
        output_size: int = 1,
    ):
        super().__init__()
        layers = []
        in_ch = input_size
        for idx, out_ch in enumerate(num_channels):
            dilation = 2**idx
            layers.append(
                _TemporalBlock(in_ch, out_ch, kernel_size, dilation, dropout)
            )
            in_ch = out_ch
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(in_ch, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Chuyển (batch, seq_len, features) -> (batch, features, seq_len)
        x_t = x.transpose(1, 2)
        out = self.network(x_t)
        return self.head(out[:, :, -1]).squeeze(-1)

