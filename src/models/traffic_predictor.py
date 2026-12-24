#!/usr/bin/env python3

"""
GRU and Temporal Convolutional Network (TCN) Traffic Arrival Predictors
for AI-Assisted 5G NR PUSCH Configured Grant & DTX/DRX Scheduling.

Provides lightweight, low-latency sequence models suitable for O-RAN
Near-RT RIC xApp inference (< 1 ms per forward pass) to forecast:
  1. Multi-horizon packet arrival probability p_arr(t + 1 ... t + H)
  2. Expected arrival byte volume B_hat(t + 1 ... t + H)
  3. Estimated inter-arrival jitter / burstiness index

Author: Rajib Dash
"""

from __future__ import annotations

from collections import deque
from copy import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class PredictorConfig:
    """Hyperparameters for the traffic arrival forecaster."""

    architecture: str = "gru"  # "gru" or "tcn"
    history_len: int = 32  # Lookback window W in slots
    horizon: int = 8  # Multi-step forecast horizon H in slots
    input_dim: int = 5  # Features per slot
    hidden_dim: int = 32  # Hidden channels / GRU units
    num_layers: int = 2  # Stacked layers / TCN residual blocks
    kernel_size: int = 3  # Causal conv kernel size (for TCN)
    dropout: float = 0.1                   # Dropout probability
    learning_rate: float = 1e-3            # Step size of AdamW
    weight_decay: float = 1e-4             # Regularization of AdamW


# =====================================================================
# 1. Feature Engineering & Online History Buffer
# =====================================================================


class SlotFeatureBuffer:
    """
    Maintains a fixed-length rolling window of per-slot traffic features
    for real-time inference inside the Gymnasium environment or xApp.

    Per-slot feature vector (dim = 5):
      [0] log1p(arrived_bytes) / 10.0         : Normalized arrival volume
      [1] arrival_indicator (0.0 or 1.0)      : Binary arrival event flag
      [2] slots_since_last_arrival / 40.0     : Normalized inter-arrival elapsed time
      [3] buffer_occupancy_bytes / 100000.0   : Normalized RLC queue depth
      [4] sin(2 * pi * (slot % 40) / 40.0)    : Sub-frame/periodicity phase encoding
    """

    def __init__(self, history_len: int = 32, period_ref: int = 40):
        """
        `period_ref` is the reference period in slots of the time features.

        Args:
            history_len: length of the window in slots
            period_ref: reference period of the time features in slots
        """
        self.history_len = history_len
        self.period_ref = max(1, period_ref)
        self._buffer: deque[np.ndarray] = deque(maxlen=history_len)
        self._slots_since_arrival: int = 0
        self.reset()

    def reset(self) -> None:
        """Refill the window with zeros, i.e. an idle past."""
        self._buffer.clear()
        self._slots_since_arrival = 0
        zero_feat = np.zeros(5, dtype=np.float32)
        # Start with a full window, so the model always sees its expected input length.
        for _ in range(self.history_len):
            self._buffer.append(zero_feat.copy())

    def update(
        self,
        slot_idx: int,
        arrived_bytes: int,
        buffer_bytes: int,
    ) -> np.ndarray:
        """
        Push the latest slot observation and return updated (W, 5) window.

        Args:
            slot_idx: index of the slot, for the phase feature
            arrived_bytes: bytes that arrived in the slot
            buffer_bytes: bytes waiting in the queue after the slot
        """
        # Track the time since the last arrival; it is 0 in an arrival slot.
        arrived_flag = 1.0 if arrived_bytes > 0 else 0.0
        if arrived_bytes > 0:
            self._slots_since_arrival = 0
        else:
            self._slots_since_arrival += 1

        feat = np.array(
            [
                # Log scale, because packet sizes span several orders of magnitude.
                np.log1p(float(arrived_bytes)) / 10.0,
                arrived_flag,
                # Cap the open-ended features so that long lulls or queues stay in range.
                min(self._slots_since_arrival / float(self.period_ref), 3.0),
                min(float(buffer_bytes) / 100_000.0, 2.0),
                # Phase within the reference period, which helps with periodic traffic.
                np.sin(2.0 * np.pi * (slot_idx % self.period_ref) / float(self.period_ref)),
            ],
            dtype=np.float32,
        )
        self._buffer.append(feat)
        return self.get_window()

    def get_window(self) -> np.ndarray:
        """Return array of shape (history_len, 5)."""
        return np.stack(list(self._buffer), axis=0)


# =====================================================================
# 2. Neural Network Architectures (GRU & Causal TCN)
# =====================================================================


class GRUTrafficPredictor(nn.Module):
    """
    Lightweight 2-layer GRU sequence model with dual prediction heads:
      - Arrival probability head (logits for H future slots)
      - Expected byte volume head (normalized log-bytes for H future slots)
    """

    def __init__(self, cfg: PredictorConfig):
        """
        Build the GRU encoder and the arrival and size heads.

        Args:
            cfg: architecture and hyperparameters
        """
        super().__init__()
        self.cfg = cfg
        self.gru = nn.GRU(
            input_size=cfg.input_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            batch_first=True,
            # PyTorch applies GRU dropout between layers only and warns if there is just one.
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(cfg.hidden_dim)
        # Both heads read the same encoding and output one value per future slot.
        self.prob_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.horizon),
        )
        self.size_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.horizon),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Tensor of shape (B, W, F)
        Returns:
            arrival_logits: Tensor of shape (B, H)
            norm_log_bytes: Tensor of shape (B, H)
        """
        out, _ = self.gru(x)
        # The last time step summarizes the whole history window.
        h_last = self.norm(out[:, -1, :])
        arrival_logits = self.prob_head(h_last)
        # Softplus keeps the predicted size positive.
        norm_log_bytes = F.softplus(self.size_head(h_last))
        return arrival_logits, norm_log_bytes


class CausalConv1d(nn.Module):
    """1D convolution padded strictly on the left to guarantee zero future leakage."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ):
        """
        Compute the left padding that keeps the output length unchanged.

        Args:
            in_channels: input channels
            out_channels: output channels
            kernel_size: slots covered by the convolution kernel
            dilation: distance in slots between kernel taps
        """
        super().__init__()
        # A causal kernel looks back (kernel_size - 1) * dilation slots.
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Convolve (B, C, W) using only current and past slots.

        Args:
            x: feature windows of shape (batch, slots, features); (batch, channels, slots)
                inside the TCN
        """
        x_padded = F.pad(x, (self.pad, 0))
        return self.conv(x_padded)


class TCNResidualBlock(nn.Module):
    """Dilated causal residual block with weight-normalized convolutions."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ):
        """
        Stack two causal convolutions with a matching skip connection.

        Args:
            in_channels: input channels
            out_channels: output channels
            kernel_size: slots covered by the convolution kernel
            dilation: distance in slots between kernel taps
            dropout: dropout probability
        """
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.drop2 = nn.Dropout(dropout)

        # A 1x1 convolution matches the channel count so that input and output can be added.
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return the activated sum of the skip and convolution paths.

        Args:
            x: feature windows of shape (batch, slots, features); (batch, channels, slots)
                inside the TCN
        """
        residual = self.downsample(x)
        out = self.drop1(F.gelu(self.norm1(self.conv1(x))))
        out = self.drop2(F.gelu(self.norm2(self.conv2(out))))
        return F.gelu(out + residual)


class TCNTrafficPredictor(nn.Module):
    """
    Dilated Causal Temporal Convolutional Network (TCN) for parallelizable,
    deterministic-latency uplink packet arrival forecasting.
    """

    def __init__(self, cfg: PredictorConfig):
        """
        Stack residual blocks whose dilation doubles per layer.

        Args:
            cfg: architecture and hyperparameters
        """
        super().__init__()
        self.cfg = cfg
        layers: List[nn.Module] = []
        in_ch = cfg.input_dim
        for i in range(cfg.num_layers):
            # Doubling the dilation grows the receptive field exponentially with depth.
            dilation = 2 ** i
            layers.append(
                TCNResidualBlock(
                    in_channels=in_ch,
                    out_channels=cfg.hidden_dim,
                    kernel_size=cfg.kernel_size,
                    dilation=dilation,
                    dropout=cfg.dropout,
                )
            )
            # Only the first block sees the raw feature dimension.
            in_ch = cfg.hidden_dim

        self.network = nn.Sequential(*layers)
        self.prob_head = nn.Linear(cfg.hidden_dim, cfg.horizon)
        self.size_head = nn.Linear(cfg.hidden_dim, cfg.horizon)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Tensor of shape (B, W, F)
        Returns:
            arrival_logits: Tensor of shape (B, H)
            norm_log_bytes: Tensor of shape (B, H)
        """
        # Transpose to (B, F, W) for Conv1d
        z = x.transpose(1, 2)
        z = self.network(z)
        # Causal: the last position has seen the whole window but no future slot.
        z_last = z[:, :, -1]
        arrival_logits = self.prob_head(z_last)
        norm_log_bytes = F.softplus(self.size_head(z_last))
        return arrival_logits, norm_log_bytes


def build_predictor(cfg: PredictorConfig) -> nn.Module:
    """
    Factory returning either GRUTrafficPredictor or TCNTrafficPredictor.

    Args:
        cfg: architecture and hyperparameters
    """
    arch = cfg.architecture.lower().strip()
    if arch == "gru":
        return GRUTrafficPredictor(cfg)
    if arch == "tcn":
        return TCNTrafficPredictor(cfg)
    raise ValueError(f"Unsupported predictor architecture: {cfg.architecture}")


# =====================================================================
# 3. Training & Real-Time Inference Wrapper
# =====================================================================


class TrafficForecasterService:
    """
    End-to-end trainer and inference wrapper that converts raw slot arrival
    traces into supervised windows, trains the GRU/TCN model, and outputs
    compact feature summaries for the DRL scheduler observation vector.
    """

    def __init__(self, cfg: Optional[PredictorConfig] = None, device: str = "cpu"):
        """
        Build the model, its optimizer and an empty online history.

        Args:
            cfg: architecture and hyperparameters; None = the defaults
            device: PyTorch device, e.g. "cpu"
        """
        self.cfg = cfg or PredictorConfig()
        self.device = torch.device(device)
        self.model = build_predictor(self.cfg).to(self.device)
        # AdamW decouples the weight decay from the adaptive gradient step.
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
        )
        self.reset_buffer()

    # ------------------------------------------------------------------
    # Online history (one service instance per environment)
    # ------------------------------------------------------------------

    def reset_buffer(self) -> None:
        """Clear the online slot history at the start of an episode."""
        self._history = SlotFeatureBuffer(history_len=self.cfg.history_len)
        self._slot_idx = 0

    def observe_slot(self, arrived_bytes: float, buffer_bytes: float) -> None:
        """
        Append one simulated slot to the online history.

        Args:
            arrived_bytes: bytes that arrived in the slot
            buffer_bytes: bytes waiting in the queue after the slot
        """
        self._history.update(self._slot_idx, int(arrived_bytes), int(buffer_bytes))
        self._slot_idx += 1

    def spawn(self) -> "TrafficForecasterService":
        """Return a service sharing this model but owning an independent slot history."""
        # A shallow copy shares the model weights; reset_buffer() creates a separate history.
        clone = copy(self)
        clone.reset_buffer()
        return clone

    def build_dataset_from_trace(
        self,
        arrived_bytes_trace: np.ndarray,
        buffer_bytes_trace: Optional[np.ndarray] = None,
        period_ref: int = 40,
    ) -> TensorDataset:
        """
        Construct sliding-window (X, Y_prob, Y_size) tensors from a 1D slot trace.

        Args:
            arrived_bytes_trace: arrived bytes per slot
            buffer_bytes_trace: queued bytes per slot; None = always empty
            period_ref: reference period of the time features in slots
        """
        num_slots = len(arrived_bytes_trace)
        if buffer_bytes_trace is None:
            buffer_bytes_trace = np.zeros_like(arrived_bytes_trace)

        # Use the online feature code, so that training and inference see the same features.
        buf = SlotFeatureBuffer(history_len=self.cfg.history_len, period_ref=period_ref)
        features_all = np.zeros((num_slots, self.cfg.input_dim), dtype=np.float32)

        for t in range(num_slots):
            win = buf.update(
                slot_idx=t,
                arrived_bytes=int(arrived_bytes_trace[t]),
                buffer_bytes=int(buffer_bytes_trace[t]),
            )
            features_all[t] = win[-1]

        # Slide a window over the trace: W past slots in, H future slots out.
        W = self.cfg.history_len
        H = self.cfg.horizon
        X_list, Y_prob_list, Y_size_list = [], [], []

        for t in range(W, num_slots - H):
            # Inputs end at slot t-1 and targets start at slot t: no future leakage.
            X_list.append(features_all[t - W : t])
            future_bytes = arrived_bytes_trace[t : t + H].astype(np.float32)
            Y_prob_list.append((future_bytes > 0).astype(np.float32))
            Y_size_list.append(np.log1p(future_bytes) / 10.0)

        X_tensor = torch.tensor(np.array(X_list), dtype=torch.float32)
        Y_prob_tensor = torch.tensor(np.array(Y_prob_list), dtype=torch.float32)
        Y_size_tensor = torch.tensor(np.array(Y_size_list), dtype=torch.float32)
        return TensorDataset(X_tensor, Y_prob_tensor, Y_size_tensor)

    def train(
        self,
        dataset: TensorDataset,
        epochs: int = 15,
        batch_size: int = 128,
        pos_weight: float = 1.0,
    ) -> Dict[str, List[float]]:
        """
        Train the predictor using BCE loss for packet arrivals and Smooth L1 loss
        for arrival byte volume.

        A `pos_weight` above 1 emphasizes the sparse arrival slots but inflates the
        predicted probabilities, and with them the expected byte volume.

        Args:
            dataset: output of build_dataset_from_trace()
            epochs: passes over the dataset
            batch_size: windows per gradient step
            pos_weight: weight of slots with an arrival
        """
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        bce_loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([pos_weight], device=self.device)
        )
        size_loss_fn = nn.SmoothL1Loss()

        history: Dict[str, List[float]] = {"total_loss": [], "prob_loss": [], "size_loss": []}
        self.model.train()

        for _ in range(epochs):
            ep_total, ep_prob, ep_size, batches = 0.0, 0.0, 0.0, 0
            for x_b, y_prob_b, y_size_b in loader:
                x_b = x_b.to(self.device)
                y_prob_b = y_prob_b.to(self.device)
                y_size_b = y_size_b.to(self.device)

                # Forward pass: arrival logits and normalized log sizes
                self.optimizer.zero_grad()
                logits, pred_size = self.model(x_b)

                loss_prob = bce_loss_fn(logits, y_prob_b)
                # Compute size regression loss primarily on slots with arrivals
                mask = (y_prob_b > 0.5).float()
                if mask.sum() > 0:
                    loss_size = size_loss_fn(pred_size * mask, y_size_b * mask)
                else:
                    loss_size = size_loss_fn(pred_size, y_size_b)

                # The arrival probability matters most, so the size loss gets half the weight.
                loss = loss_prob + 0.5 * loss_size
                loss.backward()
                # Gradient clipping keeps the recurrent model stable.
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                ep_total += float(loss.item())
                ep_prob += float(loss_prob.item())
                ep_size += float(loss_size.item())
                batches += 1

            # Average the losses over the batches of this epoch.
            denom = max(1, batches)
            history["total_loss"].append(ep_total / denom)
            history["prob_loss"].append(ep_prob / denom)
            history["size_loss"].append(ep_size / denom)

        return history

    @torch.no_grad()
    def predict_next(self, window: Optional[np.ndarray] = None) -> Dict[str, np.ndarray | float]:
        """
        Run single-sample inference from a (W, 5) feature window, by default the
        online history collected through `observe_slot`.

        Returns:
            - arrival_probs: (H,) probability of packet arrival per future slot
            - expected_bytes: (H,) predicted arrival bytes per future slot
            - next_slot_prob: float, p_arr(t + 1)
            - horizon_peak_prob: float, max_{k=1..H} p_arr(t + k)
            - expected_horizon_bytes: float, sum_{k=1..H} E[bytes(t + k)]
        """
        if window is None:
            window = self._history.get_window()
        # Evaluation mode disables dropout and uses the stored batch statistics.
        self.model.eval()
        x = torch.tensor(window[None, :, :], dtype=torch.float32, device=self.device)
        logits, norm_log_bytes = self.model(x)

        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        # Undo the log1p / 10 scaling of the training targets; the clip avoids an overflow.
        raw_bytes = np.expm1(np.clip(norm_log_bytes.squeeze(0).cpu().numpy() * 10.0, 0.0, 15.0))
        # Expected volume = P(arrival) x size given an arrival.
        expected_bytes = probs * raw_bytes

        return {
            "arrival_probs": probs,
            "expected_bytes": expected_bytes,
            "next_slot_prob": float(probs[0]),
            "horizon_peak_prob": float(np.max(probs)),
            "expected_horizon_bytes": float(np.sum(expected_bytes)),
        }

    def save(self, path: str) -> None:
        """
        Save the configuration and weights.

        Args:
            path: checkpoint file to write
        """
        torch.save({"cfg": self.cfg, "state_dict": self.model.state_dict()}, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "TrafficForecasterService":
        """
        Load a checkpoint written by `save`. It is unpickled, so only load trusted files.

        Args:
            path: checkpoint file to read
            device: PyTorch device, e.g. "cpu"
        """
        ckpt = torch.load(path, map_location=device, weights_only=False)
        service = cls(cfg=ckpt["cfg"], device=device)
        service.model.load_state_dict(ckpt["state_dict"])
        service.model.eval()
        return service


if __name__ == "__main__":
    # Quick standalone sanity check on synthetic periodic-jittered arrivals
    rng = np.random.default_rng(42)
    sim_slots = 4000
    trace = np.zeros(sim_slots, dtype=np.int32)
    for base in range(20, sim_slots - 10, 40):
        jitter = int(np.clip(rng.normal(0, 2.0), -4, 4))
        trace[base + jitter] = int(rng.integers(12_000, 28_000))

    for arch_name in ("gru", "tcn"):
        config = PredictorConfig(architecture=arch_name, history_len=32, horizon=8)
        svc = TrafficForecasterService(config)
        ds = svc.build_dataset_from_trace(trace, period_ref=40)
        hist = svc.train(ds, epochs=5, batch_size=64)
        sample_win, _, _ = ds[100]
        pred = svc.predict_next(sample_win.numpy())
        print(
            f"[{arch_name.upper()}] Final Loss: {hist['total_loss'][-1]:.4f} | "
            f"Peak Horizon Prob: {pred['horizon_peak_prob']:.3f} | "
            f"Expected Horizon Bytes: {pred['expected_horizon_bytes']:.1f}"
        )
