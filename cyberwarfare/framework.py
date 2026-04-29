from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from pandas.api.types import is_object_dtype, is_string_dtype, is_categorical_dtype, is_bool_dtype
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class ThreatModel:
    objective: str = "evasion_false_negative"
    knowledge: str = "gray_box"
    capability: str = "network_realistic"
    can_modify_features: list[str] = field(default_factory=list)
    preserve_features: list[str] = field(default_factory=list)
    max_perturbation: float = 0.2
    enforce_plausibility: bool = True
    preserve_functionality: bool = True
    temporal_only: bool = False


@dataclass
class ExperimentConfig:
    experiment_name: str
    seed: int
    output_dir: str
    dataset: dict[str, Any]
    preprocessing: dict[str, Any]
    models: list[dict[str, Any]]
    attacks: list[dict[str, Any]]
    robustness: dict[str, Any]
    logging: dict[str, Any]
    analysis: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def load(path: str | Path) -> "ExperimentConfig":
        with open(path, "r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle)
        return ExperimentConfig(**payload)


class DataPipeline:
    def __init__(self, dataset_cfg: dict[str, Any], preprocessing_cfg: dict[str, Any], seed: int):
        self.dataset_cfg = dataset_cfg
        self.preprocessing_cfg = preprocessing_cfg
        self.seed = seed
        self.scaler = StandardScaler()
        self.feature_names: list[str] = []
        self.predefined_split: np.ndarray | None = None

    def load(self) -> pd.DataFrame:
        kind = self.dataset_cfg.get("kind", "synthetic_temporal")
        if kind == "synthetic_temporal":
            return self._make_synthetic()
        if kind == "csv_flow":
            return self._load_csv()
        if kind == "cicids2017":
            return self._load_cicids2017()
        if kind == "cicids2018":
            return self._load_cicids2018()
        if kind == "unsw_nb15":
            return self._load_unsw_nb15()
        if kind == "ton_iot":
            return self._load_ton_iot()
        if kind == "nab":
            return self._load_nab()
        raise ValueError(f"Unsupported dataset kind: {kind}")

    def _limit_rows(self, frame: pd.DataFrame) -> pd.DataFrame:
        max_rows = self.dataset_cfg.get("max_rows")
        if not max_rows or len(frame) <= int(max_rows):
            return frame.reset_index(drop=True)
        if "label" in frame.columns:
            grouped = []
            ratio = max_rows / len(frame)
            for _, chunk in frame.groupby("label", dropna=False):
                take = max(1, int(round(len(chunk) * ratio)))
                grouped.append(chunk.sample(n=min(len(chunk), take), random_state=self.seed))
            frame = pd.concat(grouped, ignore_index=True)
            if len(frame) > int(max_rows):
                frame = frame.sample(n=int(max_rows), random_state=self.seed)
            return frame.reset_index(drop=True)
        return frame.sample(n=int(max_rows), random_state=self.seed).reset_index(drop=True)

    def _load_cicids2017(self) -> pd.DataFrame:
        directory = Path(self.dataset_cfg["path"])
        files = sorted(directory.glob("*.csv"))
        frames = [pd.read_csv(path, low_memory=False) for path in files]
        frame = pd.concat(frames, ignore_index=True)
        frame.columns = [col.strip().replace(" ", "_") for col in frame.columns]
        frame["label"] = (frame["Label"].astype(str).str.upper() != "BENIGN").astype(int)
        frame = frame.drop(columns=["Label"], errors="ignore")
        return self._limit_rows(frame)

    def _load_cicids2018(self) -> pd.DataFrame:
        frame = pd.read_csv(self.dataset_cfg["path"], low_memory=False)
        frame.columns = [col.strip() for col in frame.columns]
        frame["label"] = (frame["label"].astype(str).str.lower() != "benign").astype(int)
        return self._limit_rows(frame)

    def _load_unsw_nb15(self) -> pd.DataFrame:
        frame = pd.read_csv(self.dataset_cfg["path"], low_memory=False)
        frame["_predefined_split"] = frame["split"].map({"train": 0, "test": 1}).astype(int)
        return self._limit_rows(frame)

    def _load_ton_iot(self) -> pd.DataFrame:
        frame = pd.read_csv(self.dataset_cfg["path"], low_memory=False)
        frame["label"] = frame["label"].astype(int)
        return self._limit_rows(frame)

    def _load_nab(self) -> pd.DataFrame:
        data_root = Path(self.dataset_cfg["path"])
        labels_path = Path(self.dataset_cfg["labels_path"])
        labels = json.loads(labels_path.read_text())
        files = sorted(data_root.rglob("*.csv"))
        if self.dataset_cfg.get("max_files"):
            files = files[: int(self.dataset_cfg["max_files"])]
        frames = []
        for file_path in files:
            rel = str(file_path.relative_to(data_root))
            frame = pd.read_csv(file_path)
            if "timestamp" not in frame.columns or "value" not in frame.columns:
                continue
            frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
            frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            frame["series_id"] = rel
            frame["label"] = 0
            for start, end in labels.get(rel, []):
                start_ts = pd.Timestamp(start)
                end_ts = pd.Timestamp(end)
                frame.loc[(frame["timestamp"] >= start_ts) & (frame["timestamp"] <= end_ts), "label"] = 1
            frame = self._build_nab_features(frame)
            frames.append(frame)
        merged = pd.concat(frames, ignore_index=True)
        return self._limit_rows(merged)

    def _build_nab_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        value = frame["value"].astype(float)
        frame["value_diff"] = value.diff().fillna(0.0)
        for window in (3, 6, 12):
            frame[f"rolling_mean_{window}"] = value.rolling(window, min_periods=1).mean()
            frame[f"rolling_std_{window}"] = value.rolling(window, min_periods=1).std().fillna(0.0)
            frame[f"rolling_min_{window}"] = value.rolling(window, min_periods=1).min()
            frame[f"rolling_max_{window}"] = value.rolling(window, min_periods=1).max()
        return frame.drop(columns=["timestamp"])

    def _load_csv(self) -> pd.DataFrame:
        path = self.dataset_cfg["path"]
        mapping = self.dataset_cfg.get("column_mapping", {})
        frame = pd.read_csv(path)
        frame = frame.rename(columns=mapping)
        required = [
            "timestamp",
            "src_host",
            "dst_host",
            "bytes",
            "packets",
            "duration",
            "inter_arrival",
            "label",
        ]
        missing = [col for col in required if col not in frame.columns]
        if missing:
            raise ValueError(f"Missing required columns for csv_flow dataset: {missing}")
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        return frame

    def _make_synthetic(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        samples = int(self.dataset_cfg.get("samples", 5000))
        attack_ratio = float(self.dataset_cfg.get("attack_ratio", 0.22))
        base_time = pd.Timestamp(self.dataset_cfg.get("start_time", "2025-01-01"))
        timestamps = pd.date_range(base_time, periods=samples, freq=self.dataset_cfg.get("base_freq", "1s"))
        is_attack = rng.random(samples) < attack_ratio
        src_hosts = rng.choice([f"host_{idx}" for idx in range(1, 11)], size=samples)
        dst_hosts = rng.choice([f"svc_{idx}" for idx in range(1, 7)], size=samples)

        hours = timestamps.hour.to_numpy()
        circadian = 1.0 + 0.3 * np.sin(2 * np.pi * hours / 24.0)
        benign_bytes = rng.normal(750, 120, samples) * circadian
        benign_packets = rng.normal(18, 4, samples) * circadian
        benign_duration = rng.normal(1.2, 0.35, samples)
        benign_iat = rng.normal(0.20, 0.05, samples)

        attack_bytes = benign_bytes + rng.normal(500, 150, samples)
        attack_packets = benign_packets + rng.normal(25, 6, samples)
        attack_duration = benign_duration + rng.normal(0.8, 0.25, samples)
        attack_iat = np.clip(benign_iat - rng.normal(0.08, 0.02, samples), 0.01, None)

        frame = pd.DataFrame(
            {
                "timestamp": timestamps,
                "src_host": src_hosts,
                "dst_host": dst_hosts,
                "bytes": np.where(is_attack, attack_bytes, benign_bytes).clip(min=32),
                "packets": np.where(is_attack, attack_packets, benign_packets).clip(min=1),
                "duration": np.where(is_attack, attack_duration, benign_duration).clip(min=0.05),
                "inter_arrival": np.where(is_attack, attack_iat, benign_iat).clip(min=0.001),
                "label": is_attack.astype(int),
            }
        )
        spike_index = rng.choice(frame.index, size=max(1, samples // 15), replace=False)
        frame.loc[spike_index, "bytes"] *= rng.uniform(1.5, 3.0, len(spike_index))
        frame.loc[spike_index, "packets"] *= rng.uniform(1.2, 2.5, len(spike_index))
        return frame

    def build_features(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        frame = self.load().copy()
        kind = self.dataset_cfg.get("kind", "synthetic_temporal")
        if kind not in {"synthetic_temporal", "csv_flow"}:
            return self._build_tabular_features(frame)
        window = self.preprocessing_cfg.get("window", "30s")
        frame["window_start"] = frame["timestamp"].dt.floor(window)

        grouped = (
            frame.groupby("window_start")
            .apply(self._aggregate_window, include_groups=False)
            .reset_index()
            .sort_values("window_start")
        )
        labels = grouped.pop("label").to_numpy(dtype=int)
        timestamps = grouped.pop("window_start").to_numpy()
        self.feature_names = list(grouped.columns)
        values = grouped.to_numpy(dtype=np.float32)
        values = self.scaler.fit_transform(values).astype(np.float32)
        return values, labels, timestamps, self.feature_names

    def _build_tabular_features(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
        labels = frame["label"].to_numpy(dtype=int)
        timestamps = np.arange(len(frame))
        ignore = set(self.dataset_cfg.get("drop_columns", [])) | {"label"}
        feature_frame = frame.drop(columns=list(ignore), errors="ignore")
        if "_predefined_split" in feature_frame.columns:
            self.predefined_split = feature_frame["_predefined_split"].to_numpy(dtype=int)
            feature_frame = feature_frame.drop(columns=["_predefined_split"], errors="ignore")
        categorical_cols = [
            col
            for col in feature_frame.columns
            if is_object_dtype(feature_frame[col]) or is_string_dtype(feature_frame[col]) or is_categorical_dtype(feature_frame[col]) or is_bool_dtype(feature_frame[col])
        ]
        if categorical_cols:
            top_k = int(self.dataset_cfg.get("categorical_top_k", 12))
            for column in categorical_cols:
                if feature_frame[column].nunique(dropna=False) > top_k:
                    common = set(feature_frame[column].value_counts(dropna=False).head(top_k).index)
                    feature_frame[column] = feature_frame[column].where(feature_frame[column].isin(common), other="__other__")
            feature_frame = pd.get_dummies(feature_frame, columns=categorical_cols, dummy_na=True)
        feature_frame = feature_frame.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        feature_frame = feature_frame.loc[:, feature_frame.nunique(dropna=False) > 1]
        self.feature_names = list(feature_frame.columns)
        values = feature_frame.to_numpy(dtype=np.float32)
        values = self.scaler.fit_transform(values).astype(np.float32)
        return values, labels, timestamps, self.feature_names

    def transform_features(self, frame: np.ndarray) -> np.ndarray:
        return self.scaler.transform(frame).astype(np.float32)

    def build_sequences(self, features: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        seq_len = int(self.preprocessing_cfg.get("sequence_length", 12))
        if len(features) < seq_len:
            raise ValueError(f"sequence_length={seq_len} is larger than the number of windows={len(features)}")
        xs = []
        ys = []
        split_ids = []
        for idx in range(seq_len - 1, len(features)):
            xs.append(features[idx - seq_len + 1 : idx + 1])
            ys.append(int(labels[idx].max()) if isinstance(labels[idx], np.ndarray) else int(labels[idx]))
            if self.predefined_split is not None:
                split_ids.append(int(self.predefined_split[idx]))
        return np.stack(xs), np.asarray(ys, dtype=int), (np.asarray(split_ids, dtype=int) if split_ids else None)

    @staticmethod
    def _aggregate_window(chunk: pd.DataFrame) -> pd.Series:
        chunk = chunk.sort_values("timestamp")
        host_counts = chunk["src_host"].value_counts(normalize=True)
        dst_counts = chunk["dst_host"].value_counts(normalize=True)
        burstiness = float(chunk["bytes"].std(ddof=0) / (chunk["bytes"].mean() + 1e-6))
        attack_fraction = float(chunk["label"].mean())
        entropy = lambda probs: float(-(probs * np.log2(probs + 1e-9)).sum())
        return pd.Series(
            {
                "bytes_mean": float(chunk["bytes"].mean()),
                "bytes_std": float(chunk["bytes"].std(ddof=0)),
                "packets_mean": float(chunk["packets"].mean()),
                "packets_std": float(chunk["packets"].std(ddof=0)),
                "duration_mean": float(chunk["duration"].mean()),
                "duration_std": float(chunk["duration"].std(ddof=0)),
                "inter_arrival_mean": float(chunk["inter_arrival"].mean()),
                "inter_arrival_std": float(chunk["inter_arrival"].std(ddof=0)),
                "burstiness": burstiness,
                "src_host_frequency": float(host_counts.iloc[0]) if len(host_counts) else 0.0,
                "dst_entropy": entropy(dst_counts.to_numpy()) if len(dst_counts) else 0.0,
                "flow_count": float(len(chunk)),
                "attack_fraction": attack_fraction,
                "label": int(attack_fraction >= 0.35),
            }
        )


class BaseDetector:
    name = "base"
    differentiable = False

    def fit(self, x_train: np.ndarray, y_train: np.ndarray | None = None) -> None:
        raise NotImplementedError

    def score(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def predict(self, x: np.ndarray) -> np.ndarray:
        scores = self.score(x)
        return (scores >= self.threshold).astype(int)

    def calibrate_threshold(self, x_ref: np.ndarray, contamination: float = 0.05) -> None:
        scores = self.score(x_ref)
        self.threshold = float(np.quantile(scores, 1.0 - contamination))

    def score_torch(self, x_tensor: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError(f"{self.name} does not implement score_torch")


class IsolationForestDetector(BaseDetector):
    name = "isolation_forest"

    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        self.model = IsolationForest(contamination=contamination, random_state=random_state)
        self.threshold = 0.0

    def fit(self, x_train: np.ndarray, y_train: np.ndarray | None = None) -> None:
        self.model.fit(x_train)
        self.calibrate_threshold(x_train, contamination=float(self.model.contamination))

    def score(self, x: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(x)


class OneClassSVMDetector(BaseDetector):
    name = "one_class_svm"

    def __init__(self, nu: float = 0.05, kernel: str = "rbf", gamma: str = "scale"):
        self.model = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
        self.threshold = 0.0
        self.nu = nu

    def fit(self, x_train: np.ndarray, y_train: np.ndarray | None = None) -> None:
        self.model.fit(x_train)
        self.calibrate_threshold(x_train, contamination=self.nu)

    def score(self, x: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(x)


class TorchDetector(BaseDetector):
    differentiable = True

    def __init__(
        self,
        input_dim: int,
        seq_len: int = 1,
        hidden_dim: int = 64,
        latent_dim: int = 16,
        lr: float = 1e-3,
        epochs: int = 12,
        batch_size: int = 128,
        device: str | None = None,
    ) -> None:
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.threshold = 0.0
        self.model = self.build_model().to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def build_model(self) -> nn.Module:
        raise NotImplementedError

    def compute_loss(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def fit(self, x_train: np.ndarray, y_train: np.ndarray | None = None) -> None:
        self.model.train()
        tensor = torch.tensor(x_train, dtype=torch.float32)
        loader = torch.utils.data.DataLoader(tensor, batch_size=self.batch_size, shuffle=True)
        for _ in range(self.epochs):
            for batch in loader:
                batch = batch.to(self.device)
                loss, _ = self.compute_loss(batch)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.optimizer.step()
        self.calibrate_threshold(x_train, contamination=0.05)

    def score(self, x: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            tensor = torch.tensor(x, dtype=torch.float32, device=self.device)
            scores = self.score_torch(tensor)
        return scores.detach().cpu().numpy()


class FeedForwardAutoencoderNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderDetector(TorchDetector):
    name = "autoencoder"

    def build_model(self) -> nn.Module:
        return FeedForwardAutoencoderNet(self.input_dim, self.hidden_dim, self.latent_dim)

    def compute_loss(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        recon = self.model(batch)
        errors = ((recon - batch) ** 2).mean(dim=1)
        return errors.mean(), errors

    def score_torch(self, x_tensor: torch.Tensor) -> torch.Tensor:
        recon = self.model(x_tensor)
        return ((recon - x_tensor) ** 2).mean(dim=1)


class VAENet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.encoder(x)
        mu = self.mu(hidden)
        logvar = self.logvar(hidden)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return self.decoder(z), mu, logvar


class VariationalAutoencoderDetector(TorchDetector):
    name = "variational_autoencoder"

    def build_model(self) -> nn.Module:
        return VAENet(self.input_dim, self.hidden_dim, self.latent_dim)

    def compute_loss(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        recon, mu, logvar = self.model(batch)
        recon_error = ((recon - batch) ** 2).mean(dim=1)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        total = recon_error + 0.1 * kl
        return total.mean(), total

    def score_torch(self, x_tensor: torch.Tensor) -> torch.Tensor:
        recon, mu, logvar = self.model(x_tensor)
        recon_error = ((recon - x_tensor) ** 2).mean(dim=1)
        kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        return recon_error + 0.1 * kl


class SequenceAutoencoderNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, rnn_cls: type[nn.Module], num_layers: int = 1) -> None:
        super().__init__()
        self.encoder = rnn_cls(input_dim, hidden_dim, batch_first=True, num_layers=num_layers)
        self.decoder = rnn_cls(input_dim, hidden_dim, batch_first=True, num_layers=num_layers)
        self.output = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, hidden = self.encoder(x)
        if isinstance(hidden, tuple):
            hidden_state = hidden[0]
            cell_state = hidden[1]
            decoder_out, _ = self.decoder(torch.zeros_like(x), (hidden_state, cell_state))
        else:
            decoder_out, _ = self.decoder(torch.zeros_like(x), hidden)
        return self.output(decoder_out)


class LSTMAutoencoderDetector(TorchDetector):
    name = "lstm_autoencoder"

    def build_model(self) -> nn.Module:
        return SequenceAutoencoderNet(self.input_dim, self.hidden_dim, nn.LSTM)

    def compute_loss(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if batch.dim() == 2:
            batch = batch.unsqueeze(1)
        recon = self.model(batch)
        errors = ((recon - batch) ** 2).mean(dim=(1, 2))
        return errors.mean(), errors

    def score_torch(self, x_tensor: torch.Tensor) -> torch.Tensor:
        if x_tensor.dim() == 2:
            x_tensor = x_tensor.unsqueeze(1)
        recon = self.model(x_tensor)
        return ((recon - x_tensor) ** 2).mean(dim=(1, 2))


class GRUSequenceDetector(TorchDetector):
    name = "gru_detector"

    def build_model(self) -> nn.Module:
        return SequenceAutoencoderNet(self.input_dim, self.hidden_dim, nn.GRU)

    def compute_loss(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if batch.dim() == 2:
            batch = batch.unsqueeze(1)
        recon = self.model(batch)
        errors = ((recon - batch) ** 2).mean(dim=(1, 2))
        return errors.mean(), errors

    def score_torch(self, x_tensor: torch.Tensor) -> torch.Tensor:
        if x_tensor.dim() == 2:
            x_tensor = x_tensor.unsqueeze(1)
        recon = self.model(x_tensor)
        return ((recon - x_tensor) ** 2).mean(dim=(1, 2))


class TransformerSequenceNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=max(1, min(num_heads, hidden_dim)),
            batch_first=True,
            dim_feedforward=hidden_dim * 2,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.proj(x)
        encoded = self.encoder(hidden)
        return self.out(encoded)


class TransformerSequenceDetector(TorchDetector):
    name = "transformer_encoder"

    def build_model(self) -> nn.Module:
        hidden = self.hidden_dim + (4 - self.hidden_dim % 4) % 4
        self.hidden_dim = max(hidden, 8)
        return TransformerSequenceNet(self.input_dim, self.hidden_dim)

    def compute_loss(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if batch.dim() == 2:
            batch = batch.unsqueeze(1)
        recon = self.model(batch)
        errors = ((recon - batch) ** 2).mean(dim=(1, 2))
        return errors.mean(), errors

    def score_torch(self, x_tensor: torch.Tensor) -> torch.Tensor:
        if x_tensor.dim() == 2:
            x_tensor = x_tensor.unsqueeze(1)
        recon = self.model(x_tensor)
        return ((recon - x_tensor) ** 2).mean(dim=(1, 2))


class AttackBase:
    name = "attack"

    def __init__(self, threat_model: ThreatModel):
        self.threat_model = threat_model

    def generate(self, x: np.ndarray, model: BaseDetector, benign_reference: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _project(self, base: np.ndarray, adv: np.ndarray) -> np.ndarray:
        max_eps = self.threat_model.max_perturbation
        delta = np.clip(adv - base, -max_eps, max_eps)
        if self.threat_model.preserve_features:
            for feature_idx in self.threat_model.preserve_features:
                delta[..., int(feature_idx)] = 0.0
        return base + delta


class FeatureSpaceAttack(AttackBase):
    name = "feature_space"

    def __init__(self, threat_model: ThreatModel, mode: str = "fgsm", epsilon: float = 0.1, steps: int = 7):
        super().__init__(threat_model)
        self.mode = mode
        self.epsilon = epsilon
        self.steps = steps

    def generate(self, x: np.ndarray, model: BaseDetector, benign_reference: np.ndarray) -> np.ndarray:
        if not model.differentiable:
            shift = np.median(benign_reference, axis=0, keepdims=True)
            adv = x + np.clip(shift - x, -self.epsilon, self.epsilon)
            return self._project(x, adv)

        previous_mode = model.model.training
        model.model.train(True)
        tensor = torch.tensor(x, dtype=torch.float32, device=model.device, requires_grad=True)
        try:
            if self.mode == "fgsm":
                scores = model.score_torch(tensor)
                loss = -scores.mean()
                loss.backward()
                adv = tensor.detach() + self.epsilon * tensor.grad.sign()
                return self._project(x, adv.detach().cpu().numpy())

            adv = tensor.detach().clone()
            step_size = self.epsilon / max(self.steps, 1)
            for _ in range(self.steps):
                adv.requires_grad_(True)
                scores = model.score_torch(adv)
                loss = -scores.mean()
                loss.backward()
                adv = adv.detach() + step_size * adv.grad.sign()
                if self.mode == "constrained":
                    benign_mean = torch.tensor(np.mean(benign_reference, axis=0), device=model.device, dtype=torch.float32)
                    adv = 0.6 * adv + 0.4 * benign_mean
                adv = torch.tensor(self._project(x, adv.detach().cpu().numpy()), device=model.device, dtype=torch.float32)
            return adv.detach().cpu().numpy()
        finally:
            model.model.train(previous_mode)


class NoiseInjectionAttack(AttackBase):
    name = "noise_injection"

    def __init__(self, threat_model: ThreatModel, noise_std: float = 0.08, burst_scale: float = 0.15):
        super().__init__(threat_model)
        self.noise_std = noise_std
        self.burst_scale = burst_scale

    def generate(self, x: np.ndarray, model: BaseDetector, benign_reference: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng()
        gaussian = rng.normal(0.0, self.noise_std, size=x.shape)
        jitter = np.roll(x, shift=1, axis=1 if x.ndim == 3 else 0) * 0.05
        bursts = rng.normal(0.0, self.burst_scale, size=x.shape) * (rng.random(x.shape) > 0.8)
        adv = x + gaussian + jitter + bursts
        return self._project(x, adv)


class MimicryAttack(AttackBase):
    name = "mimicry"

    def __init__(self, threat_model: ThreatModel, alpha: float = 0.65, gmm_components: int = 2, reg_covar: float = 1e-4, max_reference: int = 20000):
        super().__init__(threat_model)
        self.alpha = alpha
        self.gmm_components = gmm_components
        self.reg_covar = reg_covar
        self.max_reference = max_reference

    def generate(self, x: np.ndarray, model: BaseDetector, benign_reference: np.ndarray) -> np.ndarray:
        flat_x = x.reshape(len(x), -1)
        flat_ref = benign_reference.reshape(len(benign_reference), -1)
        if len(flat_ref) > self.max_reference:
            sample_ids = np.linspace(0, len(flat_ref) - 1, self.max_reference, dtype=int)
            flat_ref = flat_ref[sample_ids]
        components = min(self.gmm_components, len(flat_ref))
        try:
            gmm = GaussianMixture(
                n_components=max(1, components),
                covariance_type="diag",
                reg_covar=self.reg_covar,
                random_state=7,
            )
            gmm.fit(flat_ref.astype(np.float64))
            means = gmm.means_
            assignments = gmm.predict(flat_x.astype(np.float64))
            target = means[assignments]
        except Exception:
            target = np.repeat(flat_ref.mean(axis=0, keepdims=True), repeats=len(flat_x), axis=0)
        adv = flat_x * (1.0 - self.alpha) + target * self.alpha
        adv = adv.reshape(x.shape)
        return self._project(x, adv)


class BlackBoxAttack(AttackBase):
    name = "black_box"

    def __init__(self, threat_model: ThreatModel, strategy: str = "evolutionary", queries: int = 25, step_scale: float = 0.08):
        super().__init__(threat_model)
        self.strategy = strategy
        self.queries = queries
        self.step_scale = step_scale

    def generate(self, x: np.ndarray, model: BaseDetector, benign_reference: np.ndarray) -> np.ndarray:
        flat_ref = benign_reference.reshape(len(benign_reference), -1)
        center = flat_ref.mean(axis=0)
        flat_x = x.reshape(len(x), -1)
        current = flat_x.copy()
        current_scores = model.score(current.reshape(x.shape))
        for _ in range(self.queries):
            if self.strategy == "bayesian":
                proposal = 0.7 * current + 0.3 * center + np.random.normal(0.0, self.step_scale, current.shape)
            else:
                proposal = current + np.random.normal(0.0, self.step_scale, current.shape) + 0.15 * (center - current)
            proposal = self._project(flat_x.reshape(x.shape), proposal.reshape(x.shape)).reshape(flat_x.shape)
            proposal_scores = model.score(proposal.reshape(x.shape))
            improved = proposal_scores < current_scores
            current[improved] = proposal[improved]
            current_scores[improved] = proposal_scores[improved]
        return current.reshape(x.shape)


class TemporalSmoother:
    def __init__(self, strength: float = 0.2):
        self.strength = strength

    def apply(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 2:
            out = x.copy()
            for idx in range(1, len(out)):
                out[idx] = (1 - self.strength) * out[idx] + self.strength * out[idx - 1]
            return out
        out = x.copy()
        for idx in range(1, out.shape[1]):
            out[:, idx, :] = (1 - self.strength) * out[:, idx, :] + self.strength * out[:, idx - 1, :]
        return out


class FeatureHardener:
    def __init__(self, drop_indices: list[int] | None = None):
        self.drop_indices = sorted(drop_indices or [])

    def fit_transform(self, x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.drop_indices:
            return x_train, x_test
        keep = [idx for idx in range(x_train.shape[-1]) if idx not in self.drop_indices]
        if x_train.ndim == 2:
            return x_train[:, keep], x_test[:, keep]
        return x_train[:, :, keep], x_test[:, :, keep]


class EnsembleDetector(BaseDetector):
    name = "ensemble"

    def __init__(self, detectors: list[BaseDetector]):
        self.detectors = detectors
        self.threshold = 0.5

    def fit(self, x_train: np.ndarray, y_train: np.ndarray | None = None) -> None:
        for detector in self.detectors:
            detector.fit(x_train, y_train)

    def score(self, x: np.ndarray) -> np.ndarray:
        scores = np.vstack([detector.score(x) for detector in self.detectors])
        return scores.mean(axis=0)

    def calibrate_threshold(self, x_ref: np.ndarray, contamination: float = 0.05) -> None:
        scores = self.score(x_ref)
        self.threshold = float(np.quantile(scores, 1.0 - contamination))


class AdversarialTrainer:
    def __init__(self, attack_factories: list[Callable[[], AttackBase]], ratio: float = 0.3):
        self.attack_factories = attack_factories
        self.ratio = ratio

    def augment(self, x_train: np.ndarray, model: BaseDetector) -> np.ndarray:
        take = max(1, int(len(x_train) * self.ratio))
        seed_chunk = x_train[:take]
        augmented_batches = [x_train]
        for attack_factory in self.attack_factories:
            attack = attack_factory()
            augmented_batches.append(attack.generate(seed_chunk, model, x_train))
        return np.concatenate(augmented_batches, axis=0)


class ExperimentLogger:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.runs_path = self.output_dir / "runs.jsonl"
        self.metrics_path = self.output_dir / "metrics.csv"
        self.rows: list[dict[str, Any]] = []

    def log_run(self, payload: dict[str, Any]) -> None:
        self.rows.append(payload)
        with self.runs_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")

    def flush(self) -> None:
        if self.rows:
            pd.DataFrame(self.rows).to_csv(self.metrics_path, index=False)


def build_model(model_cfg: dict[str, Any], input_dim: int, seq_len: int, seed: int) -> BaseDetector:
    name = model_cfg["name"]
    common = {
        "input_dim": input_dim,
        "seq_len": seq_len,
        "hidden_dim": int(model_cfg.get("hidden_dim", 64)),
        "latent_dim": int(model_cfg.get("latent_dim", 16)),
        "lr": float(model_cfg.get("lr", 1e-3)),
        "epochs": int(model_cfg.get("epochs", 12)),
        "batch_size": int(model_cfg.get("batch_size", 128)),
    }
    if name == "isolation_forest":
        return IsolationForestDetector(contamination=float(model_cfg.get("contamination", 0.05)), random_state=seed)
    if name == "one_class_svm":
        return OneClassSVMDetector(nu=float(model_cfg.get("nu", 0.05)))
    if name == "autoencoder":
        return AutoencoderDetector(**common)
    if name == "variational_autoencoder":
        return VariationalAutoencoderDetector(**common)
    if name == "lstm_autoencoder":
        return LSTMAutoencoderDetector(**common)
    if name == "gru_detector":
        return GRUSequenceDetector(**common)
    if name == "transformer_encoder":
        return TransformerSequenceDetector(**common)
    raise ValueError(f"Unsupported model: {name}")


def build_attack(attack_cfg: dict[str, Any], threat_model: ThreatModel) -> AttackBase:
    name = attack_cfg["name"]
    if name in {"fgsm", "pgd", "constrained"}:
        return FeatureSpaceAttack(
            threat_model=threat_model,
            mode=name,
            epsilon=float(attack_cfg.get("epsilon", 0.1)),
            steps=int(attack_cfg.get("steps", 7)),
        )
    if name == "noise_injection":
        return NoiseInjectionAttack(
            threat_model=threat_model,
            noise_std=float(attack_cfg.get("noise_std", 0.08)),
            burst_scale=float(attack_cfg.get("burst_scale", 0.15)),
        )
    if name == "mimicry":
        return MimicryAttack(
            threat_model=threat_model,
            alpha=float(attack_cfg.get("alpha", 0.65)),
            gmm_components=int(attack_cfg.get("gmm_components", 2)),
        )
    if name == "black_box":
        return BlackBoxAttack(
            threat_model=threat_model,
            strategy=str(attack_cfg.get("strategy", "evolutionary")),
            queries=int(attack_cfg.get("queries", 25)),
            step_scale=float(attack_cfg.get("step_scale", 0.08)),
        )
    raise ValueError(f"Unsupported attack: {name}")


def _flatten_samples(x: np.ndarray) -> np.ndarray:
    return x.reshape(len(x), -1)


def compute_realism_metrics(x_clean: np.ndarray, x_adv: np.ndarray, benign_reference: np.ndarray, threat_model: ThreatModel) -> dict[str, float]:
    flat_clean = _flatten_samples(x_clean)
    flat_adv = _flatten_samples(x_adv)
    flat_ref = _flatten_samples(benign_reference)
    delta = flat_adv - flat_clean
    perturbation = np.linalg.norm(delta, axis=1)
    benign_center = np.mean(flat_ref, axis=0, keepdims=True)
    clean_distance = np.linalg.norm(flat_clean - benign_center, axis=1)
    adv_distance = np.linalg.norm(flat_adv - benign_center, axis=1)
    baseline_threshold = float(np.quantile(clean_distance, 0.9))
    plausibility_penalty = np.maximum(adv_distance - baseline_threshold, 0.0)
    plausibility_score = float(np.exp(-np.mean(plausibility_penalty)))
    external_detectability = float(np.mean(adv_distance > baseline_threshold))
    functional_impact = float(np.mean(np.tanh(perturbation / (np.linalg.norm(flat_clean, axis=1) + 1e-6))))
    attack_realism_score = float(np.clip(0.45 * plausibility_score + 0.30 * (1.0 - external_detectability) + 0.25 * (1.0 - functional_impact), 0.0, 1.0))
    return {
        "plausibility_score": plausibility_score,
        "external_detectability": external_detectability,
        "functional_impact": functional_impact,
        "attack_realism_score": attack_realism_score,
    }


def compute_feature_sensitivity(feature_names: list[str], x_clean: np.ndarray, x_adv: np.ndarray, top_k: int = 10) -> list[dict[str, float]]:
    delta = np.abs(x_adv - x_clean)
    if delta.ndim == 3:
        delta = delta.mean(axis=1)
    mean_delta = delta.mean(axis=0)
    rows = [
        {"feature": feature_names[idx] if idx < len(feature_names) else f"feature_{idx}", "mean_abs_delta": float(value)}
        for idx, value in enumerate(mean_delta)
    ]
    rows.sort(key=lambda item: item["mean_abs_delta"], reverse=True)
    return rows[:top_k]


def compute_metrics(y_true: np.ndarray, clean_scores: np.ndarray, clean_pred: np.ndarray, attack_scores: np.ndarray | None = None, attack_pred: np.ndarray | None = None, x_clean: np.ndarray | None = None, x_adv: np.ndarray | None = None, benign_reference: np.ndarray | None = None, threat_model: ThreatModel | None = None) -> dict[str, float]:
    precision, recall, _, _ = precision_recall_fscore_support(y_true, clean_pred, average="binary", zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y_true, clean_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "auc": float(roc_auc_score(y_true, clean_scores)) if len(np.unique(y_true)) > 1 else 0.5,
    }
    if attack_scores is not None and attack_pred is not None:
        attack_precision, attack_recall, _, _ = precision_recall_fscore_support(y_true, attack_pred, average="binary", zero_division=0)
        metrics.update(
            {
                "attack_accuracy": float(accuracy_score(y_true, attack_pred)),
                "attack_precision": float(attack_precision),
                "attack_recall": float(attack_recall),
                "attack_auc": float(roc_auc_score(y_true, attack_scores)) if len(np.unique(y_true)) > 1 else 0.5,
                "delta_recall": float(recall - attack_recall),
                "delta_auc": float(metrics["auc"] - (roc_auc_score(y_true, attack_scores) if len(np.unique(y_true)) > 1 else 0.5)),
                "robustness_gap": float(recall - attack_recall),
            }
        )
        attackable = y_true == 1
        metrics["attack_success_rate"] = float(np.mean((clean_pred[attackable] == 1) & (attack_pred[attackable] == 0))) if attackable.any() else 0.0
        metrics["robust_accuracy"] = float(np.mean(clean_pred == attack_pred))
    if x_clean is not None and x_adv is not None:
        delta = x_adv - x_clean
        perturbation = np.linalg.norm(delta.reshape(len(delta), -1), axis=1)
        plausibility = np.linalg.norm((x_adv - np.mean(x_clean, axis=0)).reshape(len(delta), -1), axis=1)
        metrics["perturbation_magnitude"] = float(np.mean(perturbation))
        metrics["stealth_score"] = float(np.exp(-np.mean(plausibility)))
        metrics["evasion_cost"] = float(np.mean(perturbation + plausibility))
        if benign_reference is not None and threat_model is not None:
            metrics.update(compute_realism_metrics(x_clean, x_adv, benign_reference, threat_model))
    return metrics


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.output_dir = Path(config.output_dir) / config.experiment_name
        self.logger = ExperimentLogger(self.output_dir)
        self.pipeline = DataPipeline(config.dataset, config.preprocessing, config.seed)

    def run(self) -> dict[str, Any]:
        set_seed(self.config.seed)
        features, labels, _, feature_names = self.pipeline.build_features()
        sequence_models = {"lstm_autoencoder", "gru_detector", "transformer_encoder"}
        threat_model = ThreatModel(**self.config.robustness.get("threat_model", {}))

        summary_rows: list[dict[str, Any]] = []
        roc_payload: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cost_payload: list[tuple[str, float, float]] = []
        transferability_rows: list[dict[str, Any]] = []
        feature_sensitivity_rows: list[dict[str, Any]] = []
        adv_training_rows: list[dict[str, Any]] = []
        trained_contexts: list[dict[str, Any]] = []

        for model_cfg in self.config.models:
            prepared = self._prepare_data_for_model(model_cfg, features, labels, sequence_models)
            variants = [("standard", False)]
            adv_cfg = self.config.robustness.get("adversarial_training", {})
            compare_variants = bool(self.config.analysis.get("compare_adversarial_training", False))
            if adv_cfg.get("enabled", False):
                if compare_variants:
                    variants.append(("adversarial_trained", True))
                else:
                    variants = [("adversarial_trained", True)]

            variant_rows_by_name: dict[str, list[dict[str, Any]]] = {}
            for variant_name, use_adv_training in variants:
                context = self._train_and_evaluate_variant(
                    model_cfg=model_cfg,
                    variant_name=variant_name,
                    use_adv_training=use_adv_training,
                    prepared=prepared,
                    threat_model=threat_model,
                    roc_payload=roc_payload,
                    cost_payload=cost_payload,
                    feature_names=feature_names,
                    feature_sensitivity_rows=feature_sensitivity_rows,
                )
                trained_contexts.append(context)
                variant_rows_by_name[variant_name] = context["rows"]
                summary_rows.extend(context["rows"])
                for row in context["rows"]:
                    self.logger.log_run(row)

            if compare_variants and "standard" in variant_rows_by_name and "adversarial_trained" in variant_rows_by_name:
                adv_training_rows.extend(self._compare_variants(model_cfg["name"], variant_rows_by_name["standard"], variant_rows_by_name["adversarial_trained"]))

        if self.config.analysis.get("transferability", False):
            transferability_rows = self._compute_transferability(trained_contexts, threat_model)

        self.logger.flush()
        self._save_summary(summary_rows, feature_names, transferability_rows, feature_sensitivity_rows, adv_training_rows)
        self._save_analysis_tables(transferability_rows, feature_sensitivity_rows, adv_training_rows)
        self._plot_roc(roc_payload)
        self._plot_cost(cost_payload)
        return {"output_dir": str(self.output_dir), "rows": summary_rows}

    def _prepare_data_for_model(self, model_cfg: dict[str, Any], features: np.ndarray, labels: np.ndarray, sequence_models: set[str]) -> dict[str, Any]:
        model_name = model_cfg["name"]
        data_x = features
        data_y = labels
        seq_len = 1
        split_ids = self.pipeline.predefined_split
        if model_name in sequence_models and model_cfg.get("use_sequences", True):
            data_x, data_y, split_ids = self.pipeline.build_sequences(features, labels)
            seq_len = data_x.shape[1]
        if split_ids is not None:
            train_mask = split_ids == 0
            test_mask = split_ids == 1
            x_train, x_test = data_x[train_mask], data_x[test_mask]
            y_train, y_test = data_y[train_mask], data_y[test_mask]
        else:
            x_train, x_test, y_train, y_test = train_test_split(
                data_x,
                data_y,
                test_size=float(self.config.dataset.get("test_size", 0.25)),
                random_state=self.config.seed,
                stratify=data_y,
            )
        normal_mask = y_train == 0
        x_train_normal = x_train[normal_mask]
        hardener = FeatureHardener(self.config.robustness.get("feature_hardening", {}).get("drop_indices", []))
        x_train_normal_h, x_test_h = hardener.fit_transform(x_train_normal, x_test)
        smoother = TemporalSmoother(float(self.config.robustness.get("temporal_smoothing", {}).get("strength", 0.0)))
        x_train_normal_h = smoother.apply(x_train_normal_h)
        x_test_h = smoother.apply(x_test_h)
        return {
            "seq_len": seq_len,
            "x_train_normal": x_train_normal_h,
            "x_test": x_test_h,
            "y_test": y_test,
        }

    def _fit_model(self, model_cfg: dict[str, Any], x_train_normal_h: np.ndarray, seq_len: int, threat_model: ThreatModel, use_adv_training: bool) -> BaseDetector:
        model = build_model(model_cfg, input_dim=x_train_normal_h.shape[-1], seq_len=seq_len, seed=self.config.seed)
        if use_adv_training:
            adv_cfg = self.config.robustness["adversarial_training"]
            curriculum_mode = adv_cfg.get("curriculum_mode", "pgd")
            if isinstance(curriculum_mode, str):
                if curriculum_mode == "mixed":
                    modes = ["fgsm", "pgd", "mimicry"]
                else:
                    modes = [curriculum_mode]
            else:
                modes = list(curriculum_mode)
            attack_factories: list[Callable[[], AttackBase]] = []
            for mode in modes:
                if mode in {"fgsm", "pgd", "constrained"}:
                    attack_factories.append(
                        lambda mode=mode: FeatureSpaceAttack(
                            threat_model,
                            mode=mode,
                            epsilon=float(adv_cfg.get("epsilon", 0.05)),
                            steps=int(adv_cfg.get("steps", 3)),
                        )
                    )
                elif mode == "mimicry":
                    attack_factories.append(
                        lambda: MimicryAttack(
                            threat_model,
                            alpha=float(adv_cfg.get("mimicry_alpha", 0.55)),
                            gmm_components=int(adv_cfg.get("mimicry_gmm_components", 2)),
                        )
                    )
                else:
                    attack_factories.append(
                        lambda mode=mode: build_attack({"name": mode, **adv_cfg}, threat_model)
                    )
            trainer = AdversarialTrainer(
                attack_factories=attack_factories,
                ratio=float(adv_cfg.get("ratio", 0.3)),
            )
            model.fit(x_train_normal_h)
            x_train_normal_h = trainer.augment(x_train_normal_h, model)
        model.fit(x_train_normal_h)
        model.calibrate_threshold(x_train_normal_h, contamination=float(model_cfg.get("contamination", 0.05)))
        if self.config.robustness.get("ensemble", {}).get("enabled", False) and model_cfg["name"] == self.config.models[0]["name"] and not use_adv_training:
            ensemble_members = [model]
            for extra_cfg in self.config.robustness["ensemble"].get("members", []):
                extra_model = build_model(extra_cfg, input_dim=x_train_normal_h.shape[-1], seq_len=seq_len, seed=self.config.seed)
                extra_model.fit(x_train_normal_h)
                extra_model.calibrate_threshold(x_train_normal_h, contamination=float(extra_cfg.get("contamination", 0.05)))
                ensemble_members.append(extra_model)
            model = EnsembleDetector(ensemble_members)
            model.calibrate_threshold(x_train_normal_h)
        return model

    def _train_and_evaluate_variant(
        self,
        model_cfg: dict[str, Any],
        variant_name: str,
        use_adv_training: bool,
        prepared: dict[str, Any],
        threat_model: ThreatModel,
        roc_payload: dict[str, tuple[np.ndarray, np.ndarray]],
        cost_payload: list[tuple[str, float, float]],
        feature_names: list[str],
        feature_sensitivity_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        x_train_normal_h = prepared["x_train_normal"]
        x_test_h = prepared["x_test"]
        y_test = prepared["y_test"]
        seq_len = prepared["seq_len"]
        model = self._fit_model(model_cfg, x_train_normal_h, seq_len, threat_model, use_adv_training)
        model_name = model_cfg["name"]
        if isinstance(model, EnsembleDetector):
            model_name = f"{model_name}+ensemble"
        if variant_name != "standard":
            model_name = f"{model_name}:{variant_name}"

        clean_scores = model.score(x_test_h)
        clean_pred = model.predict(x_test_h)
        fpr, tpr, _ = roc_curve(y_test, clean_scores)
        roc_payload[f"{model_name}:clean"] = (fpr, tpr)

        rows: list[dict[str, Any]] = []
        clean_metrics = compute_metrics(y_test, clean_scores, clean_pred)
        rows.append({"model": model_name, "attack": "clean", "training_variant": variant_name, **clean_metrics})

        benign_reference = x_train_normal_h
        attack_cache: dict[str, np.ndarray] = {}
        top_k = int(self.config.analysis.get("feature_sensitivity_top_k", 10))
        for attack_cfg in self.config.attacks:
            attack = build_attack(attack_cfg, threat_model)
            x_adv = attack.generate(x_test_h, model, benign_reference)
            attack_cache[attack_cfg["name"]] = x_adv
            attack_scores = model.score(x_adv)
            attack_pred = model.predict(x_adv)
            attacked_metrics = compute_metrics(
                y_test,
                clean_scores,
                clean_pred,
                attack_scores=attack_scores,
                attack_pred=attack_pred,
                x_clean=x_test_h,
                x_adv=x_adv,
                benign_reference=benign_reference,
                threat_model=threat_model,
            )
            row = {"model": model_name, "attack": attack_cfg["name"], "training_variant": variant_name, **attacked_metrics}
            rows.append(row)
            fpr_adv, tpr_adv, _ = roc_curve(y_test, attack_scores)
            roc_payload[f"{model_name}:{attack_cfg['name']}"] = (fpr_adv, tpr_adv)
            cost_payload.append((f"{model_name}:{attack_cfg['name']}", row["evasion_cost"], row["attack_success_rate"]))
            for item in compute_feature_sensitivity(feature_names, x_test_h, x_adv, top_k=top_k):
                feature_sensitivity_rows.append(
                    {
                        "model": model_name,
                        "training_variant": variant_name,
                        "attack": attack_cfg["name"],
                        **item,
                    }
                )

        return {
            "model_name": model_name,
            "base_model_name": model_cfg["name"],
            "training_variant": variant_name,
            "model": model,
            "x_test": x_test_h,
            "y_test": y_test,
            "clean_pred": clean_pred,
            "clean_scores": clean_scores,
            "benign_reference": benign_reference,
            "rows": rows,
            "attack_cache": attack_cache,
            "shape_key": (x_test_h.ndim, tuple(x_test_h.shape[1:]), len(y_test)),
        }

    @staticmethod
    def _compare_variants(base_model_name: str, standard_rows: list[dict[str, Any]], adv_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        standard_by_attack = {row["attack"]: row for row in standard_rows}
        adv_by_attack = {row["attack"]: row for row in adv_rows}
        rows = []
        for attack, clean_row in standard_by_attack.items():
            if attack not in adv_by_attack:
                continue
            adv_row = adv_by_attack[attack]
            rows.append(
                {
                    "model": base_model_name,
                    "attack": attack,
                    "clean_recall_standard": float(clean_row.get("recall", 0.0)),
                    "clean_recall_adv_trained": float(adv_row.get("recall", 0.0)),
                    "clean_recall_delta": float(adv_row.get("recall", 0.0) - clean_row.get("recall", 0.0)),
                    "attack_recall_standard": float(clean_row.get("attack_recall", clean_row.get("recall", 0.0))),
                    "attack_recall_adv_trained": float(adv_row.get("attack_recall", adv_row.get("recall", 0.0))),
                    "attack_recall_delta": float(adv_row.get("attack_recall", adv_row.get("recall", 0.0)) - clean_row.get("attack_recall", clean_row.get("recall", 0.0))),
                    "robustness_gap_standard": float(clean_row.get("robustness_gap", 0.0)),
                    "robustness_gap_adv_trained": float(adv_row.get("robustness_gap", 0.0)),
                    "robustness_gap_improvement": float(clean_row.get("robustness_gap", 0.0) - adv_row.get("robustness_gap", 0.0)),
                }
            )
        return rows

    def _compute_transferability(self, trained_contexts: list[dict[str, Any]], threat_model: ThreatModel) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        max_samples = int(self.config.analysis.get("transferability_max_samples", 3000))
        selected_attacks = set(self.config.analysis.get("transferability_attacks", [attack["name"] for attack in self.config.attacks]))
        allowed_variants = set(self.config.analysis.get("transferability_variants", ["standard"]))
        filtered_contexts = [ctx for ctx in trained_contexts if ctx["training_variant"] in allowed_variants]
        for source in filtered_contexts:
            for target in filtered_contexts:
                if source["model_name"] == target["model_name"] or source["shape_key"] != target["shape_key"]:
                    continue
                for attack_cfg in self.config.attacks:
                    attack_name = attack_cfg["name"]
                    if attack_name not in selected_attacks:
                        continue
                    x_adv = source["attack_cache"].get(attack_name)
                    if x_adv is None:
                        continue
                    y_true = target["y_test"]
                    if len(y_true) > max_samples:
                        sample_ids = np.linspace(0, len(y_true) - 1, max_samples, dtype=int)
                        x_adv_eval = x_adv[sample_ids]
                        y_eval = y_true[sample_ids]
                        clean_pred_eval = target["clean_pred"][sample_ids]
                    else:
                        x_adv_eval = x_adv
                        y_eval = y_true
                        clean_pred_eval = target["clean_pred"]
                    transfer_scores = target["model"].score(x_adv_eval)
                    transfer_pred = target["model"].predict(x_adv_eval)
                    attackable = y_eval == 1
                    transfer_asr = float(np.mean((clean_pred_eval[attackable] == 1) & (transfer_pred[attackable] == 0))) if attackable.any() else 0.0
                    rows.append(
                        {
                            "source_model": source["model_name"],
                            "target_model": target["model_name"],
                            "attack": attack_name,
                            "transfer_attack_success_rate": transfer_asr,
                            "transfer_attack_recall": float(precision_recall_fscore_support(y_eval, transfer_pred, average="binary", zero_division=0)[1]),
                            "transfer_attack_auc": float(roc_auc_score(y_eval, transfer_scores)) if len(np.unique(y_eval)) > 1 else 0.5,
                            "source_attack_realism_score": float(next((row["attack_realism_score"] for row in source["rows"] if row["attack"] == attack_name), 0.0)),
                        }
                    )
        return rows

    def _save_summary(
        self,
        rows: list[dict[str, Any]],
        feature_names: list[str],
        transferability_rows: list[dict[str, Any]],
        feature_sensitivity_rows: list[dict[str, Any]],
        adv_training_rows: list[dict[str, Any]],
    ) -> None:
        frame = pd.DataFrame(rows)
        attack_frame = frame[frame["attack"] != "clean"].copy()
        comparison = []
        robustness_gap_analysis = []
        realism_analysis = []
        if not attack_frame.empty:
            grouped = attack_frame.groupby("attack").agg(
                mean_attack_success_rate=("attack_success_rate", "mean"),
                mean_delta_recall=("delta_recall", "mean"),
                mean_delta_auc=("delta_auc", "mean"),
                mean_evasion_cost=("evasion_cost", "mean"),
            )
            comparison = grouped.reset_index().to_dict(orient="records")
            robustness_gap_analysis = (
                attack_frame.groupby("model")
                .agg(
                    mean_clean_recall=("recall", "mean"),
                    mean_attack_recall=("attack_recall", "mean"),
                    mean_robustness_gap=("robustness_gap", "mean"),
                )
                .reset_index()
                .sort_values("mean_robustness_gap")
                .to_dict(orient="records")
            )
            realism_analysis = (
                attack_frame.groupby("attack")
                .agg(
                    mean_plausibility_score=("plausibility_score", "mean"),
                    mean_external_detectability=("external_detectability", "mean"),
                    mean_functional_impact=("functional_impact", "mean"),
                    mean_attack_realism_score=("attack_realism_score", "mean"),
                )
                .reset_index()
                .sort_values("mean_attack_realism_score", ascending=False)
                .to_dict(orient="records")
            )
        payload = {
            "experiment_name": self.config.experiment_name,
            "seed": self.config.seed,
            "feature_names": feature_names,
            "threat_model": asdict(ThreatModel(**self.config.robustness.get("threat_model", {}))),
            "comparison": comparison,
            "robustness_gap_analysis": robustness_gap_analysis,
            "attack_realism_analysis": realism_analysis,
            "transferability_analysis": self._summarize_transferability(transferability_rows),
            "adversarial_training_analysis": self._summarize_adv_training(adv_training_rows),
            "feature_sensitivity_analysis": self._summarize_feature_sensitivity(feature_sensitivity_rows),
            "best_resilient_model": self._pick_best_model(frame),
            "hardest_attack": self._pick_hardest_attack(attack_frame),
        }
        with (self.output_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

    def _save_analysis_tables(self, transferability_rows: list[dict[str, Any]], feature_sensitivity_rows: list[dict[str, Any]], adv_training_rows: list[dict[str, Any]]) -> None:
        if transferability_rows:
            pd.DataFrame(transferability_rows).to_csv(self.output_dir / "transferability.csv", index=False)
        if feature_sensitivity_rows:
            pd.DataFrame(feature_sensitivity_rows).to_csv(self.output_dir / "feature_sensitivity.csv", index=False)
        if adv_training_rows:
            pd.DataFrame(adv_training_rows).to_csv(self.output_dir / "adversarial_training_comparison.csv", index=False)

    @staticmethod
    def _pick_best_model(frame: pd.DataFrame) -> dict[str, Any]:
        attacks = frame[frame["attack"] != "clean"]
        if attacks.empty:
            return {}
        grouped = attacks.groupby("model").agg(
            attack_recall=("attack_recall", "mean"),
            attack_auc=("attack_auc", "mean"),
            evasion_cost=("evasion_cost", "mean"),
        )
        grouped["score"] = grouped["attack_recall"] + grouped["attack_auc"] + 0.1 * grouped["evasion_cost"]
        best = grouped.sort_values("score", ascending=False).reset_index().iloc[0]
        return best.to_dict()

    @staticmethod
    def _pick_hardest_attack(frame: pd.DataFrame) -> dict[str, Any]:
        if frame.empty:
            return {}
        grouped = frame.groupby("attack").agg(
            attack_success_rate=("attack_success_rate", "mean"),
            delta_recall=("delta_recall", "mean"),
            evasion_cost=("evasion_cost", "mean"),
        )
        grouped["score"] = grouped["attack_success_rate"] + grouped["delta_recall"] - 0.05 * grouped["evasion_cost"]
        hardest = grouped.sort_values("score", ascending=False).reset_index().iloc[0]
        return hardest.to_dict()

    @staticmethod
    def _summarize_transferability(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        frame = pd.DataFrame(rows)
        return (
            frame.groupby("attack")
            .agg(
                mean_transfer_attack_success_rate=("transfer_attack_success_rate", "mean"),
                mean_transfer_attack_recall=("transfer_attack_recall", "mean"),
                mean_transfer_attack_auc=("transfer_attack_auc", "mean"),
            )
            .reset_index()
            .sort_values("mean_transfer_attack_success_rate", ascending=False)
            .to_dict(orient="records")
        )

    @staticmethod
    def _summarize_adv_training(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        frame = pd.DataFrame(rows)
        return (
            frame.groupby(["model", "attack"])
            .agg(
                mean_clean_recall_delta=("clean_recall_delta", "mean"),
                mean_attack_recall_delta=("attack_recall_delta", "mean"),
                mean_robustness_gap_improvement=("robustness_gap_improvement", "mean"),
            )
            .reset_index()
            .sort_values("mean_robustness_gap_improvement", ascending=False)
            .to_dict(orient="records")
        )

    @staticmethod
    def _summarize_feature_sensitivity(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not rows:
            return []
        frame = pd.DataFrame(rows)
        return (
            frame.groupby(["attack", "feature"])
            .agg(mean_abs_delta=("mean_abs_delta", "mean"))
            .reset_index()
            .sort_values(["attack", "mean_abs_delta"], ascending=[True, False])
            .groupby("attack")
            .head(10)
            .to_dict(orient="records")
        )

    def _plot_roc(self, payload: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
        plt.figure(figsize=(10, 7))
        for label, (fpr, tpr) in payload.items():
            plt.plot(fpr, tpr, label=label)
        plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC clean vs attack")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(self.output_dir / "roc_clean_vs_attack.png", dpi=160)
        plt.close()

    def _plot_cost(self, payload: list[tuple[str, float, float]]) -> None:
        if not payload:
            return
        labels = [item[0] for item in payload]
        cost = [item[1] for item in payload]
        success = [item[2] for item in payload]
        plt.figure(figsize=(10, 7))
        plt.scatter(cost, success, c=np.linspace(0, 1, len(payload)), cmap="viridis", s=90)
        for x_value, y_value, label in zip(cost, success, labels):
            plt.annotate(label, (x_value, y_value), fontsize=7)
        plt.xlabel("Evasion cost")
        plt.ylabel("Attack success rate")
        plt.title("Cost vs evasion")
        plt.tight_layout()
        plt.savefig(self.output_dir / "cost_vs_evasion.png", dpi=160)
        plt.close()
