from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Dataset

from depth_assignment.pixel_error_head import PixelErrorHead, masked_map_statistics


class PixelCacheDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.frame.iloc[index]
        with np.load(Path(str(row["cache_path"]))) as cached:
            hidden = cached["hidden"].astype(np.float32)
            auxiliary = cached["auxiliary"].astype(np.float32)
            target = cached["target"].astype(np.float32)
            valid = cached["valid"].astype(bool)
        return {
            "hidden": torch.from_numpy(hidden),
            "auxiliary": torch.from_numpy(auxiliary),
            "target": torch.from_numpy(target),
            "valid": torch.from_numpy(valid),
            "label": torch.tensor(float(bool(row["high_error"])), dtype=torch.float32),
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_model(frame: pd.DataFrame) -> PixelErrorHead:
    return PixelErrorHead(
        layer_count=int(frame["layer_count"].iloc[0]),
        projected_channels=int(frame["projection_dim"].iloc[0]),
        auxiliary_channels=int(frame["auxiliary_channels"].iloc[0]),
    )


def move_batch(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {name: value.to(device=device, non_blocking=True) for name, value in batch.items()}


def randomly_flip_batch(batch: dict[str, torch.Tensor]) -> None:
    flip = torch.rand(batch["hidden"].shape[0], device=batch["hidden"].device) < 0.5
    if not flip.any():
        return
    for name in ("hidden", "auxiliary", "target", "valid"):
        batch[name][flip] = torch.flip(batch[name][flip], dims=(-1,))


def train_model(
    frame: pd.DataFrame,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    image_loss_weight: float,
    seed: int,
) -> tuple[PixelErrorHead, list[dict[str, float]]]:
    seed_everything(seed)
    model = make_model(frame).to(device)
    dataset = PixelCacheDataset(frame)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=generator,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    labels = frame["high_error"].to_numpy(dtype=bool)
    positive_weight = float((~labels).sum() / max(labels.sum(), 1))
    positive_weight_tensor = torch.tensor(positive_weight, device=device)
    history = []
    for epoch in range(epochs):
        model.train()
        epoch_pixel_loss = 0.0
        epoch_image_loss = 0.0
        epoch_total_loss = 0.0
        sample_count = 0
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            randomly_flip_batch(batch)
            optimizer.zero_grad(set_to_none=True)
            map_logits = model(batch["hidden"], batch["auxiliary"])
            pixel_losses = functional.binary_cross_entropy_with_logits(
                map_logits,
                batch["target"],
                reduction="none",
            )
            valid_float = batch["valid"].float()
            per_image_pixel_loss = (pixel_losses * valid_float).sum(dim=(1, 2)) / (
                valid_float.sum(dim=(1, 2)).clamp_min(1.0)
            )
            pixel_loss = per_image_pixel_loss.mean()
            risk_logits = model.risk_logits(map_logits, batch["valid"])
            image_loss = functional.binary_cross_entropy_with_logits(
                risk_logits,
                batch["label"],
                pos_weight=positive_weight_tensor,
            )
            loss = pixel_loss + image_loss_weight * image_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            batch_samples = batch["hidden"].shape[0]
            sample_count += batch_samples
            epoch_pixel_loss += float(pixel_loss.detach()) * batch_samples
            epoch_image_loss += float(image_loss.detach()) * batch_samples
            epoch_total_loss += float(loss.detach()) * batch_samples
        scheduler.step()
        history.append(
            {
                "epoch": epoch + 1,
                "pixel_loss": epoch_pixel_loss / sample_count,
                "image_loss": epoch_image_loss / sample_count,
                "total_loss": epoch_total_loss / sample_count,
                "learning_rate": float(scheduler.get_last_lr()[0]),
            }
        )
    return model, history


@torch.inference_mode()
def predict_model(
    model: PixelErrorHead,
    frame: pd.DataFrame,
    *,
    device: torch.device,
    batch_size: int,
) -> dict[str, np.ndarray]:
    model.eval()
    loader = DataLoader(
        PixelCacheDataset(frame),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    output: dict[str, list[np.ndarray]] = {
        "raw_risk_logit": [],
        "map_mean": [],
        "map_top10_mean": [],
        "map_std": [],
        "map_mae": [],
    }
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        map_logits = model(batch["hidden"], batch["auxiliary"])
        probabilities = torch.sigmoid(map_logits)
        statistics = masked_map_statistics(probabilities, batch["valid"])
        risk_logits = model.risk_logits(map_logits, batch["valid"])
        absolute_error = torch.abs(probabilities - batch["target"])
        valid_float = batch["valid"].float()
        map_mae = (absolute_error * valid_float).sum(dim=(1, 2)) / (
            valid_float.sum(dim=(1, 2)).clamp_min(1.0)
        )
        output["raw_risk_logit"].append(risk_logits.cpu().numpy())
        output["map_mean"].append(statistics[:, 0].cpu().numpy())
        output["map_top10_mean"].append(statistics[:, 1].cpu().numpy())
        output["map_std"].append(statistics[:, 2].cpu().numpy())
        output["map_mae"].append(map_mae.cpu().numpy())
    return {name: np.concatenate(values) for name, values in output.items()}
