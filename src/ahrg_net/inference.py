"""Checkpoint loading and exact equal-weight E7 student inference."""
from __future__ import annotations
import hashlib
from pathlib import Path
import torch
from .models import AHRGNet
from .taxonomy import CLASS_TO_INDEX

PARENT_CLASS_IDS = [[0, 1, 2], [3, 4, 5, 6, 7], [8, 9, 10],
                    [11, 12, 13, 14, 15, 16, 17, 18], [19, 20, 21, 22]]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class AHRGEnsemble:
    """Three fixed AHRGNet students; inputs are precomputed 512D CLAP vectors."""
    def __init__(self, models: list[AHRGNet], device: str | torch.device = "cpu"):
        if len(models) != 3:
            raise ValueError("E7 requires exactly three student models")
        self.device = torch.device(device)
        self.models = [model.to(self.device).eval() for model in models]

    @torch.inference_mode()
    def predict_proba(self, audio_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        audio = torch.as_tensor(audio_embeddings, dtype=torch.float32, device=self.device)
        text = torch.as_tensor(text_embeddings, dtype=torch.float32, device=self.device)
        if audio.ndim != 2 or text.ndim != 2 or audio.shape[1:] != (512,) or text.shape[1:] != (512,):
            raise ValueError("audio_embeddings and text_embeddings must each have shape [batch, 512]")
        if audio.shape[0] != text.shape[0] or audio.shape[0] == 0:
            raise ValueError("Audio and text batches must have the same nonzero size")
        probs = [model(audio, text)[1].exp() for model in self.models]
        # Preserve the original E7 arithmetic mean of per-student probabilities.
        result = torch.stack(probs, dim=0).mean(dim=0)
        return result

    @torch.inference_mode()
    def predict(self, audio_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> list[str]:
        indices = self.predict_proba(audio_embeddings, text_embeddings).argmax(dim=-1).cpu().tolist()
        by_index = {int(index): name for name, index in CLASS_TO_INDEX.items()}
        return [by_index[index] for index in indices]


def load_ensemble(checkpoint_dir: str | Path | None = None, device: str | torch.device = "cpu",
                  verify_hashes: bool = True) -> AHRGEnsemble:
    root = Path(__file__).resolve().parents[2]
    directory = Path(checkpoint_dir) if checkpoint_dir is not None else root / "checkpoints"
    import json
    manifest = json.loads((directory / "manifest.json").read_text())
    models = []
    for item in sorted(manifest["students"], key=lambda row: row["seed"]):
        path = directory / Path(item["checkpoint"]).name
        if verify_hashes and _sha256(path) != item["sha256"]:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {path}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint.get("architecture") != "AHRGNet":
            raise ValueError(f"Unexpected architecture in {path}")
        config = checkpoint.get("config")
        if config != {"parent_class_ids": PARENT_CLASS_IDS}:
            raise ValueError(f"Unexpected model configuration in {path}: {config}")
        model = AHRGNet(**config)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        if sum(parameter.numel() for parameter in model.parameters()) != 375644:
            raise ValueError(f"Unexpected parameter count in {path}")
        models.append(model)
    return AHRGEnsemble(models, device=device)
