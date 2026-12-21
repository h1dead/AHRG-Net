"""Small reusable utilities for frozen-teacher AHRG-Net distillation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from .models import AHRGNet


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_parent_taxonomy(parent_class_ids, num_classes: int = 23):
    groups = [list(map(int, group)) for group in parent_class_ids]
    flattened = [leaf_id for group in groups for leaf_id in group]
    if len(groups) != 5 or sorted(flattened) != list(range(num_classes)):
        raise ValueError("Parent groups must partition all 23 leaf IDs exactly once")
    if [len(group) for group in groups] != [3, 5, 3, 8, 4]:
        raise ValueError("BSD10k parent child counts must be [3, 5, 3, 8, 4]")
    return groups


def validate_partition_ids(train_ids, validation_ids, test_ids, expected=(7011, 1753, 2192)):
    train, validation, test = map(lambda xs: list(map(str, xs)),
                                   (train_ids, validation_ids, test_ids))
    if (len(train), len(validation), len(test)) != expected:
        raise ValueError("Fixed BSD10k partition counts changed")
    sets = [set(train), set(validation), set(test)]
    if any(len(values) != len(group) for values, group in zip(sets, (train, validation, test))):
        raise ValueError("Fixed BSD10k partition contains duplicate IDs")
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("Fixed BSD10k partitions overlap")
    return {"train": train, "validation": validation, "test": test}


def load_frozen_teacher_ensemble(checkpoint_paths, parent_class_ids=None):
    """Strictly load original AHRGNet teachers and permanently freeze them."""
    models, provenance = [], []
    expected_groups = validate_parent_taxonomy(parent_class_ids) if parent_class_ids is not None else None
    for path in map(Path, checkpoint_paths):
        if not path.is_file():
            raise FileNotFoundError(path)
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint.get("architecture") != "AHRGNet":
            raise ValueError(f"Expected original AHRGNet teacher: {path}")
        config = checkpoint.get("config")
        if not isinstance(config, dict) or "parent_class_ids" not in config:
            raise ValueError(f"Checkpoint lacks a valid AHRGNet configuration: {path}")
        groups = validate_parent_taxonomy(config["parent_class_ids"])
        if expected_groups is not None and groups != expected_groups:
            raise ValueError(f"Teacher taxonomy differs from requested taxonomy: {path}")
        if expected_groups is None:
            expected_groups = groups
        model = AHRGNet(**config)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        models.append(model)
        provenance.append({
            "path": str(path.resolve()), "sha256": sha256_file(path),
            "architecture": checkpoint["architecture"], "seed": int(checkpoint["seed"]),
            "best_epoch": int(checkpoint["best_epoch"]),
            "validation_hierarchical_f1": float(checkpoint["validation_hierarchical_f1"]),
            "trainable_parameters": int(checkpoint["trainable_parameters"]),
            "model_config": config,
        })
    if len(models) != 3:
        raise ValueError("Teacher ensemble must contain exactly three checkpoints")
    if len({item["seed"] for item in provenance}) != 3:
        raise ValueError("Teacher checkpoint seeds must be distinct")
    return models, expected_groups, provenance


def soften_leaf_distribution(leaf_log_probs: torch.Tensor, temperature: float):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    # Model outputs are normalized log probabilities. Dividing by T then
    # applying softmax is exactly temperature scaling in log space.
    return F.softmax(leaf_log_probs / float(temperature), dim=-1)


def parent_distribution_from_leaves(leaf_probabilities: torch.Tensor, parent_class_ids):
    groups = validate_parent_taxonomy(parent_class_ids, leaf_probabilities.shape[-1])
    return torch.stack([leaf_probabilities[..., group].sum(dim=-1) for group in groups], dim=-1)


@torch.no_grad()
def ensemble_leaf_probabilities(teachers, audio, text, temperature: float = 1.0):
    if len(teachers) != 3:
        raise ValueError("Expected exactly three frozen teachers")
    teacher_distributions = []
    for teacher in teachers:
        if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
            raise ValueError("Teacher models must remain frozen in evaluation mode")
        _, leaf_log_probs, _ = teacher(audio, text)
        teacher_distributions.append(soften_leaf_distribution(leaf_log_probs, temperature))
    result = torch.stack(teacher_distributions, dim=0).mean(dim=0)
    if not torch.isfinite(result).all() or not torch.allclose(
        result.sum(dim=-1), torch.ones_like(result.sum(dim=-1)), atol=1e-6
    ):
        raise FloatingPointError("Teacher ensemble distribution is invalid")
    return result


def align_cached_teacher_targets(sound_ids, cache_ids, cache_probabilities):
    """Select cached soft targets by stable sound ID, never by row position."""
    lookup = {str(sound_id): index for index, sound_id in enumerate(cache_ids)}
    if len(lookup) != len(cache_ids):
        raise ValueError("Teacher cache contains duplicate sound IDs")
    try:
        indices = [lookup[str(sound_id)] for sound_id in sound_ids]
    except KeyError as exc:
        raise KeyError(f"Teacher cache lacks sound_id={exc.args[0]}") from exc
    return cache_probabilities[indices]


def distillation_loss(student_leaf_log_probs, labels, teacher_leaf_probabilities,
                      parent_class_ids, temperature=2.0, alpha=0.25, beta=0.25):
    """Hard NLL plus temperature-scaled leaf and parent ensemble KL terms."""
    if not 0 <= alpha <= 1 or beta < 0 or temperature <= 0:
        raise ValueError("alpha, beta, or temperature is outside its valid range")
    if student_leaf_log_probs.ndim != 2 or student_leaf_log_probs.shape[-1] != 23:
        raise ValueError("Student leaf log probabilities must have shape [batch, 23]")
    teacher = teacher_leaf_probabilities.detach().to(student_leaf_log_probs.device)
    if teacher.shape != student_leaf_log_probs.shape or not torch.isfinite(teacher).all():
        raise ValueError("Teacher targets must be finite and match student leaf shape")
    if (teacher < 0).any() or not torch.allclose(
        teacher.sum(-1), torch.ones_like(teacher.sum(-1)), atol=1e-5
    ):
        raise ValueError("Teacher target rows must be normalized probabilities")

    hard = F.nll_loss(student_leaf_log_probs, labels.long())
    student_soft = soften_leaf_distribution(student_leaf_log_probs, temperature)
    student_log_soft = torch.log_softmax(student_leaf_log_probs / float(temperature), dim=-1)
    leaf_kl = F.kl_div(student_log_soft, teacher, reduction="batchmean")

    student_parent = parent_distribution_from_leaves(student_soft, parent_class_ids)
    teacher_parent = parent_distribution_from_leaves(teacher, parent_class_ids)
    student_parent_log = torch.log(student_parent.clamp_min(torch.finfo(student_parent.dtype).tiny))
    # Pass log student probabilities as input and target teacher probabilities
    # for KL(teacher || student), with batchmean reduction.
    parent_kl = F.kl_div(student_parent_log, teacher_parent, reduction="batchmean")
    total = (1.0 - alpha) * hard + alpha * (temperature ** 2) * (leaf_kl + beta * parent_kl)
    if not torch.isfinite(total):
        raise FloatingPointError("Distillation objective is non-finite")
    return total, {"hard_nll": hard, "leaf_kd_kl": leaf_kl, "parent_kd_kl": parent_kl}
