import torch
import torch.nn as nn


class AHRGResidualBlock(nn.Module):
    """Small pre-activation residual MLP block used by AHRGNet."""

    def __init__(self, feature_size=128, expansion_size=256, dropout=0.10):
        super().__init__()
        self.linear1 = nn.Linear(feature_size, expansion_size)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(expansion_size, feature_size)

    def forward(self, x):
        residual = x
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x + residual


class AHRGEmbeddingEncoder(nn.Module):
    """Independent compact encoder for one frozen 512-D CLAP modality."""

    def __init__(self, input_size=512, feature_size=128, dropout=0.10):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.input_projection = nn.Linear(input_size, feature_size)
        self.activation = nn.GELU()
        self.input_dropout = nn.Dropout(dropout)
        self.residual_block = AHRGResidualBlock(feature_size, feature_size * 2, dropout)
        self.output_norm = nn.LayerNorm(feature_size)

    def forward(self, x):
        x = self.input_norm(x)
        x = self.input_projection(x)
        x = self.activation(x)
        x = self.input_dropout(x)
        x = self.residual_block(x)
        return self.output_norm(x)


class AHRGNet(nn.Module):
    """Audio-anchored, feature-wise gated hierarchical classifier.

    ``parent_class_ids`` lists, for each parent-head index, the global leaf
    class IDs belonging to that parent. It is intentionally supplied from
    the dataset taxonomy so leaf output columns never rely on assumed block
    ordering.

    Forward returns ``(latent, joint_leaf_log_probs, parent_log_probs)``.
    The second value is normalized over all leaves and can be consumed by
    ``torch.nn.NLLLoss`` or the existing evaluator (which applies softmax).
    """

    def __init__(self, parent_class_ids, audio_dim=512, text_dim=512,
                 feature_dim=128, latent_dim=64, num_parents=5,
                 dropout=0.10, ablation="full"):
        super().__init__()
        parent_class_ids = [list(map(int, ids)) for ids in parent_class_ids]
        flattened = [leaf_id for ids in parent_class_ids for leaf_id in ids]
        if len(parent_class_ids) != num_parents:
            raise ValueError(f"Expected {num_parents} parent groups, got {len(parent_class_ids)}")
        if sorted(flattened) != list(range(len(flattened))):
            raise ValueError("parent_class_ids must assign each zero-based leaf ID exactly once")
        if [len(ids) for ids in parent_class_ids] != [3, 5, 3, 8, 4]:
            raise ValueError("BSD10k taxonomy must have child counts [3, 5, 3, 8, 4]")

        self.parent_class_ids = parent_class_ids
        self.num_classes = len(flattened)
        allowed_ablations = {"full", "no_gate", "no_interaction", "no_streams", "flat_head"}
        if ablation not in allowed_ablations:
            raise ValueError(f"Unknown AHRGNet ablation: {ablation}")
        self.ablation = ablation
        self.audio_encoder = AHRGEmbeddingEncoder(audio_dim, feature_dim, dropout)
        self.text_encoder = AHRGEmbeddingEncoder(text_dim, feature_dim, dropout)

        self.gate = (nn.Linear(feature_dim * 2, feature_dim)
                     if ablation != "no_gate" else None)
        fusion_width = feature_dim * (2 if ablation == "no_streams" else
                                      3 if ablation == "no_interaction" else 4)
        self.fusion_norm = nn.LayerNorm(fusion_width)
        self.shared_linear1 = nn.Linear(fusion_width, 128)
        self.shared_activation = nn.GELU()
        self.shared_dropout1 = nn.Dropout(0.25)
        self.shared_norm = nn.LayerNorm(128)
        self.shared_linear2 = nn.Linear(128, latent_dim)
        self.shared_dropout2 = nn.Dropout(0.15)

        if ablation == "flat_head":
            self.flat_head = nn.Linear(latent_dim, self.num_classes)
            self.parent_head = None
            self.child_heads = None
        else:
            self.flat_head = None
            self.parent_head = nn.Linear(latent_dim, num_parents)
            self.child_heads = nn.ModuleList(
                nn.Linear(latent_dim, len(ids)) for ids in parent_class_ids
            )

    def forward(self, audio_emb, text_emb):
        audio_features = self.audio_encoder(audio_emb)
        text_features = self.text_encoder(text_emb)

        if self.gate is None:
            gated_features = 0.5 * (audio_features + text_features)
        else:
            gate = torch.sigmoid(self.gate(torch.cat([audio_features, text_features], dim=-1)))
            gated_features = gate * audio_features + (1.0 - gate) * text_features
        interaction = audio_features * text_features
        if self.ablation == "no_streams":
            fused = torch.cat([gated_features, interaction], dim=-1)
        elif self.ablation == "no_interaction":
            fused = torch.cat([audio_features, text_features, gated_features], dim=-1)
        else:
            fused = torch.cat([audio_features, text_features, gated_features, interaction], dim=-1)

        latent = self.fusion_norm(fused)
        latent = self.shared_linear1(latent)
        latent = self.shared_activation(latent)
        latent = self.shared_dropout1(latent)
        latent = self.shared_norm(latent)
        latent = self.shared_linear2(latent)
        latent = self.shared_activation(latent)
        latent = self.shared_dropout2(latent)

        if self.flat_head is not None:
            leaf_log_probs = torch.log_softmax(self.flat_head(latent), dim=-1)
            parent_log_probs = torch.stack(
                [torch.logsumexp(leaf_log_probs[:, ids], dim=-1)
                 for ids in self.parent_class_ids], dim=-1
            )
            return latent, leaf_log_probs, parent_log_probs

        parent_log_probs = torch.log_softmax(self.parent_head(latent), dim=-1)
        leaf_log_probs_by_id = [None] * self.num_classes
        for parent_id, (head, class_ids) in enumerate(
            zip(self.child_heads, self.parent_class_ids)
        ):
            child_log_probs = torch.log_softmax(head(latent), dim=-1)
            joint_log_probs = parent_log_probs[:, parent_id:parent_id + 1] + child_log_probs
            for child_position, class_id in enumerate(class_ids):
                leaf_log_probs_by_id[class_id] = joint_log_probs[:, child_position]

        leaf_log_probs = torch.stack(leaf_log_probs_by_id, dim=-1)
        return latent, leaf_log_probs, parent_log_probs
