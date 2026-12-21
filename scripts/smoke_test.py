#!/usr/bin/env python3
"""Synthetic-input interface smoke test; not an accuracy evaluation."""
import torch
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ahrg_net import load_ensemble
model=load_ensemble()
audio=torch.zeros(2,512); text=torch.zeros(2,512)
probabilities=model.predict_proba(audio,text)
assert probabilities.shape==(2,23)
assert torch.allclose(probabilities.sum(-1),torch.ones(2),atol=1e-6)
print("ok:",probabilities.shape,model.predict(audio,text))
