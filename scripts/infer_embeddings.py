#!/usr/bin/env python3
"""Run E7 on precomputed CLAP embedding arrays stored in a .npz file."""
import argparse
import sys
import json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ahrg_net import load_ensemble

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("input", help=".npz with float arrays audio_embeddings/text_embeddings, both [N,512]")
p.add_argument("--output", required=True, help="JSON output path")
p.add_argument("--device", default="cpu")
a=p.parse_args()
with np.load(a.input) as data:
    model=load_ensemble(device=a.device)
    probabilities=model.predict_proba(data["audio_embeddings"],data["text_embeddings"]).cpu().numpy()
    predictions=model.predict(data["audio_embeddings"],data["text_embeddings"])
Path(a.output).write_text(json.dumps({"class_order": list(model.__class__.__module__ and __import__("ahrg_net.taxonomy",fromlist=["CLASS_TO_INDEX"]).CLASS_TO_INDEX.keys()), "predictions":predictions,"probabilities":probabilities.tolist()},indent=2)+"\n")
