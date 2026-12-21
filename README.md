# AHRG-Net: Hierarchical Audio–Text Classification with Knowledge Distillation

AHRG-Net is a hierarchical classifier developed for **DCASE 2026 Task 1**, which classifies sound recordings into a Bird Sound Taxonomy (BST). The final E7 system uses frozen CLAP audio and metadata-text embeddings as input and predicts one of 23 leaf classes under five parent classes.

## Model architecture

The model accepts a 512-dimensional CLAP audio embedding and a 512-dimensional CLAP text embedding. Separate residual encoders map them to 128-dimensional streams. A feature-wise gate combines the streams; fusion also retains both original streams and their elementwise product. A shared trunk feeds five parent heads and conditional child heads with 3, 5, 3, 8, and 4 classes. Parent and conditional child probabilities form the normalized 23-class output.

Each AHRG-Net classifier has **375,644 trainable parameters**. The frozen CLAP encoders are external and are not included in this count.

## Hierarchical distillation and ensemble

Three original AHRG-Net teachers produce in-sample soft targets for the training examples. Each teacher’s leaf distribution is softened at temperature `T=2`, then the three distributions are averaged. Parent targets are formed by summing leaf probabilities within each BST parent.

The archived student objective is `(1 - alpha) * NLL + alpha * T^2 * (leaf_KL + beta * parent_KL)`, with `alpha=0.25` and `beta=0.25`. Students start from scratch. The final E7 predictor equally averages the normalized 23-class probability vectors from the three distilled students, seeds **1821, 1822, and 1823**. It averages probabilities, then takes the argmax.

## Results

| Model | BSD10k Validation hF1 | Retrospective Evaluation hF1 |
|---|---:|---:|
| Original AHRG-Net mean | 80.428% | 75.422% |
| Original ensemble | 81.409% | 77.447% |
| Distilled student mean | 80.947% | 76.667% |
| Final distilled ensemble | **81.571%** | **78.513%** |

BSD10k validation is the project’s development validation split. The retrospective evaluation is a post-challenge evaluation whose labels had previously been examined. It is not an accepted challenge submission, a leaderboard result, or an unbiased independent test.

## Installation

Python 3.10 or later is required.

```bash
python -m pip install -e .
```

## Inference

Inference uses precomputed CLAP embeddings; it does not accept WAV files or extract features. Provide a NumPy `.npz` file with arrays named `audio_embeddings` and `text_embeddings`, each shaped `[N, 512]`. Use the same frozen CLAP setup and metadata text preparation as the research system.

```bash
python scripts/infer_embeddings.py input_embeddings.npz --output predictions.json --device cpu
```

The output JSON contains the class order, predicted class names, and a 23-class probability vector for each input. A synthetic-input interface smoke test is available:

```bash
python scripts/smoke_test.py
```

## Tests

After installation, run the unit tests with the standard library:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests cover checkpoint hashes and strict loading, class ordering, normalized ensemble output, teacher freezing, and distillation loss gradients. The synthetic smoke test checks the inference interface; it is not evidence of classification accuracy.

## Checkpoints

The three final student checkpoints are in `checkpoints/`. Their seeds, sizes, class order, and original SHA-256 hashes are recorded in `checkpoints/manifest.json`. Loading is strict against the original AHRG-Net state-dictionary structure. No teacher checkpoints, datasets, embedding caches, or pretrained CLAP weights are included.

## Limitations and references

Executable teacher training and student distillation are not included. The archived training workflow depends on the research archive’s processed dataset index, verified fixed-split and historical-fold provenance, and teacher/C0 run artifacts. The exact final checkpoints and inference path are provided; the training procedure is documented here but is not claimed to be reproducible from this repository alone.

The archived training used seeds 1821–1823, Adam (`lr=0.001`, `weight_decay=1e-5`), batch size 128, StepLR (step size 20, gamma 0.5), a 100-epoch maximum, and patience 15. Checkpoints were selected by development validation hierarchical F1. Training added Gaussian noise with standard deviation `0.0001`. The `feature_mask_pct=0.7` setting independently zeroed a random number of dimensions in each audio and text vector: uniformly 1 through 358 of the 512 dimensions. Text modality dropout was `0.0`. Teacher targets were in-sample, not out-of-fold.

- [DCASE 2026](https://dcase.community/)
- [Bird Sound Dataset (BSD)](https://github.com/nttcslab/bird-sound-dataset)
- [LAION-CLAP](https://github.com/LAION-AI/CLAP)

## Technical Report

[Read the AHRG-Net Technical Report](paper/AHRG_Net_Technical_Report_Public_GitHub.pdf)
