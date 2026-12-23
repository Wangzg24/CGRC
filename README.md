# CGRC for One-Shot Relation Classification

Code and data for *Improving Cross-N Accuracy in One-Shot Relation Classification via Candidate Geometry Residual Calibration*.

CGRC uses the geometry of the candidate relation prototypes in each episode to adjust a classifier's logits. This repository contains the PyTorch calibration module and a BERT-based prototype classifier. The FewRel 1.0 and NYT splits used in the experiments are available from the link in the [Data](#data) section.

## Use CGRC in a prototype classifier

The [calibration module](models/candidate_geometry.py) requires only PyTorch. Create it once in your classifier and call it after computing the base logits.

```python
from models.candidate_geometry import CandidateGeometryResidualProtoNet

# In the classifier's __init__
self.cgrc = CandidateGeometryResidualProtoNet()

# In forward, after computing prototypes, query embeddings, and base logits
logits = self.cgrc(prototypes, query_embeddings, base_logits)
```

For a batch of `B` episodes with `N` candidate relations, `T` total queries per episode, and embedding dimension `D`, the three input shapes are `[B, N, D]`, `[B, T, D]`, and `[B, T, N]`. The output has shape `[B, T, N]`. The residual weight starts at zero and is learned with the classifier. See [the BERT integration](models/cgrc.py) for a complete forward pass.

## Data

Download the complete `data/` folder from [Baidu Netdisk](https://pan.baidu.com/s/1hEwnSQ4G3YiezQaYgey3-Q?pwd=etma) (extraction code `etma`). Place the folder in the repository root, alongside `train_demo.py`. For example, the training file should be at `data/train_fewrel.json`.

| File | Split | Candidate labels | Instances |
| --- | --- | ---: | ---: |
| `data/train_fewrel.json` | FewRel 1.0 train | 48 | 33,600 |
| `data/val_fewrel.json` | FewRel 1.0 validation | 12 | 8,400 |
| `data/test_fewrel.json` | FewRel 1.0 test | 20 | 14,000 |
| `data/test_nyt.json` | Filtered NYT test | 31 | 172,447 |

The three FewRel splits have disjoint relation labels. The NYT split contains 30 named relations and the `NA` label (ID `0`). Relation names and descriptions are in `data/pid2name.json` for FewRel and `data/pid2_nyt.json` for NYT.

## Experiment scripts

- [run_train.sh](run_train.sh) configures 5-way, 1-shot training on FewRel, with one query per relation. It expects BERT-base-uncased model and tokenizer files in `pretrain/` and writes the best validation checkpoint to `checkpoint/cgrc/5-1-1e-5.pth.tar`.
- [run_eval.sh](run_eval.sh) configures evaluation with the same checkpoint. Set `Dataset` to `test_fewrel` or `test_nyt` and `Nest` to the number of candidate relations at test time. The evaluation script reports mean accuracy and standard deviation over three evaluation seeds.

The full BERT pipeline uses PyTorch, NumPy, tqdm, Matplotlib, and a Transformers version that exports `AdamW`. Paths are relative to the repository root. Provide the pretrained BERT files and create `checkpoint/cgrc/` before training. Evaluation uses the checkpoint saved during training. We will release the trained model checkpoints in this repository upon acceptance of the paper.
