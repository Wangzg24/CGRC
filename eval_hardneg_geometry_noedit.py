import argparse
import csv
import json
import math
import os
import random
import sys
from collections import OrderedDict, defaultdict

import numpy as np
import torch


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from fewshot_re_kit.data_loader import get_loader, get_loader_pair
from fewshot_re_kit.sentence_encoder import (
    BERTPAIRSentenceEncoder,
    BERTSentenceEncoder,
    CNNSentenceEncoder,
    RobertaPAIRSentenceEncoder,
    RobertaSentenceEncoder,
)
from models.protoorg import Protoorg


def seed_torch(seed=1234):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True


def move_dict_to_device(batch_dict, device):
    for key in batch_dict:
        batch_dict[key] = batch_dict[key].to(device)
    return batch_dict


def strip_module_prefix(state_dict):
    out = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module."):]
        out[key] = value
    return out


def load_checkpoint_flexible(model, ckpt_path, device, strict=False):
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    state_dict = strip_module_prefix(state_dict)

    if strict:
        model.load_state_dict(state_dict, strict=True)
        print("Loaded checkpoint strictly: %s" % ckpt_path)
        return

    own_state = model.state_dict()
    loaded = []
    skipped = []
    for name, param in state_dict.items():
        if name in own_state and own_state[name].size() == param.size():
            own_state[name].copy_(param)
            loaded.append(name)
        else:
            skipped.append(name)

    print("Loaded checkpoint: %s" % ckpt_path)
    print("Matched tensors: %d | skipped tensors: %d" % (len(loaded), len(skipped)))
    if skipped:
        print("First skipped tensors: %s" % ", ".join(skipped[:8]))


def build_sentence_encoder(args):
    if args.encoder == "cnn":
        glove_mat_path = os.path.join(args.pretrain_dir, "glove.6B.50d_mat.npy")
        word2id_path = os.path.join(args.pretrain_dir, "glove.6B.50d_word2id.json")
        if not os.path.exists(word2id_path):
            word2id_path = os.path.join(args.pretrain_dir, "glove.6B.50d_mat_word2id.json")
        glove_mat = np.load(glove_mat_path)
        glove_word2id = json.load(open(word2id_path, "r"))
        return CNNSentenceEncoder(glove_mat, glove_word2id, args.max_length), None

    if args.encoder == "bert":
        pretrain_ckpt = args.pretrain_ckpt or args.pretrain_dir
        if args.pair:
            return BERTPAIRSentenceEncoder(pretrain_ckpt, args.max_length), None
        return BERTSentenceEncoder(
            pretrain_ckpt,
            args.max_length,
            cat_entity_rep=args.cat_entity_rep,
            mask_entity=args.mask_entity,
            backend_model=args.backend_model,
        ), None

    if args.encoder == "roberta":
        pretrain_ckpt = args.pretrain_ckpt or args.pretrain_dir
        if args.pair:
            return RobertaPAIRSentenceEncoder(pretrain_ckpt, args.max_length), None
        return RobertaSentenceEncoder(
            pretrain_ckpt,
            args.max_length,
            cat_entity_rep=args.cat_entity_rep,
        ), None

    raise NotImplementedError("Unknown encoder: %s" % args.encoder)


def build_model(args, sentence_encoder, relation_encoder):
    if args.model != "protoorg":
        raise NotImplementedError("This script currently supports --model protoorg.")
    return Protoorg(sentence_encoder, dot=args.dot, relation_encoder=relation_encoder)


def make_loader(args, way):
    if args.pair:
        return get_loader_pair(
            args.test,
            args.sentence_encoder,
            N=way,
            K=args.K,
            Q=args.Q,
            na_rate=args.na_rate,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            root=args.data_dir,
            encoder_name=args.encoder,
        )

    return get_loader(
        args.test,
        args.sentence_encoder,
        N=way,
        K=args.K,
        Q=args.Q,
        na_rate=args.na_rate,
        batch_size=args.batch_size,
        flag="test",
        num_workers=args.num_workers,
        root=args.data_dir,
    )


def pick_sentence_rep(encoder_out):
    if isinstance(encoder_out, (tuple, list)):
        if len(encoder_out) >= 4:
            return encoder_out[3]
        if len(encoder_out) >= 1:
            return encoder_out[-1]
        raise ValueError("sentence_encoder returned an empty tuple/list.")
    return encoder_out


def encode_proto_outputs(model, support, query, label, way, shot, args):
    support_out = model.sentence_encoder(support)
    query_out = model.sentence_encoder(query)
    support_rep = pick_sentence_rep(support_out)
    query_rep = pick_sentence_rep(query_out)

    hidden_size = support_rep.size(-1)
    batch_size = support_rep.size(0) // (way * shot)
    total_q = label.numel() // batch_size

    support_4d = support_rep.view(batch_size, way, shot, hidden_size)
    prototypes = support_4d.mean(dim=2)
    query = query_rep.view(batch_size, total_q, hidden_size)

    if args.dot:
        logits = (prototypes.unsqueeze(1) * query.unsqueeze(2)).sum(dim=-1)
    else:
        logits = -((prototypes.unsqueeze(1) - query.unsqueeze(2)) ** 2).sum(dim=-1)

    pred = logits.view(-1, way).argmax(dim=-1)
    return logits, pred, prototypes, query


def forward_batch_noedit(model, batch, args, way, device):
    if args.pair:
        raise NotImplementedError("Pair mode is not implemented for hard-negative geometry diagnostics.")

    support, query, label, rel_text, support_h, support_t, query_h, query_t = batch
    support = move_dict_to_device(support, device)
    query = move_dict_to_device(query, device)
    label = label.to(device)
    logits, pred, prototypes, query_rep = encode_proto_outputs(model, support, query, label, way, args.K, args)
    return logits, pred, label, prototypes, query_rep


def candidate_geometry_basis(prototypes):
    """Build the centered candidate-prototype SVD basis.

    Args:
        prototypes: [B, N, D]

    Returns:
        basis: [B, R, D], where R <= N - 1
    """
    B, N, D = prototypes.shape
    centered = prototypes - prototypes.mean(dim=1, keepdim=True)
    rank = max(1, min(N - 1, D))

    if hasattr(torch, "linalg"):
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        basis = vh[:, :rank]
    else:
        _, _, v = torch.svd(centered)
        basis = v.transpose(-2, -1)[:, :rank]
    return basis


def gather_proto(prototypes, index):
    """Gather prototypes by class index.

    Args:
        prototypes: [B, N, D]
        index: [B, NQ]
    """
    B, N, D = prototypes.shape
    NQ = index.size(1)
    expanded = prototypes.unsqueeze(1).expand(B, NQ, N, D)
    gather_index = index.unsqueeze(-1).unsqueeze(-1).expand(B, NQ, 1, D)
    return torch.gather(expanded, dim=2, index=gather_index).squeeze(2)


def projection_ratio(diff, basis, eps=1e-8):
    """Fraction of vector energy lying in candidate geometry subspace.

    Args:
        diff: [B, NQ, D]
        basis: [B, R, D]
    """
    proj = torch.einsum("bqd,brd->bqr", diff, basis)
    proj_norm2 = (proj ** 2).sum(dim=-1)
    diff_norm2 = (diff ** 2).sum(dim=-1).clamp_min(eps)
    return proj_norm2 / diff_norm2


def pearson_corr(x, y, eps=1e-8):
    if x.numel() < 2:
        return torch.tensor(float("nan"))
    x = x.float()
    y = y.float()
    x = x - x.mean()
    y = y - y.mean()
    denom = x.pow(2).mean().sqrt() * y.pow(2).mean().sqrt()
    return (x * y).mean() / denom.clamp_min(eps)


def hard_negative_geometry_metrics(logits, labels, prototypes, query, eps=1e-8):
    """Compare positive, hard-negative, and random-negative geometry.

    For each query, compute:
        r_pos  = ||U^T(q - p_y)||^2 / ||q - p_y||^2
        r_hard = ||U^T(q - p_h)||^2 / ||q - p_h||^2
        r_rand = ||U^T(q - p_r)||^2 / ||q - p_r||^2

    where U is the centered candidate-prototype SVD basis.
    """
    if logits.dim() == 2:
        logits = logits.unsqueeze(0)

    B, NQ, N = logits.size()
    labels = labels.view(B, NQ).long()
    valid = (labels >= 0) & (labels < N)
    safe_labels = labels.clamp(min=0, max=N - 1)

    neg_logits = logits.clone()
    neg_logits.scatter_(2, safe_labels.unsqueeze(-1), float("-inf"))
    hard_idx = neg_logits.argmax(dim=-1)

    # Random non-label and non-hard negative. The argmax over random scores is a
    # vectorized uniform draw among valid candidate negatives.
    rand_scores = torch.rand_like(logits)
    exclude = torch.zeros_like(logits, dtype=torch.bool)
    exclude.scatter_(2, safe_labels.unsqueeze(-1), True)
    if N > 2:
        exclude.scatter_(2, hard_idx.unsqueeze(-1), True)
    rand_idx = rand_scores.masked_fill(exclude, -1.0).argmax(dim=-1)

    p_pos = gather_proto(prototypes, safe_labels)
    p_hard = gather_proto(prototypes, hard_idx)
    p_rand = gather_proto(prototypes, rand_idx)

    basis = candidate_geometry_basis(prototypes)
    diff_pos = query - p_pos
    diff_hard = query - p_hard
    diff_rand = query - p_rand

    pos_proj = projection_ratio(diff_pos, basis, eps=eps)
    hard_proj = projection_ratio(diff_hard, basis, eps=eps)
    rand_proj = projection_ratio(diff_rand, basis, eps=eps)

    pos_dist = diff_pos.pow(2).sum(dim=-1).sqrt()
    hard_dist = diff_hard.pow(2).sum(dim=-1).sqrt()
    rand_dist = diff_rand.pow(2).sum(dim=-1).sqrt()

    pos_logit = logits.gather(2, safe_labels.unsqueeze(-1)).squeeze(-1)
    hard_logit = logits.gather(2, hard_idx.unsqueeze(-1)).squeeze(-1)
    margin = pos_logit - hard_logit
    pred = logits.argmax(dim=-1)
    acc = pred.eq(safe_labels).float()
    error = 1.0 - acc

    valid_flat = valid.reshape(-1)
    acc_f = acc.reshape(-1)[valid_flat]
    error_f = error.reshape(-1)[valid_flat]
    margin_f = margin.reshape(-1)[valid_flat]
    pos_proj_f = pos_proj.reshape(-1)[valid_flat]
    hard_proj_f = hard_proj.reshape(-1)[valid_flat]
    rand_proj_f = rand_proj.reshape(-1)[valid_flat]

    correct_mask = acc_f > 0.5
    wrong_mask = ~correct_mask

    def masked_mean(values, mask):
        if mask.sum().item() == 0:
            return values.new_tensor([float("nan")])
        return values[mask].mean().view(1)

    return {
        "acc": acc_f,
        "error_rate": error_f,
        "margin": margin_f,
        "pos_proj": pos_proj_f,
        "hard_proj": hard_proj_f,
        "rand_proj": rand_proj_f,
        "hard_minus_rand_proj": hard_proj_f - rand_proj_f,
        "hard_minus_pos_proj": hard_proj_f - pos_proj_f,
        "pos_dist": pos_dist.reshape(-1)[valid_flat],
        "hard_dist": hard_dist.reshape(-1)[valid_flat],
        "rand_dist": rand_dist.reshape(-1)[valid_flat],
        "hard_proj_correct": masked_mean(hard_proj_f, correct_mask),
        "hard_proj_wrong": masked_mean(hard_proj_f, wrong_mask),
        "rand_proj_correct": masked_mean(rand_proj_f, correct_mask),
        "rand_proj_wrong": masked_mean(rand_proj_f, wrong_mask),
        "corr_hardproj_error": pearson_corr(hard_proj_f, error_f).view(1),
        "corr_hardproj_margin": pearson_corr(hard_proj_f, margin_f).view(1),
        "corr_hardminusrand_error": pearson_corr(hard_proj_f - rand_proj_f, error_f).view(1),
    }


def append_metrics(metric_lists, metrics):
    for key, value in metrics.items():
        metric_lists[key].append(value.detach().cpu())


def nanmean_cat(values):
    value = torch.cat([v.reshape(-1) for v in values], dim=0).float()
    valid = torch.isfinite(value)
    if valid.sum().item() == 0:
        return float("nan")
    return float(value[valid].mean().item())


def summarize_metric_lists(metric_lists, keys):
    row = OrderedDict()
    for key in keys:
        row[key] = nanmean_cat(metric_lists[key])
    return row


def evaluate(model, args, device):
    keys = [
        "acc",
        "error_rate",
        "margin",
        "pos_proj",
        "hard_proj",
        "rand_proj",
        "hard_minus_rand_proj",
        "hard_minus_pos_proj",
        "pos_dist",
        "hard_dist",
        "rand_dist",
        "hard_proj_correct",
        "hard_proj_wrong",
        "rand_proj_correct",
        "rand_proj_wrong",
        "corr_hardproj_error",
        "corr_hardproj_margin",
        "corr_hardminusrand_error",
    ]

    rows = []
    for way in args.eval_ways:
        loader = make_loader(args, way)
        metric_lists = defaultdict(list)
        with torch.no_grad():
            for _ in range(args.test_iter):
                batch = next(loader)
                logits, pred, labels, prototypes, query = forward_batch_noedit(model, batch, args, way, device)
                metrics = hard_negative_geometry_metrics(logits, labels, prototypes, query)
                append_metrics(metric_lists, metrics)

        row = summarize_metric_lists(metric_lists, keys)
        row["way"] = way
        rows.append(row)
    return rows, keys


def slope_vs_extreme_axis(rows, key):
    x = np.asarray([math.sqrt(2.0 * math.log(float(row["way"] - 1))) for row in rows], dtype=np.float64)
    y = np.asarray([row[key] for row in rows], dtype=np.float64)
    valid = np.isfinite(y)
    if valid.sum() < 2:
        return float("nan")
    return float(np.polyfit(x[valid], y[valid], deg=1)[0])


def print_rows(rows, keys):
    print("")
    print("hard_negative_geometry_eval")
    header = ["way"] + keys
    print(",".join(header))
    for row in rows:
        values = [str(row["way"])]
        for key in keys:
            value = 100.0 * row[key] if key in ["acc", "error_rate"] else row[key]
            values.append("%.6f" % value)
        print(",".join(values))

    print("")
    print("slopes_vs_sqrt_2logN")
    for key in [
        "pos_proj",
        "hard_proj",
        "rand_proj",
        "hard_minus_rand_proj",
        "hard_minus_pos_proj",
        "margin",
        "error_rate",
    ]:
        print("%s_slope,%.6f" % (key, slope_vs_extreme_axis(rows, key)))
    print("drop_first_to_last,%.4f" % (100.0 * (rows[0]["acc"] - rows[-1]["acc"])))


def write_csv(path, rows, keys):
    fieldnames = ["way"] + keys
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--pretrain_dir", default="pretrain")
    parser.add_argument("--test", default="test_fewrel")
    parser.add_argument("--load_ckpt", required=True)
    parser.add_argument("--model", default="protoorg")
    parser.add_argument("--encoder", default="bert", choices=["cnn", "bert", "roberta"])
    parser.add_argument("--backend_model", default="bert")
    parser.add_argument("--pretrain_ckpt", default=None)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--cat_entity_rep", action="store_true")
    parser.add_argument("--mask_entity", action="store_true")
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--dot", action="store_true")
    parser.add_argument("--K", type=int, default=1)
    parser.add_argument("--Q", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--na_rate", type=int, default=0)
    parser.add_argument("--eval_ways", default="5,6,7,8,9")
    parser.add_argument("--test_iter", type=int, default=1000)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=5530045)
    parser.add_argument("--strict_load", action="store_true")
    parser.add_argument("--output_csv", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_torch(args.seed)
    args.eval_ways = [int(x) for x in args.eval_ways.split(",") if x.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.sentence_encoder, relation_encoder = build_sentence_encoder(args)
    model = build_model(args, args.sentence_encoder, relation_encoder)
    model.to(device)
    load_checkpoint_flexible(model, args.load_ckpt, device, strict=args.strict_load)
    model.eval()

    rows, keys = evaluate(model, args, device)
    print_rows(rows, keys)
    if args.output_csv:
        write_csv(args.output_csv, rows, keys)


if __name__ == "__main__":
    main()
