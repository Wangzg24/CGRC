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


# Use a fixed random seed to ensure the same result every time.
def setseed():
    seed = int(np.random.uniform(0, 1) * 10000000)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    return seed


def seed_torch(seed=1234):
    random.seed(seed)  # python seed
    os.environ['PYTHONHASHSEED'] = str(
        seed) 
    np.random.seed(
        seed) 
    torch.manual_seed(seed)  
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
        raise NotImplementedError("This no-edit diagnostic script currently supports --model protoorg.")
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
    """Pick the sentence/global representation without assuming return length.

    BERTSentenceEncoder variants in this codebase may return:
      - a single Tensor when cat_entity_rep=False;
      - (head, tail, local, global) when cat_entity_rep=True;
      - longer tuples if a transformer wrapper appends extra tensors.

    Protoorg uses the fourth item as global representation when it exists.
    """
    if isinstance(encoder_out, (tuple, list)):
        if len(encoder_out) >= 4:
            return encoder_out[3]
        if len(encoder_out) >= 1:
            return encoder_out[-1]
        raise ValueError("sentence_encoder returned an empty tuple/list.")
    return encoder_out


def encode_proto_logits(model, support, query, label, way, shot, args):
    """Compute standard Proto logits outside protoorg.forward.

    This intentionally avoids modifying or calling protoorg.forward(), whose
    encoder-unpack convention may differ across your local/server versions.
    """
    support_out = model.sentence_encoder(support)
    query_out = model.sentence_encoder(query)
    support_rep = pick_sentence_rep(support_out)
    query_rep = pick_sentence_rep(query_out)

    hidden_size = support_rep.size(-1)
    batch_size = support_rep.size(0) // (way * shot)
    total_q = label.numel() // batch_size

    support = support_rep.view(batch_size, way, shot, hidden_size).mean(dim=2)
    query = query_rep.view(batch_size, total_q, hidden_size)

    if args.dot:
        logits = (support.unsqueeze(1) * query.unsqueeze(2)).sum(dim=-1)
    else:
        logits = -((support.unsqueeze(1) - query.unsqueeze(2)) ** 2).sum(dim=-1)

    pred = logits.view(-1, way).argmax(dim=-1)
    return logits, pred


def forward_batch_noedit(model, batch, args, way, device):
    if args.pair:
        raise NotImplementedError("Pair mode is not implemented for no-edit motivation diagnostics.")

    support, query, label, rel_text, support_h, support_t, query_h, query_t = batch
    support = move_dict_to_device(support, device)
    query = move_dict_to_device(query, device)
    label = label.to(device)
    logits, pred = encode_proto_logits(model, support, query, label, way, args.K, args)
    return logits, pred, label


def metric_from_logits(logits, labels, tail_tau=0.5):
    if logits.dim() == 2:
        logits = logits.unsqueeze(0)

    B, NQ, N = logits.size()
    labels = labels.view(B, NQ).long()
    valid = (labels >= 0) & (labels < N)
    if valid.sum().item() == 0:
        raise ValueError("No valid query labels. Check N/Q/na_rate settings.")

    safe_labels = labels.clamp(min=0, max=N - 1)
    pos = logits.gather(2, safe_labels.unsqueeze(-1)).squeeze(-1)
    neg_mask = torch.ones_like(logits, dtype=torch.bool)
    neg_mask.scatter_(2, safe_labels.unsqueeze(-1), False)
    neg_values = logits.masked_select(neg_mask).view(B, NQ, N - 1)

    mean_neg = neg_values.mean(dim=-1)
    hard_neg = neg_values.max(dim=-1)[0]
    margin = pos - hard_neg

    neg_center = neg_values - neg_values.mean(dim=-1, keepdim=True)
    tail_radius = float(tail_tau) * (
        torch.logsumexp(neg_center / float(tail_tau), dim=-1)
        - math.log(float(N - 1))
    )

    pred = logits.argmax(dim=-1)
    acc = pred.eq(safe_labels).float()

    valid_flat = valid.view(-1)
    return {
        "acc": acc.reshape(-1)[valid_flat],
        "pos": pos.reshape(-1)[valid_flat],
        "mean_neg": mean_neg.reshape(-1)[valid_flat],
        "hard_neg": hard_neg.reshape(-1)[valid_flat],
        "margin": margin.reshape(-1)[valid_flat],
        "tail_radius": tail_radius.reshape(-1)[valid_flat],
    }


def append_metrics(metric_lists, metrics):
    for key, value in metrics.items():
        metric_lists[key].append(value.detach().cpu())


def summarize_metric_lists(metric_lists):
    row = OrderedDict()
    for key in ["acc", "pos", "mean_neg", "hard_neg", "margin", "tail_radius"]:
        values = torch.cat(metric_lists[key], dim=0).float()
        row[key] = float(values.mean().item())
    return row


def evaluate_independent(model, args, device):
    rows = []
    for way in args.eval_ways:
        loader = make_loader(args, way)
        metric_lists = defaultdict(list)
        with torch.no_grad():
            for _ in range(args.test_iter):
                batch = next(loader)
                logits, pred, labels = forward_batch_noedit(model, batch, args, way, device)
                metrics = metric_from_logits(logits, labels, tail_tau=args.tail_tau)
                append_metrics(metric_lists, metrics)
        row = summarize_metric_lists(metric_lists)
        row["way"] = way
        rows.append(row)
    return rows


def evaluate_nested(model, args, device):
    """Fixed max-way episode, then add negatives to form nested sub-ways."""
    max_way = max(args.eval_ways)
    loader = make_loader(args, max_way)
    metric_lists = {way: defaultdict(list) for way in args.eval_ways}

    with torch.no_grad():
        for _ in range(args.test_iter):
            batch = next(loader)
            logits, _, labels = forward_batch_noedit(model, batch, args, max_way, device)
            B, NQ, N = logits.size()
            labels = labels.view(B, NQ).long()

            for b in range(B):
                for q in range(NQ):
                    y = int(labels[b, q].item())
                    if y < 0 or y >= max_way:
                        continue
                    negs = [c for c in range(max_way) if c != y]
                    for way in args.eval_ways:
                        cols = [y] + negs[: way - 1]
                        sub_logits = logits[b:b + 1, q:q + 1, cols]
                        sub_label = torch.zeros(1, dtype=torch.long, device=device)
                        metrics = metric_from_logits(sub_logits, sub_label, tail_tau=args.tail_tau)
                        append_metrics(metric_lists[way], metrics)

    rows = []
    for way in args.eval_ways:
        row = summarize_metric_lists(metric_lists[way])
        row["way"] = way
        rows.append(row)
    return rows


def slope_vs_extreme_axis(rows, key):
    x = np.asarray([math.sqrt(2.0 * math.log(float(row["way"] - 1))) for row in rows], dtype=np.float64)
    y = np.asarray([row[key] for row in rows], dtype=np.float64)
    if len(x) < 2:
        return float("nan")
    return float(np.polyfit(x, y, deg=1)[0])


def print_rows(title, rows):
    print("")
    print(title)
    print("way,acc,pos,mean_neg,hard_neg,margin,tail_radius")
    for row in rows:
        print(
            "%d,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f"
            % (
                row["way"],
                100.0 * row["acc"],
                row["pos"],
                row["mean_neg"],
                row["hard_neg"],
                row["margin"],
                row["tail_radius"],
            )
        )
    print("slope_hard_neg,%.6f" % slope_vs_extreme_axis(rows, "hard_neg"))
    print("slope_margin,%.6f" % slope_vs_extreme_axis(rows, "margin"))
    print("slope_tail_radius,%.6f" % slope_vs_extreme_axis(rows, "tail_radius"))
    print("drop_first_to_last,%.4f" % (100.0 * (rows[0]["acc"] - rows[-1]["acc"])))


def write_csv(path, mode, rows):
    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["mode", "way", "acc", "pos", "mean_neg", "hard_neg", "margin", "tail_radius"],
        )
        if not file_exists:
            writer.writeheader()
        for row in rows:
            out = dict(row)
            out["mode"] = mode
            writer.writerow(out)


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
    parser.add_argument("--tail_tau", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--strict_load", action="store_true")
    parser.add_argument("--nested", action="store_true")
    parser.add_argument("--no_independent", action="store_true")
    parser.add_argument("--output_csv", default="")
    return parser.parse_args()


def main(seed):
    seed_torch(seed)

    args = parse_args()
    args.eval_ways = [int(x) for x in args.eval_ways.split(",") if x.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.sentence_encoder, relation_encoder = build_sentence_encoder(args)
    model = build_model(args, args.sentence_encoder, relation_encoder)
    model.to(device)
    load_checkpoint_flexible(model, args.load_ckpt, device, strict=args.strict_load)
    model.eval()

    if not args.no_independent:
        rows = evaluate_independent(model, args, device)
        print_rows("independent_cross_way_eval", rows)
        if args.output_csv:
            write_csv(args.output_csv, "independent", rows)

    if args.nested:
        rows = evaluate_nested(model, args, device)
        print_rows("nested_from_max_way_diagnostic", rows)
        if args.output_csv:
            write_csv(args.output_csv, "nested", rows)


if __name__ == "__main__":
    seed = setseed()
    main(seed)
