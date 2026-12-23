#!/usr/bin/env python3
"""Split, shuffle, and stratify a chat or text JSONL dataset.

Reads one JSONL file, shuffles deterministically, and writes
train/val/test JSONL files. Proportions are configurable. Rows that share a
group key (same speaker, document, source conversation) can be kept in one
split with ``--group-by`` to avoid leakage.

Usage:
  split_dataset.py dataset.jsonl --outdir splits/
  split_dataset.py dataset.jsonl --outdir splits/ --ratios 0.8 0.1 0.1
  split_dataset.py dataset.jsonl --outdir splits/ --stratify metadata.category
  split_dataset.py dataset.jsonl --outdir splits/ --group-by metadata.doc_id
  split_dataset.py dataset.jsonl --outdir splits/ --seed 42
"""
import argparse
import json
import pathlib
import random


def get_nested(row, dotted):
    """Read a dotted key path from a row, or return None."""
    if row is None:
        return None
    cur = row
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def split_counts(n, ratios):
    """Return (n_train, n_val, n_test) for n rows and ratios."""
    tr, va, te = ratios
    n_tr = int(n * tr + 0.5)
    n_va = int(n * va + 0.5)
    if n_tr + n_va > n:
        n_va = max(0, n - n_tr)
    n_te = n - n_tr - n_va
    if te == 0 and n_te:
        if tr >= va:
            n_tr += n_te
        else:
            n_va += n_te
        n_te = 0
    return n_tr, n_va, n_te


def split_stratified(rows, ratios, key, rng):
    """Split rows per stratum so each split mirrors the class balance."""
    buckets = {"train": [], "val": [], "test": []}
    groups = {}
    for r in rows:
        k = json.dumps(get_nested(r, key), sort_keys=True)
        groups.setdefault(k, []).append(r)
    for grp in groups.values():
        rng.shuffle(grp)
        n_tr, n_va, _ = split_counts(len(grp), ratios)
        buckets["train"] += grp[:n_tr]
        buckets["val"] += grp[n_tr:n_tr + n_va]
        buckets["test"] += grp[n_tr + n_va:]
    return buckets


def split_grouped(rows, ratios, key, rng):
    """Split whole groups into buckets, balancing total row counts."""
    groups = {}
    for r in rows:
        k = json.dumps(get_nested(r, key), sort_keys=True)
        groups.setdefault(k, []).append(r)
    keys = list(groups)
    rng.shuffle(keys)
    buckets = {"train": [], "val": [], "test": []}
    targets = dict(zip(("train", "val", "test"), ratios))
    total = len(rows)
    for k in keys:
        grp = groups[k]
        size = len(grp)
        best = max(
            ("train", "val", "test"),
            key=lambda name: targets[name] - len(buckets[name]) / max(total, 1),
        )
        if size > total * max(ratios):
            best = "train"
        buckets[best] += grp
    return buckets


def split_random(rows, ratios, rng):
    """Plain shuffle and slice split."""
    rng.shuffle(rows)
    n_tr, n_va, _ = split_counts(len(rows), ratios)
    return {
        "train": rows[:n_tr],
        "val": rows[n_tr:n_tr + n_va],
        "test": rows[n_tr + n_va:],
    }


def main():
    """Parse arguments, split the input rows, and write split files."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.8, 0.1, 0.1],
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=42)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--stratify", metavar="KEY",
                      help="dotted path (e.g. metadata.category) to "
                           "stratify by")
    mode.add_argument("--group-by", metavar="KEY",
                      help="dotted path of a group id; rows sharing it stay "
                           "in one split (leakage control)")
    args = ap.parse_args()

    tr, va, te = args.ratios
    if abs(tr + va + te - 1.0) > 1e-6:
        raise SystemExit("ratios must sum to 1.0")

    rows = [json.loads(line)
            for line in pathlib.Path(args.input).open(encoding="utf-8")
            if line.strip()]
    rng = random.Random(args.seed)
    if args.stratify:
        buckets = split_stratified(rows, args.ratios, args.stratify, rng)
    elif args.group_by:
        buckets = split_grouped(rows, args.ratios, args.group_by, rng)
    else:
        buckets = split_random(rows, args.ratios, rng)

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for name, grp in buckets.items():
        rng.shuffle(grp)
        p = outdir / f"dataset-{name}.jsonl"
        with p.open("w", encoding="utf-8") as f:
            for r in grp:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(grp)} -> {p}")


if __name__ == "__main__":
    main()
