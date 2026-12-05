"""Run profiling or evaluation independently on local ScienceQA data."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from metrics import vde, gw
from models import Clip, Siglip, visual_features
from scienceqa import load_image_from_cell, sample_ids, parse_answer, read_data


def profile(args, backend, data, layers):
    records = []
    for seed in args.seeds:
        ids = sample_ids(args.model, seed, args.samples)
        z = defaultdict(list)
        u = []
        for i in tqdm(ids, desc=f"seed {seed}"):
            row = data.iloc[i]
            image = load_image_from_cell(row.image)
            for key, value in visual_features(backend, image, layers, args.exclude_cls):
                z[key].append(value)
            if args.gw:
                u.append(backend.text(row))
        arrays = {f"{k}_{s}": np.stack(x) for (k, s), x in z.items()}
        if args.gw:
            arrays["text"] = np.stack(u)
        np.savez(args.out / f"{seed}.npz", sample_ids=ids, **arrays)
        for layer in layers:
            rec = dict(model=args.model, seed=seed, layer=layer, n=len(ids))
            for stage in ("pre", "post"):
                x = arrays[f"{layer}_{stage}"]
                raw, normalized = vde(x)
                rec["raw_" + stage] = raw
                rec["vde_" + stage] = normalized
                if args.gw:
                    rec["gw_" + stage] = gw(x, arrays["text"],
                                            10 if args.model == "siglip" else 20, "cuda")
            records.append(rec)
    df = pd.DataFrame(records)
    df.to_csv(args.out / "profiles.csv", index=False)
    for stage in ("pre", "post"):
        print(stage, df.groupby("layer")["vde_" + stage].mean().nlargest(3))


def evaluate(args, backend, data, layers):
    records = []
    for layer in layers:
        correct = fails = 0
        with (args.out / f"predictions_{layer}.csv").open("x", newline="", encoding="utf8") as file:
            writer = csv.writer(file)
            writer.writerow(["row_id", "output", "prediction", "target", "correct"])
            for i in tqdm(range(args.limit), desc=f"label {layer}"):
                row = data.iloc[i]
                raw = backend.generate(load_image_from_cell(row.image), row, layer)
                pred = parse_answer(raw, len(row.choices))
                target = chr(65 + int(row.answer))
                correct += pred == target
                fails += not pred
                writer.writerow([i, raw, pred, target, int(pred == target)])
        records.append(dict(model=args.model, layer=layer, correct=correct,
                            total=args.limit, parse_fail=fails))
        pd.DataFrame(records).to_csv(args.out / "accuracy.csv", index=False)
        print(records[-1])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["profile", "evaluate", "smoke"])
    p.add_argument("model", choices=["siglip", "clip"])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tower", help="Local SigLIP checkpoint override")
    p.add_argument("--parquet", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", nargs="+", type=int, help="Paper labels. 0 = native evaluation")
    p.add_argument("--samples", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(2026, 2031)))
    p.add_argument("--gw", action="store_true")
    p.add_argument("--exclude-cls", action="store_true", help="Patch-only CLIP profiling and evaluation")
    p.add_argument("--limit", type=int, default=2004)
    args = p.parse_args()
    cls = Siglip if args.model == "siglip" else Clip
    layers = args.layers or list(range(1, cls.depth + 1))
    if args.mode == "smoke":
        layers = [1, cls.depth - 1, cls.depth]
        args.samples, args.seeds, args.limit, args.gw = 4, [2026], 2, True
    if not (2 <= args.samples <= 2004 and 1 <= args.limit <= 2004):
        p.error("Invalid sample count")
    if min(layers) < int(args.mode != "evaluate") or max(layers) > cls.depth:
        p.error("Invalid layer label")
    if len(set(layers)) != len(layers) or len(set(args.seeds)) != len(args.seeds):
        p.error("Duplicate layers or seeds")
    if args.exclude_cls and args.model != "clip":
        p.error("SigLIP has no CLS")
    data = read_data(args.parquet)
    backend = cls(args)
    args.out.mkdir(exist_ok=False, parents=True)
    config = dict(vars(args), labels=layers, retained_blocks=backend.blocks)
    (args.out / "config.json").write_text(json.dumps(config, default=str, indent=2))
    if args.mode != "evaluate":
        profile(args, backend, data.drop(columns="answer"), layers)
    if args.mode != "profile":
        evaluate(args, backend, data, layers + ([0] if args.mode == "smoke" else []))


if __name__ == "__main__":
    main()
