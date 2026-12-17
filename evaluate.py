"""Run a labeling program on a set of groups and score it."""
import asyncio
import json
import os
import numpy as np

import config
import gp
import llm
import metrics


def load_groups(split=None):
    with open(config.SYNTH_PATH) as f:
        gs = json.load(f)
    return [g for g in gs if split is None or g["split"] == split]


async def label_group(tree, g):
    obj, _ = await llm.chat_json(gp.render_prompt(tree, g), tag="label")
    return metrics.parse_output(obj)


async def evaluate_program(tree, groups, runs=1, keep_outputs=False):
    jobs = [(r, g) for r in range(runs) for g in groups]
    outs = await asyncio.gather(*(label_group(tree, g) for _, g in jobs))
    per_group = {g["id"]: [] for g in groups}
    outputs = {g["id"]: [] for g in groups}
    for r in range(runs):
        run_out = dict(zip([g["id"] for g in groups], outs[r * len(groups):(r + 1) * len(groups)]))
        by_scen = {}
        for g in groups:
            by_scen.setdefault(g["scenario"], []).append(g)
        for gs in by_scen.values():
            scores = metrics.score_scenario(gs, [run_out[g["id"]] for g in gs])
            for g, s in zip(gs, scores):
                per_group[g["id"]].append(s)
                outputs[g["id"]].append(run_out[g["id"]])
    rows = []
    for g in groups:
        ss = per_group[g["id"]]
        row = {"id": g["id"], "size": g["size"]}
        for k in metrics.KEYS:
            vals = [s[k] for s in ss if s[k] is not None]
            row[k] = float(np.mean(vals)) if vals else None
        if keep_outputs:
            row["outputs"] = outputs[g["id"]]
        rows.append(row)
    return {"summary": metrics.aggregate(rows), "per_group": rows}


def fmt(s, keys=("fitness", "faith", "neutral", "rep", "spec", "valid", "format_ok", "dissent_fit")):
    out = []
    for k in keys:
        v = s.get(k)
        out.append(f"{k}={v:.3f}" if v is not None else f"{k}=n/a")
    return "  ".join(out)


def save(obj, name):
    with open(os.path.join(config.RESULTS_DIR, name), "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
