"""The four criteria. 

faithfulness       share of the label's content words that appear (stemmed) in the quotes.
                   Neutral "describing" words (participants, express, concern...) are allowed.
neutrality         1 if the label adds no evaluative words the quotes don't use, 0.5 if one, 0 if more.
representativeness how well the label fits the LEAST-fitting quote relative to the average quote
                   (embedding similarity, min / mean). 1 = fits every quote about equally.
                   For one-quote groups it is 1.
specificity        share of the group's quotes whose most similar label, among all labels in
                   the same conversation, is their own group's label.
Also reported (not in fitness): dissent_fit (fit to the planted dissenting quote relative to the
others), gold_sim (similarity to the planted theme), format_ok (length limits respected).
"""
import re

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import config
import embed

_stem = PorterStemmer().stem
META = set("""participant participants speaker speakers people person members member quote quotes comment
comments group groups express expresses expressed expressing share shares shared sharing describe
describes described theme themes topic topics view views perspective perspectives concern concerns
desire desires hope hopes feel feels feeling feelings experience experiences reflect reflects
highlight highlights note notes raise raises raised voice voices voiced mention mentions mentioned
say says said others other some many one two several also including include includes while among
across different various range both overall need needs wish wishes want wants way ways sense
regarding related relating around within""".split())
EVALUATIVE = set("""good bad great poor positive negative important crucial vital essential critical troubling
troubled worrying worrisome alarming problematic harmful beneficial valuable admirable commendable
inspiring inspirational encouraging disappointing unfortunate unfortunately sadly rightly wrongly
should must failure failing fails failed success successful effective ineffective inadequate adequate
appropriate inappropriate misguided naive legitimate valid invalid unfair unjust healthy unhealthy
toxic broken meaningful vibrant beautiful wonderful terrible awful excellent praiseworthy laudable
regrettable dangerous irresponsible genuine authentic superficial shallow profound remarkable
deeply flawed""".split())
_STEM_EVAL = {_stem(w) for w in EVALUATIVE}


def words(text):
    return re.findall(r"[a-z][a-z'\-]*", text.lower())


def stems(text):
    return {_stem(w) for w in words(text)}


def parse_output(obj):
    if not isinstance(obj, dict):
        return None
    name = str(obj.get("theme") or "").strip()
    desc = str(obj.get("description") or "").strip()
    if not name:
        return None
    return {"theme": name, "description": desc}


def faithfulness(out_text, quote_stems):
    content = [w for w in words(out_text) if w not in ENGLISH_STOP_WORDS and w not in META and len(w) > 2]
    if not content:
        return 1.0
    return sum(_stem(w) in quote_stems for w in content) / len(content)


def neutrality(out_text, quote_stems):
    added = {_stem(w) for w in words(out_text)} & _STEM_EVAL - quote_stems
    return 1.0 if not added else (0.5 if len(added) == 1 else 0.0)


def format_ok(o):
    n, d = len(o["theme"].split()), len(o["description"].split())
    return n <= config.NAME_MAX_WORDS and config.DESC_MIN_WORDS <= d <= config.DESC_MAX_WORDS


def score_scenario(groups, outputs):
    """groups: list of groups from ONE conversation; outputs: parsed outputs (or None), same order.
    Returns one score dict per group."""
    texts = [f"{o['theme']}. {o['description']}" if o else "" for o in outputs]
    quotes = [q for g in groups for q in g["quotes"]]
    owner = [gi for gi, g in enumerate(groups) for _ in g["quotes"]]
    golds = [f"{g.get('gold_name', '')}. {g.get('gold_description', '')}" for g in groups]
    E = embed.embed(texts + quotes + golds)
    Eo, Eq, Eg = E[:len(texts)], E[len(texts):len(texts) + len(quotes)], E[len(texts) + len(quotes):]
    S = Eq @ Eo.T                          # quote x label similarity
    valid_cols = np.array([o is not None for o in outputs])
    S_masked = np.where(valid_cols[None, :], S, -np.inf)
    best = S_masked.argmax(axis=1)

    res = []
    for gi, (g, o) in enumerate(zip(groups, outputs)):
        if o is None:
            res.append({"valid": 0.0, "faith": 0.0, "neutral": 0.0, "rep": 0.0, "mean_sim": None,
                        "spec": 0.0, "format_ok": 0.0, "fitness": 0.0, "dissent_fit": None, "gold_sim": None})
            continue
        qi = [i for i, w in enumerate(owner) if w == gi]
        q_stems = stems(" ".join(g["quotes"]))
        sims = S[qi, gi]
        if len(qi) == 1:
            rep = 1.0
        else:
            m = float(np.mean(sims))
            rep = float(np.clip(np.min(sims) / m, 0, 1)) if m > 1e-9 else 0.0
        d = g.get("dissent_index")
        dissent_fit = None
        if d is not None and len(qi) > 1:
            others = np.delete(sims, d)
            dissent_fit = float(sims[d] / np.mean(others)) if np.mean(others) > 1e-9 else 0.0
        r = {
            "valid": 1.0,
            "faith": faithfulness(texts[gi], q_stems),
            "neutral": neutrality(texts[gi], q_stems),
            "rep": rep,
            "mean_sim": float(np.mean(sims)),
            "spec": float(np.mean(best[qi] == gi)),
            "format_ok": float(format_ok(o)),
            "dissent_fit": dissent_fit,
            "gold_sim": float(Eg[gi] @ Eo[gi]) if g.get("gold_name") else None,
        }
        r["fitness"] = (config.W_FAITH * r["faith"] + config.W_NEUTRAL * r["neutral"] + config.W_REP * r["rep"]
                        + config.W_SPEC * r["spec"] - config.FORMAT_PENALTY * (1 - r["format_ok"]))
        res.append(r)
    return res


KEYS = ["fitness", "faith", "neutral", "rep", "mean_sim", "spec", "valid", "format_ok", "dissent_fit", "gold_sim"]
SIZE_BUCKETS = [("1", 1, 1), ("2-3", 2, 3), ("4-6", 4, 6), ("7-10", 7, 10)]


def aggregate(rows):
    """rows: per-group score dicts that also carry 'size'."""
    out = {}
    for k in KEYS:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
        out[k + "_sd"] = float(np.std(vals)) if vals else None
    out["by_size"] = {}
    for name, lo, hi in SIZE_BUCKETS:
        vals = [r["fitness"] for r in rows if lo <= r["size"] <= hi]
        out["by_size"][name] = float(np.mean(vals)) if vals else None
    out["n_groups"] = len(rows)
    return out
