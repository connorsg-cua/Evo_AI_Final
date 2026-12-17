"""Figures and tables for the write-up: results/*.png and results/tables.md.

    python make_figures.py
"""
import collections
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from seeds import SEEDS

R = config.RESULTS_DIR
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
                     "grid.linewidth": 0.8, "savefig.dpi": 200, "savefig.bbox": "tight"})


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def runs(prefix):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(R, f"{prefix}_run*.json")))]


def best_so_far(hist):
    b, out = -np.inf, []
    for h in hist:
        b = max(b, h["fitness"])
        out.append(b)
    return np.array(out)


def _end_labels(ax, items):
    """items: [(x, y, text)]; nudge apart labels that would collide."""
    lo, hi = ax.get_ylim()
    gap = 0.09 * (hi - lo)
    items = sorted(items, key=lambda t: t[1])
    ys = [it[1] for it in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (x, _, txt), y in zip(items, ys):
        ax.text(x, y, txt, color=INK, va="center")


def fig_search(gp_runs, rs_runs):
    n = min(min(len(r["history"]) for r in gp_runs), min(len(r["history"]) for r in rs_runs))
    G = np.stack([best_so_far(r["history"])[:n] for r in gp_runs])
    Rr = np.stack([best_so_far(r["history"])[:n] for r in rs_runs])
    x = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(6.4, 3.7))
    for M, c in ((G, BLUE), (Rr, ORANGE)):
        ax.fill_between(x, M.min(0), M.max(0), color=c, alpha=0.15, linewidth=0)
        ax.plot(x, M.mean(0), color=c, lw=2)
    seed_best = max(h["fitness"] for h in gp_runs[0]["history"][:7])
    ax.axhline(seed_best, color=GRAY, lw=1.2, ls="--")
    ax.text(1, seed_best, "best seed prompt", color=INK2, va="bottom", fontsize=9)
    ax.set_xlim(0, n * 1.25)
    _end_labels(ax, [(n + 1, G.mean(0)[-1], "GP"), (n + 1, Rr.mean(0)[-1], "Random search")])
    ax.set_xlabel("Fitness evaluations")
    ax.set_ylabel("Best training fitness so far")
    ax.set_title(f"Mean of {len(gp_runs)} runs; band = min to max", fontsize=9, color=INK2, loc="left")
    fig.savefig(os.path.join(R, "fig1_gp_vs_random.png"))
    plt.close(fig)


def fig_generations(gp_runs, evo_runs=None):
    gens = min(len(r["generations"]) for r in gp_runs)
    x = np.arange(gens)
    best = np.mean([[g["best"] for g in r["generations"][:gens]] for r in gp_runs], axis=0)
    mean = np.mean([[g["mean"] for g in r["generations"][:gens]] for r in gp_runs], axis=0)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(x, best, color=BLUE, lw=2, marker="o", ms=5)
    ax.plot(x, mean, color=GRAY, lw=1.5, ls="--")
    end_items = [(gens - 1 + 0.2, best[-1], "GA best"), (gens - 1 + 0.2, mean[-1], "GA mean")]
    if evo_runs:
        evo_gens = min(len(r["generations"]) for r in evo_runs)
        xe = np.arange(evo_gens)
        evo_best = np.mean([[g["best"] for g in r["generations"][:evo_gens]] for r in evo_runs], axis=0)
        ax.plot(xe, evo_best, color=AQUA, lw=2, marker="s", ms=5, ls="-")
        end_items.append((evo_gens - 1 + 0.2, evo_best[-1], "EvoPrompt-DE best"))
    max_x = max(gens, evo_gens) if evo_runs else gens
    ax.set_xlim(-0.4, max_x - 1 + 1.6)
    _end_labels(ax, end_items)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Training fitness")
    fig.savefig(os.path.join(R, "fig2_fitness_by_generation.png"))
    plt.close(fig)

    # program structure over generations: size, and share using branching / each context
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0))
    size = np.mean([[g["mean_size"] for g in r["generations"][:gens]] for r in gp_runs], axis=0)
    axes[0].plot(x, size, color=BLUE, lw=2, marker="o", ms=4)
    axes[0].set_ylim(bottom=0)
    axes[0].set_xlabel("Generation")
    axes[0].set_ylabel("Mean program size (slots)")
    items = []
    for key, c, lab in (("uses_role", BLUE, "has role"), ("uses_method", ORANGE, "has method")):
        v = 100 * np.mean([[g[key] for g in r["generations"][:gens]] for r in gp_runs], axis=0)
        axes[1].plot(x, v, color=c, lw=2)
        items.append((gens - 1 + 0.2, v[-1], lab))
    axes[1].set_ylim(0, 105)
    axes[1].set_xlim(-0.4, gens - 1 + max(2.5, 0.7 * gens))
    axes[1].set_xlabel("Generation")
    axes[1].set_ylabel("% of population")
    _end_labels(axes[1], items)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig3_program_structure.png"))
    plt.close(fig)


def fig_heldout(ho):
    systems = ho["synthetic held-out"]
    names = [n for n in systems if "context" not in n]
    vals = [systems[n]["summary"]["fitness"] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y = np.arange(len(names))
    ax.barh(y, vals, color=BLUE)
    for yy, v in zip(y, vals):
        ax.text(v + 0.005, yy, f"{v:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Held-out fitness")
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 1.12 * max(vals))
    fig.savefig(os.path.join(R, "fig4_heldout.png"))
    plt.close(fig)


ROWS = [("fitness", "Fitness"), ("faith", "Faithfulness"), ("neutral", "Neutrality"),
        ("rep", "Representativeness"), ("mean_sim", "Mean label-quote similarity (absolute)*"),
        ("spec", "Specificity"), ("dissent_fit", "Fit to dissenting quote*"),
        ("gold_sim", "Similarity to planted theme*"), ("format_ok", "Length limits met*"), ("valid", "Valid output*")]


def table(systems):
    names = list(systems)
    lines = ["| Measure | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k, lab in ROWS:
        cells = []
        for n in names:
            v = systems[n].get(k)
            cells.append("n/a" if v is None else f"{v:.2f}")
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    lines += ["", "\\* reported, not part of fitness (except that failed outputs score 0 and length "
              "violations cost 0.25)."]
    return "\n".join(lines)


def size_table(systems):
    names = list(systems)
    buckets = ["1", "2-3", "4-6", "7-10"]
    lines = ["| Quotes in group | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for b in buckets:
        cells = [("n/a" if systems[n]["by_size"].get(b) is None else f"{systems[n]['by_size'][b]:.2f}") for n in names]
        lines.append(f"| {b} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def terminal_table(gp_runs):
    """Count how often each seed appears in each slot across the final population."""
    slot_counts = {slot: collections.Counter() for slot in ("role", "task", "method")}
    total = 0
    for r in gp_runs:
        for s in r["generations"][-1]["sexprs"]:
            total += 1
            for part in s.strip("() ").split():
                k, v = part.split("=")
                slot_counts[k][v] += 1
    seed_names = list(SEEDS.keys())
    lines = ["| Seed | Role % | Task % | Method % |", "|---|---|---|---|"]
    for name in seed_names:
        cells = []
        for slot in ("role", "task", "method"):
            n = slot_counts[slot][name]
            cells.append(f"{100 * n / max(total, 1):.0f}%")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    # also show None for role and method
    for slot in ("role", "method"):
        n = total - sum(slot_counts[slot].values())
        lines.append(f"| (none) | {'–' if slot != 'role' else f'{100*n/max(total,1):.0f}%'} | {'–'} | {'–' if slot != 'method' else f'{100*n/max(total,1):.0f}%'} |")
    return "\n".join(lines)


def main():
    md = []
    gp_runs, rs_runs, s = runs("gp"), runs("random"), load("gp_summary.json")
    evo_runs = runs("evoprompt")
    es = load("evoprompt_summary.json")
    if gp_runs and rs_runs and s:
        fig_search(gp_runs, rs_runs)
        fig_generations(gp_runs, evo_runs if evo_runs else None)
        md += ["## Seeds on the training groups (generation 0, run 0)", "",
               table({h["label"]: h["summary"] for h in s["runs"][0]["seeds"]}), "",
               "## GA vs random search (training fitness, same number of evaluations)", "",
               "| Run | GA best | Random best | Evaluations |", "|---|---|---|---|"]
        md += [f"| {x['run']} | {x['gp_best']['fitness']:.3f} | {x['random_best']['fitness']:.3f} | {x['evals']} |"
               for x in s["runs"]]
        md += ["", f"Best GA program: `{s['gp_best_overall']['sexpr']}`", "",
               "## Which fragments survived (final populations, all runs)", "", terminal_table(gp_runs), ""]
    if evo_runs and es:
        md += ["## EvoPrompt-DE training results", "",
               "| Run | Best fitness | Evaluations |", "|---|---|---|"]
        for x in es["runs"]:
            md += [f"| {x['run']} | {x['best']['fitness']:.3f} | {x['evals']} |"]
        md += ["", f"Best EvoPrompt-DE fitness: {es['evoprompt_best_overall']['fitness']:.3f}", ""]
    ho = load("heldout.json")
    if ho:
        fig_heldout(ho)
        for d, systems in ho.items():
            md += [f"## Held-out: {d}", "", table({n: v["summary"] for n, v in systems.items()}), "",
                   f"### Fitness by group size ({d})", "", size_table({n: v["summary"] for n, v in systems.items()}), ""]
    with open(os.path.join(R, "tables.md"), "w") as f:
        f.write("\n".join(md))
    print("Wrote results/tables.md and figures")


if __name__ == "__main__":
    main()
