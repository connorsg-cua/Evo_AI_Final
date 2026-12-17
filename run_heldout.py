"""Final test on held-out synthetic groups GP never saw.
Fresh runs (RUNS_HELDOUT repeats), so lucky training scores don't carry over.

    python run_heldout.py
"""
import asyncio
import json
import os
import time

import config
import gp
import llm
from evaluate import load_groups, fmt, save
from run_evoprompt import FreePrompt, seed_to_free, evaluate_free


def describe(prog, groups):
    """Rendered prompts of a program for a small and a large group, for the write-up."""
    out = []
    small = min(groups, key=lambda g: g["size"])
    large = max(groups, key=lambda g: g["size"])
    for g in (small, large):
        out.append(f"### Group {g['id']} ({g['size']} quotes)\n\n```\n"
                   f"{prog.render(g)}\n```\n")
    return "\n".join(out)


async def main():
    # Load GA and random-search results
    with open(os.path.join(config.RESULTS_DIR, "gp_summary.json")) as f:
        s = json.load(f)
    gp_best = seed_to_free(gp.from_sexpr(s["gp_best_overall"]["sexpr"]))
    rs_best = seed_to_free(gp.from_sexpr(s["random_best_overall"]["sexpr"]))

    # Load EvoPrompt-DE best (stored as pre/post text)
    evo_prog = None
    evo_path = os.path.join(config.RESULTS_DIR, "evoprompt_summary.json")
    if os.path.exists(evo_path):
        with open(evo_path) as f:
            es = json.load(f)
        b = es.get("evoprompt_best_overall", {})
        if b.get("pre") is not None:
            evo_prog = FreePrompt(b["pre"], b.get("post", ""))

    # Build systems dict: seeds + GA best + random best + EvoPrompt best (if available)
    systems = {name: seed_to_free(sp) for name, sp in gp.seeds().items()}
    systems["GP best"] = gp_best
    systems["Random-search best"] = rs_best
    if evo_prog is not None:
        systems["EvoPrompt-DE best"] = evo_prog

    groups = load_groups("heldout")
    t0 = time.time()
    print(f"\nheld-out synthetic: {len(groups)} groups x {config.RUNS_HELDOUT} runs")
    res = await asyncio.gather(*(evaluate_free(prog, groups, runs=config.RUNS_HELDOUT, keep_outputs=True)
                                 for prog in systems.values()))
    out = {"synthetic held-out": {}}
    for name, r in zip(systems, res):
        prog = systems[name]
        entry = {"sexpr": prog.sexpr(), **r}
        out["synthetic held-out"][name] = entry
        print(f"  {name:<34} {fmt(r['summary'])}")
    save(out, "heldout.json")

    # Write best program examples
    best_prog = systems.get("EvoPrompt-DE best") or systems["GP best"]
    best_name = "EvoPrompt-DE best" if evo_prog is not None else "GP best"
    with open(os.path.join(config.RESULTS_DIR, "best_program_examples.md"), "w") as f:
        f.write(f"# Best evolved program ({best_name})\n\n`{best_prog.sexpr()}`\n\n"
                + describe(best_prog, groups))
    print(f"\n{llm.STATS['calls']} LLM calls, {time.time() - t0:.0f}s. Saved results/heldout.json")


if __name__ == "__main__":
    asyncio.run(main())
