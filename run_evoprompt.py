"""EvoPrompt-DE experiment: LLM implements differential evolution over prompts.

Follows the EvoPrompt-DE four-step procedure (Guo et al., 2024):
  1. Identify the different parts between Prompt 1 and Prompt 2
  2. Randomly mutate the different parts
  3. Combine with Prompt 3 (the base), selectively replacing parts
  4. Cross over the result with a basic prompt to produce the final child

Three parents are selected per child (base + two donors), all via tournament.
The basic prompt used in step 4 is the simplest seed (SynodAI task only).
No fitness scores are shown to the LLM — selection pressure comes entirely
from tournament selection before the LLM call.

The child prompt uses [QUOTES] on its own line to mark where numbered quotes
will be inserted. Fitness function and data identical to run_gp.py.

    python run_evoprompt.py
"""
import asyncio
import hashlib
import random
import re
import statistics
import time

import config
import gp
import llm
import metrics
import numpy as np
from evaluate import load_groups, fmt, save
from seeds import SEEDS, REQUIRED

# Step 1+2: identify differences between two donor prompts and mutate them
DE_STEP1_PROMPT = """\
You are helping optimize a prompt for labeling themes in group discussions.

Identify the key differences between these two prompts — focus on differences \
in role, task framing, instructions, and constraints. Then propose mutated \
versions of those differences that might produce better theme labels: more \
faithful to participants' words, more neutral, fitting all quotes, and specific \
to this group rather than generic.

Prompt 1:
---
{prompt_1}
---

Prompt 2:
---
{prompt_2}
---

List the differences and your mutated versions clearly."""

# Step 3: apply mutated differences to the base prompt
DE_STEP2_PROMPT = """\
You are helping optimize a prompt for labeling themes in group discussions.

Below is a base prompt and a set of proposed changes. Rewrite the base prompt \
by selectively incorporating the proposed changes where they would improve it.

Base prompt:
---
{prompt_3}
---

Proposed changes:
---
{diff}
---

Output the rewritten prompt only, with no explanation."""

# Step 4: crossover with basic prompt, output final
DE_STEP3_PROMPT = """\
You are helping optimize a prompt for labeling themes in group discussions.

Cross over the following evolved prompt with the basic prompt below. Keep the \
best elements of each — the evolved prompt's specificity and structure, the \
basic prompt's simplicity where the evolved version is redundant.

Evolved prompt:
---
{evolved}
---

Basic prompt:
---
{basic_prompt}
---

Use the token [QUOTES] on its own line to mark where the numbered quotes will \
be inserted. Do not include the quotes, the JSON format line, or any explanation \
— output only the final prompt text bracketed with <prompt> and </prompt>."""


class FreePrompt:
    """A free-form prompt produced by the LLM crossover operator."""

    def __init__(self, pre, post):
        self.pre = pre.strip()
        self.post = post.strip()

    def render(self, group):
        quotes = "\n".join(f"{i+1}. {q}" for i, q in enumerate(group["quotes"]))
        parts = [p for p in (self.pre, quotes, self.post, REQUIRED["format"]) if p]
        return "\n\n".join(parts)

    def sexpr(self):
        preview = (self.pre[:60] + "...") if len(self.pre) > 60 else self.pre
        return f"(free: {preview!r})"

    def size(self):
        return len(self.pre.split()) + len(self.post.split())

    def copy(self):
        return FreePrompt(self.pre, self.post)


def seed_to_free(seed_program):
    """Convert a slot-based seed Program to a FreePrompt."""
    pre_parts, post_parts = [], []
    if seed_program.role:
        pre_parts.append(SEEDS[seed_program.role]["Role"])
    if seed_program.task:
        pre_parts.append(SEEDS[seed_program.task]["Task"])
    if seed_program.method:
        post_parts.append(SEEDS[seed_program.method]["Method"])
    return FreePrompt("\n\n".join(pre_parts), "\n\n".join(post_parts))


def _extract(raw, fallback):
    """Extract prompt text from <prompt>...</prompt> tags, then try [QUOTES] fallback."""
    m = re.search(r"<prompt>(.*?)</prompt>", raw, re.S)
    if m:
        text = m.group(1).strip()
        if "[QUOTES]" in text:
            parts = text.split("[QUOTES]", 1)
            return FreePrompt(parts[0], parts[1])
        return FreePrompt(text, "")
    if "[QUOTES]" in raw:
        parts = raw.split("[QUOTES]", 1)
        return FreePrompt(parts[0], parts[1])
    return fallback.copy()


async def llm_crossover(pi, donor1, donor2, best_prog, group):
    """EvoPrompt-DE: three-call differential evolution.

    Call 1 (steps 1+2): identify differences between donor1 and donor2, mutate them.
                        → F(b - c)
    Call 2 (step 3):    apply mutated differences to best_prog (current best).
                        → y = a + F(b - c)
    Call 3 (step 4):    crossover y with pi (current individual), output final.
                        → p'i
    """
    # Step 1+2: diff and mutate (b - c, then mutate)
    diff = await llm.chat(
        DE_STEP1_PROMPT.format(
            prompt_1=donor1.render(group),
            prompt_2=donor2.render(group),
        ),
        temperature=0.8, max_tokens=600,
    )
    if not diff:
        return pi.copy()

    # Step 3: combine mutated diff with current best prompt (a + F(b-c))
    evolved = await llm.chat(
        DE_STEP2_PROMPT.format(
            prompt_3=best_prog.render(group),
            diff=diff,
        ),
        temperature=0.8, max_tokens=600,
    )
    if not evolved:
        return pi.copy()

    # Step 4: crossover evolved with pi (current individual)
    final = await llm.chat(
        DE_STEP3_PROMPT.format(
            evolved=evolved,
            basic_prompt=pi.render(group),
        ),
        temperature=0.8, max_tokens=800,
    )
    if not final:
        return pi.copy()
    return _extract(final, pi)


async def label_group(prog, g):
    obj, _ = await llm.chat_json(prog.render(g), tag="label")
    return metrics.parse_output(obj)


async def evaluate_free(prog, groups, runs=1, keep_outputs=False):
    all_runs = await asyncio.gather(*[
        asyncio.gather(*(label_group(prog, g) for g in groups))
        for _ in range(runs)
    ])
    per_group = {g["id"]: [] for g in groups}
    outputs = {g["id"]: [] for g in groups}
    by_scen = {}
    for g in groups:
        by_scen.setdefault(g["scenario"], []).append(g)
    for run_outs in all_runs:
        run_out = {g["id"]: o for g, o in zip(groups, run_outs)}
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
            vals = [s[k] for s in ss if s.get(k) is not None]
            row[k] = float(np.mean(vals)) if vals else None
        if keep_outputs:
            row["outputs"] = outputs[g["id"]]
        rows.append(row)
    return {"summary": metrics.aggregate(rows), "per_group": rows}


class Evaluator:
    def __init__(self, groups):
        self.groups, self.cache, self.history = groups, {}, []

    def key(self, prog):
        text = "\x00".join(prog.render(g) for g in self.groups)
        return hashlib.sha1(text.encode()).hexdigest()

    async def fitness_many(self, progs, labels=None):
        new = {}
        for p in progs:
            k = self.key(p)
            if k not in self.cache and k not in new:
                new[k] = p
        res = await asyncio.gather(*(evaluate_free(p, self.groups) for p in new.values()))
        for (k, p), r in zip(new.items(), res):
            self.cache[k] = r["summary"]
            self.history.append({
                "eval": len(self.history) + 1,
                "fitness": r["summary"]["fitness"],
                "summary": r["summary"],
                "size": p.size(),
                "sexpr": p.sexpr(),
                "pre": p.pre,
                "post": p.post,
                "label": (labels or {}).get(id(p)),
            })
        return [self.cache[self.key(p)]["fitness"] for p in progs]

    @property
    def evals(self): return len(self.history)

    def best(self): return max(self.history, key=lambda h: h["fitness"])


async def run_evoprompt(train, rng, run_id):
    ev = Evaluator(train)
    seed_programs = gp.seeds()

    # Initial population: same structure as run_gp.py
    # 7 seeds + 7 mutants + 6 random, all converted to FreePrompts
    pop = []
    labels = {}
    for name, sp in seed_programs.items():
        fp = seed_to_free(sp)
        labels[id(fp)] = name
        pop.append(fp)
    pop += [seed_to_free(gp.mutate(rng, sp)) for sp in seed_programs.values()]
    pop += [seed_to_free(p) for p in gp.ramped(rng, config.POP_SIZE - len(pop))]

    gens = []
    fits = None
    for gen in range(config.GENERATIONS + 1):
        if gen > 0:
            order = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
            best_prog = pop[order[0]]  # current best = Prompt 3 (a in DE)

            # generate one child p'i for each pi in the population
            async def make_child(i):
                pi = pop[i]
                others = [j for j in range(len(pop)) if j != i]
                j1, j2 = rng.sample(others, 2)
                g = rng.choice(train)
                return await llm_crossover(pi, pop[j1], pop[j2], best_prog, g)

            children = await asyncio.gather(*(make_child(i) for i in range(len(pop))))
            child_fits = await ev.fitness_many(children)

            # greedy update: keep better of pi or p'i
            nxt = []
            for pi, fi, pc, fc in zip(pop, fits, children, child_fits):
                nxt.append(pc if fc > fi else pi.copy())
            pop = nxt
            fits = [max(fi, fc) for fi, fc in zip(fits, child_fits)]

        t0 = time.time()
        fits = await ev.fitness_many(pop, labels if gen == 0 else None)
        bi = max(range(len(pop)), key=lambda i: fits[i])
        rec = {
            "gen": gen, "evals": ev.evals,
            "best": fits[bi], "mean": statistics.mean(fits),
            "best_pre": pop[bi].pre, "best_post": pop[bi].post,
        }
        gens.append(rec)
        print(f"  [run {run_id}] gen {gen:2d}: best={rec['best']:.3f} "
              f"mean={rec['mean']:.3f} evals={ev.evals} ({time.time()-t0:.0f}s)")
        save({"generations": gens, "history": ev.history}, f"evoprompt_run{run_id}.json")
    return ev


async def main():
    train = load_groups("train")
    t0 = time.time()
    print(f"EvoPrompt-DE | {config.GP_RUNS} runs | pop={config.POP_SIZE} "
          f"gens={config.GENERATIONS} | {len(train)} training groups")
    runs = []
    for r in range(config.GP_RUNS):
        ev = await run_evoprompt(train, random.Random(config.SEED + 100 * r), r)
        runs.append({"run": r, "best": ev.best(), "evals": ev.evals,
                     "seeds": [h for h in ev.history if h["label"]]})

    overall = max((x["best"] for x in runs), key=lambda h: h["fitness"])
    save({"runs": runs, "evoprompt_best_overall": overall,
          "seconds": time.time() - t0}, "evoprompt_summary.json")

    print("\nSeed scores (generation 0, run 0):")
    for h in runs[0]["seeds"]:
        print(f"  {h['label']:<28} fitness={h['fitness']:.3f}")
    for x in runs:
        print(f"Run {x['run']}: best={x['best']['fitness']:.3f}")
    print(f"\nBest evolved prompt (pre-section):\n{overall['pre']}")
    print(f"\n{time.time()-t0:.0f}s total")


if __name__ == "__main__":
    asyncio.run(main())
