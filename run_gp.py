"""Experiment: evolve labeling programs from the four seeds, and compare with random search
given the same number of fitness evaluations. Repeated GP_RUNS times with different seeds.
Fitness uses the synthetic TRAINING groups only.

    python run_gp.py
"""
import asyncio
import hashlib
import random
import statistics
import time

import config
import gp
import llm
from evaluate import load_groups, evaluate_program, fmt, save


class Evaluator:
    """Fitness cache keyed on the prompts a program actually produces for the training
    groups, so programs that differ only in dead code cost nothing. Only cache misses
    count as evaluations."""

    def __init__(self, groups):
        self.groups, self.cache, self.history = groups, {}, []

    def key(self, tree):
        text = "\x00".join(gp.render_prompt(tree, g) for g in self.groups)
        return hashlib.sha1(text.encode()).hexdigest()

    async def fitness_many(self, trees, labels=None):
        new = {}
        for t in trees:
            k = self.key(t)
            if k not in self.cache and k not in new:
                new[k] = t
        res = await asyncio.gather(*(evaluate_program(t, self.groups) for t in new.values()))
        for (k, t), r in zip(new.items(), res):
            self.cache[k] = r["summary"]
            self.history.append({"eval": len(self.history) + 1, "fitness": r["summary"]["fitness"],
                                 "summary": r["summary"], "size": t.size(), "sexpr": t.sexpr(),
                                 "label": (labels or {}).get(id(t))})
        return [self.cache[self.key(t)]["fitness"] for t in trees]

    @property
    def evals(self):
        return len(self.history)

    def best(self):
        return max(self.history, key=lambda h: h["fitness"])


def pop_stats(pop, fits):
    n = len(pop)
    return {
        "mean_size": statistics.mean(t.size() for t in pop),
        "uses_role": sum(t.role is not None for t in pop) / n,
        "uses_method": sum(t.method is not None for t in pop) / n,
    }


async def run_gp(train, rng, run_id):
    ev = Evaluator(train)
    seeds = gp.seeds()
    labels = {}
    pop = []
    for name, t in seeds.items():
        labels[id(t)] = name
        pop.append(t)
    pop += [gp.mutate(rng, t) for t in seeds.values()]
    pop += gp.ramped(rng, config.POP_SIZE - len(pop))
    gens = []
    fits = None
    for g in range(config.GENERATIONS + 1):
        if g > 0:
            order = sorted(range(len(pop)), key=lambda i: fits[i], reverse=True)
            nxt = [pop[i].copy() for i in order[:config.ELITES]]
            while len(nxt) < config.POP_SIZE:
                p1 = gp.tournament(rng, pop, fits, config.TOURNAMENT)
                if rng.random() < config.P_CROSSOVER:
                    child = gp.crossover(rng, p1, gp.tournament(rng, pop, fits, config.TOURNAMENT))
                else:
                    child = gp.mutate(rng, p1)
                nxt.append(child)
            pop = nxt
        t0 = time.time()
        fits = await ev.fitness_many(pop, labels if g == 0 else None)
        bi = max(range(len(pop)), key=lambda i: fits[i])
        rec = {"gen": g, "evals": ev.evals, "best": fits[bi], "mean": statistics.mean(fits),
               "fitnesses": fits, "sexprs": [t.sexpr() for t in pop], "best_sexpr": pop[bi].sexpr(),
               **pop_stats(pop, fits)}
        gens.append(rec)
        print(f"  [run {run_id}] gen {g:2d}: best={rec['best']:.3f} mean={rec['mean']:.3f} "
              f"size={rec['mean_size']:.1f} role={rec['uses_role']:.0%} method={rec['uses_method']:.0%} evals={ev.evals} "
              f"({time.time() - t0:.0f}s)")
        save({"generations": gens, "history": ev.history}, f"gp_run{run_id}.json")
    return ev


async def run_random(train, rng, budget, run_id):
    ev = Evaluator(train)
    seeds = gp.seeds()
    await ev.fitness_many(list(seeds.values()), {id(t): n for n, t in seeds.items()})
    while ev.evals < budget:
        await ev.fitness_many(gp.ramped(rng, min(config.POP_SIZE, budget - ev.evals)))
        save({"history": ev.history}, f"random_run{run_id}.json")
    print(f"  [run {run_id}] random search: {ev.evals} evals, best={ev.best()['fitness']:.3f}")
    save({"history": ev.history}, f"random_run{run_id}.json")
    return ev


async def main():
    train = load_groups("train")
    t0 = time.time()
    print(f"{config.GP_RUNS} runs | pop={config.POP_SIZE} gens={config.GENERATIONS} | "
          f"{len(train)} training groups")
    runs = []
    for r in range(config.GP_RUNS):
        g_ev = await run_gp(train, random.Random(config.SEED + 100 * r), r)
        r_ev = await run_random(train, random.Random(config.SEED + 100 * r + 1), g_ev.evals, r)
        runs.append({"run": r, "gp_best": g_ev.best(), "random_best": r_ev.best(), "evals": g_ev.evals,
                     "seeds": [h for h in g_ev.history if h["label"]]})
    overall = max((x["gp_best"] for x in runs), key=lambda h: h["fitness"])
    overall_rs = max((x["random_best"] for x in runs), key=lambda h: h["fitness"])
    save({"runs": runs, "gp_best_overall": overall, "random_best_overall": overall_rs,
          "llm_calls": llm.STATS, "seconds": time.time() - t0}, "gp_summary.json")

    print("\nTraining fitness of the seeds (generation 0):")
    for h in runs[0]["seeds"]:
        print(f"  {h['label']:<28} {fmt(h['summary'])}")
    for x in runs:
        print(f"Run {x['run']}: GP best {x['gp_best']['fitness']:.3f} | random best {x['random_best']['fitness']:.3f}")
    print(f"\nBest evolved program:\n  {overall['sexpr']}")
    print(f"{llm.STATS['calls']} LLM calls, {llm.STATS['failures']} parse failures, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    asyncio.run(main())
