# Evolving less-biased theme labels with evolutionary search

**Question.** Starting from seven real labeling prompts (SynodAI, Dembrane, TTC, BERT, Polis,
Murmi, Sensemaker), can evolutionary search produce a labeling prompt that writes theme names
and descriptions that are more faithful, neutral, representative and specific? Does a genetic
algorithm (GA) over prompt components beat random search? Does EvoPrompt-DE — using an LLM
as the evolutionary operator — do better still?

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env          # then fill in your VLLM_BASE_URL
python check_server.py        # 1. confirm server is reachable and JSON parses
python gen_data.py            # 2. generate synthetic groups (LLM) -> read some in data/ before continuing
python check_server.py        # 3. times a real evaluation, estimates total runtime
python run_gp.py              # 4. GA + random search baseline, GP_RUNS times
python run_evoprompt.py       # 5. EvoPrompt-DE, GP_RUNS times
python run_heldout.py         # 6. all systems on held-out groups
python make_figures.py        # 7. results/*.png and results/tables.md
```

- **Throughput:** if the server has headroom, raise `CONCURRENCY` (default 32).

## Design (for the method section)

**Task.** Given a group of 1–10 quotes (all shown to the model, as on the platform), write a
theme name and a one-sentence description, returned as JSON.

---

### Part 1 — Genetic Algorithm (GA)

**Program representation.** Each program is three slots: `(role?, task, method?)`. Role and
method are optional; task is required. Each slot names one of the seven seeds; the slot's text
is taken verbatim from that seed. The rendered prompt is: role (if set) → task → fixed quotes
header → numbered quotes → method (if set) → fixed JSON-format line.

**Seeds (7).** Each is split into Role (optional), Task, and Method fragments taken verbatim
from the original tool: SynodAI, Dembrane, TTC, BERT, Polis, Murmi, Sensemaker. No fragments
were written for this project; all text comes from the source tools.

**GA settings.** Population 20, 10 generations, tournament k=3, 2 elites, crossover 0.7,
mutation (swap one slot), 3 independent runs.
- *Generation 0:* the 7 seeds, a mutant of each, and 6 random programs.
- *Caching:* programs that produce identical prompts share one fitness evaluation.

**Baseline.** Random search from the same program generator (plus the seeds) with the same
number of evaluations as GP used, in each run.

---

### Part 2 — EvoPrompt-DE

Follows the EvoPrompt-DE procedure (Guo et al., 2024): the LLM acts as the evolutionary
operator, implementing differential evolution over free-form prompt text.

**Initial population.** Same 20 programs as the GA (7 seeds + 7 mutants + 6 random), converted
to free-form text prompts.

**DE update (per individual pi each generation):**
1. **(Steps 1+2 — diff + mutate):** Two random donors b, c are drawn from the population. The
   LLM identifies the differences between them and proposes mutated versions → `F(b−c)`.
2. **(Step 3 — combine):** The LLM applies the mutated differences to the current best prompt
   `a`, selectively replacing parts → `y = a + F(b−c)`.
3. **(Step 4 — crossover):** The LLM crosses `y` with `pi` (the current individual) to produce
   `p'i`.

Each step is a separate LLM call to ensure reliable execution. `p'i` replaces `pi` only if it
scores higher (greedy selection). Population size stays constant.

**Deviation from paper:** children are generated in parallel across the population rather than
sequentially, so later individuals in a generation do not see already-updated earlier individuals.

**Settings.** Population 20, 6 generations, 2 independent runs.

---

**Fitness** (mean over training groups; equal weights; no LLM judge):
| Criterion | Measure |
|---|---|
| Faithfulness | share of the label's content words found (stemmed) in the quotes; neutral describing words like "participants" or "express" are allowed |
| Neutrality | 1 / 0.5 / 0 for 0 / 1 / 2+ evaluative words (e.g. "important", "troubling", "should") that the quotes don't use |
| Representativeness | embedding similarity of the label to its least-fitting quote ÷ its mean similarity (1 for single quotes) |
| Specificity | share of the group's quotes whose most similar label, among all labels in the same conversation, is their own |

Failed outputs score 0, and names or descriptions outside the length limits cost 0.25.
Also reported, but not optimized: fit to the planted dissenting quote, similarity to the planted
theme, and fitness by group size.

**Data.**
- *Synthetic:* 10 imagined Conversation-in-the-Spirit dialogues × 6 themes. Group sizes are
  drawn from 1–10, centered on 5–6. Every group of 4+ quotes has one planted dissenting quote.
  Split: 6 dialogues for training, 4 held out.

**Final test.** Fresh runs (3 repeats per group) on held-out synthetic groups, never seen
during training or evolution.

## Outputs (results/)
| File | What |
|---|---|
| `gp_run*.json`, `random_run*.json` | every generation and every evaluated program (GA) |
| `gp_summary.json` | GA best programs, seed scores, random search best |
| `evoprompt_run*.json` | every generation and every evaluated program (EvoPrompt-DE) |
| `evoprompt_summary.json` | EvoPrompt-DE best program per run |
| `heldout.json` | final comparison of all systems on held-out groups |
| `best_program_examples.md` | best program rendered for a small and a large group |
| `fig1_gp_vs_random.png` | best fitness so far vs. evaluations (mean and range over runs) |
| `fig2_fitness_by_generation.png` | best and mean fitness by generation |
| `fig3_program_structure.png` | program size, role/method use by generation |
| `fig4_heldout.png` | held-out fitness of every system |
| `tables.md` | all tables, plus which seed components survived evolution |


