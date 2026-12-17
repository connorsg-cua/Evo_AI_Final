"""Slot-based GP over labeling-prompt programs.

Program = (role?, task, method?) where each slot names a seed from seeds.py.
Role and method are optional (can be None); task is required.

Mutation swaps one slot to a different value.
Crossover takes one slot from parent B, keeps the rest from parent A.
"""
import random

from seeds import SEEDS, REQUIRED

ROLE_OPTIONS = [name for name, s in SEEDS.items() if "Role" in s] + [None]
TASK_OPTIONS = list(SEEDS.keys())
METHOD_OPTIONS = list(SEEDS.keys()) + [None]


class Program:
    __slots__ = ("role", "task", "method")

    def __init__(self, role, task, method):
        self.role = role      # seed name str or None
        self.task = task      # seed name str (required)
        self.method = method  # seed name str or None

    def copy(self):
        return Program(self.role, self.task, self.method)

    def size(self):
        return sum(1 for x in [self.role, self.task, self.method] if x is not None)

    def depth(self):
        return 1

    def sexpr(self):
        parts = []
        if self.role:
            parts.append(f"role={self.role}")
        parts.append(f"task={self.task}")
        if self.method:
            parts.append(f"method={self.method}")
        return "(" + " ".join(parts) + ")"

    def terminals(self):
        return [x for x in [self.role, self.task, self.method] if x is not None]

    def ops(self):
        return []


def seeds():
    return {name: Program(
        role=name if "Role" in s else None,
        task=name,
        method=name if "Method" in s else None,
    ) for name, s in SEEDS.items()}


def _slot_text(seed_name, slot):
    if seed_name is None:
        return ""
    return SEEDS[seed_name].get(slot, "")


def format_quotes(quotes):
    return "\n".join(f"{i + 1}. {q}" for i, q in enumerate(quotes))


def render_prompt(program, group):
    parts = []
    role_text = _slot_text(program.role, "Role")
    if role_text:
        parts.append(role_text)
    task_text = _slot_text(program.task, "Task")
    if task_text:
        parts.append(task_text)
    parts.append(REQUIRED["quotes"] + "\n\n" + format_quotes(group["quotes"]))
    method_text = _slot_text(program.method, "Method")
    if method_text:
        parts.append(method_text)
    parts.append(REQUIRED["format"])
    return "\n\n".join(parts)


def random_program(rng):
    return Program(
        role=rng.choice(ROLE_OPTIONS),
        task=rng.choice(TASK_OPTIONS),
        method=rng.choice(METHOD_OPTIONS),
    )


def ramped(rng, n):
    return [random_program(rng) for _ in range(n)]


def mutate(rng, program):
    for _ in range(10):
        t = program.copy()
        slot = rng.choice(["role", "task", "method"])
        if slot == "role":
            t.role = rng.choice([x for x in ROLE_OPTIONS if x != t.role])
        elif slot == "task":
            t.task = rng.choice([x for x in TASK_OPTIONS if x != t.task])
        else:
            t.method = rng.choice([x for x in METHOD_OPTIONS if x != t.method])
        if t.sexpr() != program.sexpr():
            return t
    return program.copy()


def crossover(rng, a, b):
    child = a.copy()
    slot = rng.choice(["role", "task", "method"])
    if slot == "role":
        child.role = b.role
    elif slot == "task":
        child.task = b.task
    else:
        child.method = b.method
    if child.sexpr() != a.sexpr():
        return child
    return a.copy()


def tournament(rng, pop, fits, k):
    idx = rng.sample(range(len(pop)), min(k, len(pop)))
    return pop[max(idx, key=lambda i: fits[i])]


def from_sexpr(s):
    """Inverse of Program.sexpr(). Parses '(role=X task=Y method=Z)' back to a Program."""
    slots = {}
    for part in s.strip("() ").split():
        k, v = part.split("=")
        slots[k] = v
    return Program(role=slots.get("role"), task=slots["task"], method=slots.get("method"))
