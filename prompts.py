"""Prompts for synthetic data generation."""

CITS_ROLE = ("You are a research assistant supporting a facilitator of a Conversations in the "
             "Spirit Ignatian discernment dialogue.")

# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------
GEN_MARKER = "[SYNTHETIC GROUP GENERATION]"

# Step 1: generate theme names and descriptions for a scenario (no quotes yet)
GEN_THEMES_PROMPT = GEN_MARKER + """
You are helping build a test set for software that writes theme labels for groups of \
participant quotes from Conversations in the Spirit, the Ignatian discernment dialogue \
used in the Catholic Church's synodal process.

Setting: {setting}
Guiding question: {question}

Invent exactly {n_groups} distinct themes that participants in this setting might raise. \
Two of the themes should be closely related (a facilitator would still treat them separately).

Return JSON only, no markdown fences:
{{"themes": [{{"name": "...", "description": "..."}}]}}"""

# Step 2: generate quotes for a single theme (one call per theme)
GEN_QUOTES_PROMPT = GEN_MARKER + """
You are writing participant quotes for a test set. The quotes come from a Conversations in \
the Spirit dialogue — the Ignatian discernment process used in the Catholic Church's synodal \
process.

Setting: {setting}
Guiding question: {question}
Theme: {theme_name} — {theme_description}

Write exactly {n} first-person quotes from participants whose sharing relates to this theme. \
Requirements:
- Each quote is 4–8 sentences (roughly 150–200 words), reflecting a 1–2 minute speaking turn.
- Write as people actually speak — conversational, unpolished, from lived experience. \
People repeat themselves, trail off, circle back. Some use spiritual or church language, \
some do not; some tell stories, some share feelings or doubts, some hedge or qualify.
- Quotes never name the theme directly.
- Quotes in the same theme should not repeat the same keywords.{dissent_instruction}

Return JSON only, no markdown fences:
{{"quotes": [{{"text": "...", "dissent": false}}]}}"""

DISSENT_INSTRUCTION = """
- Exactly ONE quote must be a dissenting voice: same topic but a clearly different or \
opposing view, or raises an angle the others miss. Mark it with "dissent": true. \
All others have "dissent": false."""

SCENARIOS = [
    ("A large suburban parish with many young families.",
     "How is our parish walking together in mission, and where do we struggle to walk together?"),
    ("A small rural parish that shares a priest with two other parishes.",
     "What helps or hinders our parish community from staying connected?"),
    ("A diocesan listening session with young adults aged 18–35.",
     "What draws young adults into the life of the Church, and what keeps them away?"),
    ("An urban parish with English- and Spanish-speaking communities.",
     "How can our parish better welcome those who feel on the margins?"),
    ("A parish pastoral council and invited parishioners.",
     "How do we share responsibility for decisions in our parish?"),
    ("A Catholic school community: parents, teachers and staff.",
     "What is the Spirit asking of our school community in this season?"),
    ("A parish that is about to merge with a neighboring parish.",
     "What do we hope for, and what do we fear, as our two parishes become one?"),
    ("A ministry group of volunteers who visit the sick and homebound.",
     "How is our parish accompanying people in times of suffering?"),
    ("A university Newman Center.",
     "Where do you encounter God in your life as a student, and how can our community support that?"),
    ("A parish with an aging congregation and declining Mass attendance.",
     "What gives life to our Sunday liturgy, and what would help it give more?"),
]
