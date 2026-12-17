"""All settings in one place. Sensitive values (server URL) live in .env."""
import os
from dotenv import load_dotenv

load_dotenv()

# ---- vLLM server (OpenAI-compatible) ----
BASE_URL = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
API_KEY = os.environ.get("VLLM_API_KEY", "EMPTY")
MODEL = os.environ.get("VLLM_MODEL", "Qwen/Qwen4-35B-A3B-FP8")
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))
GEN_TEMPERATURE = float(os.environ.get("GEN_TEMPERATURE", "0.9"))  # synthetic data only
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "400"))           # labels are short
CONCURRENCY = int(os.environ.get("CONCURRENCY", "32"))
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "300"))

# ---- embeddings ----
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ---- data ----
N_SCENARIOS = int(os.environ.get("N_SCENARIOS", "10"))     # synthetic dialogues
N_TRAIN_SCENARIOS = int(os.environ.get("N_TRAIN_SCENARIOS", "6"))
GROUPS_PER_SCENARIO = int(os.environ.get("GROUPS_PER_SCENARIO", "6"))
SIZE_WEIGHTS = [2, 3, 5, 9, 14, 14, 10, 6, 4, 3]  # group sizes 1-10, centred on 5-6

# ---- GP ----
POP_SIZE = int(os.environ.get("POP_SIZE", "20"))
GENERATIONS = int(os.environ.get("GENERATIONS", "10"))     # after generation 0
GP_RUNS = int(os.environ.get("GP_RUNS", "3"))              # independent runs (different seeds)
TOURNAMENT = int(os.environ.get("TOURNAMENT", "3"))
P_CROSSOVER = float(os.environ.get("P_CROSSOVER", "0.7"))
ELITES = int(os.environ.get("ELITES", "2"))
SEED = int(os.environ.get("SEED", "42"))
RUNS_HELDOUT = int(os.environ.get("RUNS_HELDOUT", "3"))    # repeats per group in the final test

# ---- fitness ----
W_FAITH, W_NEUTRAL, W_REP, W_SPEC = 0.25, 0.25, 0.25, 0.25
FORMAT_PENALTY = 0.25  # name > NAME_MAX_WORDS or description outside the word range
# an unparseable answer scores 0 on everything
NAME_MAX_WORDS = 8
DESC_MIN_WORDS, DESC_MAX_WORDS = 8, 50

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
SYNTH_PATH = os.path.join(DATA_DIR, "synthetic_groups.json")
