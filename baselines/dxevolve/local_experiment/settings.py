"""Portable Gemma campaign settings; set paths before importing the runner."""
import os
from pathlib import Path
PROJECT = Path(os.environ["DXSKILL_PROJECT"]).resolve()
MODEL = os.environ.get("DXEVOLVE_MODEL", "google/gemma-4-12B-it")
MODELS = {
    "google/gemma-4-12B-it": ("707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7", 8192, "bfloat16"),
    "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8": ("5a5a776300a41aaa681dd7ff0106608ef2bc90db", 4096, "fp8"),
}
REVISION, MAX_OUTPUT, WEIGHT_DTYPE = MODELS[MODEL]
EMBEDDING = os.environ["DXEVOLVE_EMBEDDING"]
TOKENIZER = os.environ["DXEVOLVE_TOKENIZER"]
ENDPOINT = os.environ["DXEVOLVE_BASE_URL"]
