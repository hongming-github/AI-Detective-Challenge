"""Central, env-overridable configuration.

Importing this module must never fail or require OPENAI_API_KEY — later phases
(chunking, config-only tests, CLI --help) need to work before a key exists.
The key is only demanded by get_openai_api_key(), called at the point it's
actually needed (embedding / LLM calls).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Repo root = parent of the src/ dir this file lives in, not cwd — so paths
# resolve the same regardless of where the process is launched from.
REPO_ROOT = Path(__file__).resolve().parent.parent

# Real env vars win over .env, so `docker compose` / CI injection isn't
# silently overridden by a stale local file.
load_dotenv(REPO_ROOT / ".env", override=False)

EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-small")

# Verified present on this account and chosen by measurement, not reputation:
# on the relevance-assessment task it demotes a distractor by quoting the
# document's own disclaimer, and it preserves the three-way verdict (it returns
# "ambiguous" where cheaper tiers collapse to a binary). Cheaper models
# (gpt-4.1-nano) reach the same verdicts but justify them by topic mismatch
# rather than by reading — and the reasoning text is displayed to the user, so
# how the verdict was reached is part of the deliverable.
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "case_files")

SAMPLE_DIR = Path(os.environ.get("SAMPLE_DIR", str(REPO_ROOT / "Sample")))

CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "64"))


def get_openai_api_key() -> str:
    """Fetch the OpenAI API key, raising only when a caller actually needs it.

    Keeping this out of module import time lets config (and anything that
    only depends on config) be imported and tested before a key exists.
    """
    # .strip() matters: the common failure is a .env line left as
    # `OPENAI_API_KEY=` (present but blank). Without this it passes the check
    # and dies later as an opaque 401 from the API instead of here.
    key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Either add it to the .env file at the "
            "repo root:\n"
            "  cp .env.example .env   # then fill in OPENAI_API_KEY=sk-...\n"
            "or export it:\n"
            "  export OPENAI_API_KEY=sk-...\n"
            "(Only required for embedding/LLM calls — config, loading, and "
            "chunking work without it.)"
        )
    return key
