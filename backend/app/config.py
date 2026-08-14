import os
from dotenv import load_dotenv

load_dotenv()

# ── Groq API Keys (rotation pool) ─────────────────────────────────────────────
# Load up to 10 keys from environment.  Keys are tried in order; on a 429 the
# next key in the pool is used.  At least ONE key must be present or the server
# will refuse to start.
_raw_keys = [os.getenv(f"GROQ_API_KEY_{i}") for i in range(1, 11)]
GROQ_API_KEYS: list[str] = [k for k in _raw_keys if k]

if not GROQ_API_KEYS:
    raise RuntimeError(
        "No Groq API keys found.  Set at least GROQ_API_KEY_1 in your .env file.  "
        "See backend/.env.example for the expected variable names."
    )

_current_key_index: int = 0


def get_groq_key() -> str:
    return GROQ_API_KEYS[_current_key_index]


def rotate_groq_key() -> str:
    global _current_key_index
    _current_key_index = (_current_key_index + 1) % len(GROQ_API_KEYS)
    return GROQ_API_KEYS[_current_key_index]


def has_groq_keys() -> bool:
    return bool(GROQ_API_KEYS)


# ── CORS ───────────────────────────────────────────────────────────────────────
_origins_raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:5500,http://127.0.0.1:5500")
ALLOWED_ORIGINS: list[str] = [o.strip() for o in _origins_raw.split(",") if o.strip()]
