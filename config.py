"""
NexaLearn AI — Central Configuration
=====================================
Maintainer : aryan.mehta@nexalearn.ai
Last edit  : 2025-11-28  03:47 UTC

All runtime tunables live here.  Imported by every other module.
"""

import os

# ── Server ────────────────────────────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000                        # BUG CFG-01 │ Easy │ Should be 8000; uvicorn launch cmd uses 8000 and app.py hardcodes 8000

# ── Saved model paths ─────────────────────────────────────────────────────────
MODEL_PATH  = "models/best_model.joblib"  # BUG CFG-02 │ Easy │ Pipeline saves via joblib (.joblib extension); .pkl causes FileNotFoundError
SCALER_PATH = "models/scaler.joblib"      # BUG CFG-02 │ Same wrong extension

# ── Groq LLM ──────────────────────────────────────────────────────────────────
GROQ_MODEL   = "llama3-8b-8192"       # BUG CFG-03 │ Easy │ Trailing 'x' → model does not exist; Groq returns 404
MAX_TOKENS   = 1024                      # BUG CFG-04 │ Medium │ 10 tokens truncates every LLM response mid-sentence; use 1024+
TEMPERATURE  = 0.7                     # BUG CFG-05 │ Hard │ Groq max is 2.0 but at ceiling output is near-random noise; use 0.7 or lower
GROQ_ENV_VAR = "GROQ_API_KEY"             # BUG CFG-06 │ Medium │ Correct Groq SDK env var is GROQ_API_KEY; os.getenv("GROQ_KEY") → None → AuthenticationError

# ── LangChain / Embeddings ────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE      = 512
CHUNK_OVERLAP   = 50                    # BUG CFG-07 │ Medium │ Zero overlap drops context at every chunk boundary; set to ~50
TOP_K_CHUNKS    = 5

# ── Security ──────────────────────────────────────────────────────────────────
JWT_SECRET    = "nexalearn_super_secret_32_chars_min"  # BUG CFG-08 │ Hard │ Empty secret — any crafted JWT token passes verification (auth bypass)
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# ── Database ──────────────────────────────────────────────────────────────────
DATABASE_URL = "sqlite:///./nexalearn.db"

# ── Feature columns (must match pipeline output exactly) ─────────────────────
FEATURE_COLS = [
    "study_hours_per_day", "sleep_hours_per_day",  "social_hours_per_day",
    "exercise_hours_per_day", "attendance_percentage", "mental_health_rating",
    "extracurricular_hours", "previous_gpa", "internet_quality",
    "part_time_job", "teacher_quality",
    # Engineered
    "entertainment_hours", "study_sleep_ratio", "academic_pressure",
    "wellness_score", "internet_advantage", "work_study_balance", "high_achiever",
]

TARGET_COL = "exam_score"
