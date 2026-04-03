# ☠️ DEAD SIGNAL — NexaLearn AI
### *A Competitive Code Debugging Challenge*

---

<div align="center">

```
╔══════════════════════════════════════════════════════════════╗
║         "He had 48 hours of access left.                    ║
║          He used every single minute."                      ║
╚══════════════════════════════════════════════════════════════╝
```

**⏱ Duration:** 3 Hours &nbsp;|&nbsp; **👥 Team Size:** 5 Members &nbsp;|&nbsp; **🏆 Max Score:** 600 Points

</div>

---

## 🎭 The Story

**Aryan Mehta** built NexaLearn from the ground up.

He was the lead ML engineer — the one who designed the prediction pipeline, wrote the RAG chatbot, set up the FastAPI backend, and shipped the Streamlit dashboard. For two years, he poured everything into it.

Three days before the biggest investor demo of the company's life, he was let go.

HR gave him 48 hours of access to "wrap things up." A courtesy, they called it. Aryan called it something else entirely.

What followed were **64 silent, surgical changes.** Some malicious. Some just work he deliberately left incomplete. He knew the codebase better than anyone — well enough to know exactly where to twist the knife without drawing blood.

On the surface, everything looks polished. The UI loads. The API starts. The pipeline runs. No stack traces. No red text.

Nothing screams *broken.*

But the models train on the wrong target. The chatbot always returns an empty string. The colour scale is inverted. The JWT secret is empty. The database silently rolls back every insert.

He didn't break anything obvious.

**He broke everything subtly.**

---

> *Your team has been called in as emergency contractors.*
> *The investor demo is in 3 hours.*
> *Find what Aryan left behind.*

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────────┐
│                    NexaLearn AI Stack                      │
├─────────────┬────────────────┬──────────────┬─────────────┤
│  ML Track   │  GenAI Track   │  API Track   │  UI Track   │
│             │                │              │             │
│ml_pipeline  │  chatbot.py    │ api_main.py  │   app.py    │
│   .py       │                │              │             │
│ scikit-learn│  LangChain v1  │  FastAPI +   │  Streamlit  │
│  + pandas   │  Groq LLaMA3   │  SQLite +JWT │             │
│             │  FAISS + HF    │              │             │
└─────────────┴────────────────┴──────────────┴─────────────┘
                        ↑
               config.py — bugs here
              propagate into every file
```

---

## 📁 File Reference

| File | Role | Bug Count |
|------|------|:---------:|
| `config.py` | Central config — bugs propagate everywhere | **8** |
| `requirements.txt` | Dependencies — missing packages | **2** |
| `ml_pipeline.py` | ML track — data cleaning, training, evaluation | **25** |
| `chatbot.py` | GenAI track — LangChain v1-pattern RAG chatbot | **7** |
| `api_main.py` | API track — FastAPI REST backend + auth + DB | **11** |
| `app.py` | UI track — Streamlit dashboard | **11** |
| `JUDGE_BUG_LIST.md` | 🔒 Judge reference — do not distribute | — |

> **Total: 64 bugs hidden in plain sight.**

---

## ⚙️ Setup & Run

### Prerequisites

- Python **3.11+**
- A free **Groq API key** → [console.groq.com](https://console.groq.com)

### Install

```bash
git clone <repo-url>
cd nexalearn-ai

# Set your Groq API key
export GROQ_API_KEY="gsk_your_key_here"

pip install -r requirements.txt
```

### Run

```bash
# Terminal 1 — Backend API
uvicorn api_main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 — ML Pipeline (generates model files first)
python ml_pipeline.py

# Terminal 3 — Streamlit Dashboard
streamlit run app.py
```

Open: **http://localhost:8501**

---

## 🔥 Tracks & Bug Distribution

### 🧠 Track 1 — ML Pipeline (`ml_pipeline.py`) — *25 bugs*

The machine learning pipeline runs start to finish — no crash. But it trains on the wrong target, leaks test statistics into training, uses a classifier for a regression task, and saves plots that mislead rather than inform. This track tests deep scikit-learn and data science fluency.

**Areas covered:** Data cleaning · Imputation · Domain validation · EDA charts · Feature engineering · Data leakage · Model selection · Cross-validation · Test evaluation · Hyperparameter interpretation

---

### 🤖 Track 2 — GenAI / RAG Chatbot (`chatbot.py`) — *7 bugs*

Built on **LangChain v1-style runnable composition** with FAISS retrieval and per-session history wrapping. It compiles. It responds. But the embeddings can't be compared meaningfully, the retriever returns the wrong chunks, every call blocks for 3 seconds, and the output key is wrong so every response is empty. The chatbot is a silent ghost.

**Areas covered:** FAISS retrieval · Embedding normalisation · Runnable composition · `RunnableWithMessageHistory` · Session management · Output key mapping · History trimming

---

### 🌐 Track 3 — REST API (`api_main.py`) — *11 bugs*

FastAPI backend with JWT auth, SQLite persistence, and ML model serving. CORS is misconfigured. The DB insert commits after it closes. The health endpoint has unreachable code. Authentication uses MD5 and an empty JWT secret, meaning anyone can forge any token. Nothing crashes. Everything is wrong.

**Areas covered:** CORS config · HTTP verb semantics · Pydantic field aliases · Async blocking · DB commit ordering · Input validation · JWT security · Error handling

---

### 🖥️ Track 4 — Streamlit UI (`app.py`) — *11 bugs*

The dashboard renders. Charts load. The form submits. But the first Streamlit command is wrong, the API call uses GET instead of POST, the response method is never called (missing `()`), success and error messages are swapped, and a chart shows exam score vs exam score and calls it "Study Hours vs Score."

**Areas covered:** Session state · API client usage · HTTP method semantics · Plotly colour scales · `st.error`/`st.success` semantics · DataFrame column access

---

## 🏆 Scoring

### Points Per Bug

| Difficulty | Description | Points |
|-----------|-------------|:------:|
| 🟢 Easy | Found and explained in under 5 min | **5 pts** |
| 🟡 Medium | Requires reading documentation or testing | **10 pts** |
| 🔴 Hard | Deep logic error, silent failure, or security flaw | **15 pts** |

### Bonus Points

| Bonus | Description | Points |
|-------|-------------|:------:|
| 🚀 Streamlit Deployment | Submit a valid deployed Streamlit app URL | **+10 pts** |

### Score Table

| File | Easy | Medium | Hard | Subtotal |
|------|:----:|:------:|:----:|:--------:|
| config.py (8) | 3×5 | 3×10 | 2×15 | 75 |
| requirements.txt (2) | 2×5 | — | — | 10 |
| ml_pipeline.py (25) | 10×5 | 9×10 | 6×15 | 230 |
| chatbot.py (7) | — | 3×10 | 4×15 | 90 |
| api_main.py (11) | 3×5 | 6×10 | 2×15 | 105 |
| app.py (11) | 7×5 | 3×10 | 1×15 | 80 |
| **Subtotal** | | | | **590** |
| Streamlit deployment bonus | | | | **+10** |
| **MAXIMUM** | | | | **600** |

---

## 🧩 Propagation Chains (Optional Analysis)

There are **5 cross-file propagation chains** useful for deeper analysis (no direct score bonus):

```
config.py  CFG-01 (wrong port)
  └─► api_main.py runs on 8001 not 8000
  └─► app.py hardcodes 8000 → ConnectionRefusedError

config.py  CFG-02 (wrong file extension)
  └─► api_main.py MODEL_PATH=".pkl" → FileNotFoundError on load
  └─► All predictions return 503 Service Unavailable

config.py  CFG-03/04/05/06 (invalid model + extreme tokens/temp + wrong env var)
  └─► chatbot.py LLM fails to initialise or produces garbage
  └─► api_main.py /chat endpoint returns errors or junk

config.py  CFG-08 (empty JWT secret)
  └─► api_main.py any crafted token passes verification
  └─► /students and /add-student endpoints open to anyone

chatbot.py CHT-07 (default session_id)
  └─► api_main.py API-02 (session_id defaults to "default")
  └─► All users share the same conversation history in production
```

---

## 💡 Hints for Participants

1. **Start at `config.py`** — 8 bugs here cascade into every other file. Fix config first, fix five problems at once.
2. **The chatbot runs but returns empty strings.** There's a one-character fix.
3. **Check HTTP verbs.** REST semantics matter. `GET` with a body is not the same as `POST`.
4. **A function that doesn't crash is not necessarily correct.** Look at what it *returns*.
5. **The hardest bugs look intentional** — off-by-one thresholds, reversed sort orders, wrong target columns.
6. **Security bugs rarely raise exceptions.** They silently succeed when they should fail.
7. **LangChain v1-style runnables still enforce strict output-key contracts.** Read the chain composition carefully.
8. **Data leakage doesn't crash.** It just makes your evaluation metrics completely untrustworthy.

---

## 📋 Submission Format

For each bug found, submit:

```
Bug ID    : [e.g. CFG-03]
File      : [filename]
Line(s)   : [line number(s)]
Severity  : [Easy / Medium / Hard]
Description: [What is wrong and why it is a problem]
Fix       : [The correct code or approach]
```

Propagation chain submissions should list all affected files and describe the cascade.

---

## ⚠️ Rules

- All 5 team members must contribute — individual bug submission tokens will be checked
- No internet access during the challenge (LangChain docs will be provided offline)
- Bugs must be explained, not just located — partial credit for location only
- First team to submit a complete, correct bug earns full points; second team earns 50%
- Judge decisions on partial explanations are final

---

<div align="center">

*Good luck. Aryan was thorough.*

**🎓 NexaLearn AI | Technical Fest Debugging Challenge**

</div>
