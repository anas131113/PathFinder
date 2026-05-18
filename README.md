# PathFinder TN
**Trouve ta voie. Booste ton profil.**

An Agentic RAG system that analyses CVs and provides personalised career guidance — built for TEK-UP's IA Générative module (Option 3: Agentic RAG).

---

## Architecture

```
PathFinderTN/
├── backend/
│   ├── main.py          # FastAPI server (endpoints: /upload, /chat, /reset, /health)
│   ├── agent.py         # LangChain agent — llama-3.1-8b-instant via Groq
│   ├── tools.py         # 6 tools: analyse_cv, suggest_improvements, search_jobs,
│   │                    #          search_certifications, get_cv_context, search_cv_context
│   ├── vectorstore.py   # FAISS + sentence-transformers embeddings (local, no API key)
│   ├── .env             # Your API keys (copy from .env.example)
│   └── .env.example     # Template
├── frontend/
│   └── index.html       # Full UI — HTML/CSS/JS, light/dark mode, chat + CV upload
├── requirements.txt
└── README.md
```

---

## What is llama-3.1-8b-instant?

`llama-3.1-8b-instant` is Meta's open-source Llama 3.1 model with 8 billion parameters,
served via **Groq's inference API**. Key facts:

- **Runs via API** — not locally. Groq hosts the model on their LPU hardware.
- **Free tier available** — Groq provides a generous free tier (no credit card required).
- **Extremely fast** — Groq's LPU chips deliver some of the fastest inference available.
- **Context window** — 128k tokens, suitable for full CV analysis.
- **Supports tool calling** — required for the LangChain agent to work correctly.

---

## Tech Stack

| Component      | Technology                              |
|----------------|-----------------------------------------|
| LLM            | llama-3.1-8b-instant (Groq API)         |
| Agent          | LangChain Tool Calling Agent            |
| Memory         | ConversationBufferWindowMemory (k=10)   |
| Vector DB      | FAISS                                   |
| Embeddings     | sentence-transformers/all-MiniLM-L6-v2 |
| PDF Parsing    | PyMuPDF                                 |
| Web Search     | Tavily API                              |
| Backend        | FastAPI + Uvicorn                       |
| Frontend       | HTML / CSS / JS (no framework)          |

---

## API Keys Required

| Key              | Where to get it                        | Required? |
|------------------|----------------------------------------|-----------|
| `GROQ_API_KEY`   | https://console.groq.com (free)        | YES       |
| `TAVILY_API_KEY` | https://app.tavily.com (free tier)     | YES       |
| `GOOGLE_API_KEY` | —                                      | NO (removed) |

---

## Setup

### 1. Clone and enter the project
```bash
git clone https://github.com/your-username/PathFinderTN.git
cd PathFinderTN
```

### 2. Create and activate a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** `sentence-transformers` will automatically download the embedding model
> (~90 MB) on first run. It is cached locally after that.

### 4. Configure API keys
```bash
cp backend/.env.example backend/.env
```
Edit `backend/.env`:
```env
GROQ_API_KEY=gsk_your_key_here
TAVILY_API_KEY=tvly-dev-your_key_here
```

### 5. Start the backend
```bash
cd backend
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

You should see:
```
PathFinder TN agent initialised successfully.
Model: llama-3.1-8b-instant (Groq)
Embeddings: sentence-transformers/all-MiniLM-L6-v2 (local)
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### 6. Open the frontend
Open `frontend/index.html` in your browser. No server needed for the frontend.

---

## How it works

1. User uploads a PDF CV via the sidebar
2. The CV is parsed with PyMuPDF, chunked, embedded with `all-MiniLM-L6-v2`, stored in FAISS
3. The LangChain agent (llama-3.1-8b-instant) is triggered with the CV as context
4. The agent autonomously decides which tools to invoke:
   - `analyse_cv` — full CV text for thorough analysis
   - `suggest_improvements` — ATS keywords, rewrites, formatting tips
   - `search_jobs` — real job offers via Tavily (Tunisia + remote)
   - `search_certifications` — relevant certifications via Tavily
   - `get_cv_context` — raw CV retrieval for specific questions
   - `search_cv_context` — semantic search over CV chunks (new)
5. User can continue chatting in natural language (FR or EN)

---

## Testing

### Test the API is running
```bash
curl http://localhost:8000/
```
Expected:
```json
{"status":"PathFinder TN API is running","model":"llama-3.1-8b-instant",...}
```

### Test chat without a CV
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What certifications should a junior developer get?", "session_id": "test"}'
```

### Test CV upload
```bash
curl -X POST "http://localhost:8000/upload?session_id=test" \
  -F "file=@/path/to/your/cv.pdf"
```

### Health check
```bash
curl http://localhost:8000/health
```

---

## Troubleshooting

| Problem | Cause | Fix |
|---------|-------|-----|
| `GROQ_API_KEY is not set` | Missing env var | Add key to `backend/.env` |
| `Authentication failed` | Wrong API key | Verify key at https://console.groq.com |
| `Rate limit reached` | Free tier limit | Wait ~1 minute, or upgrade Groq plan |
| `No readable text found in PDF` | Scanned PDF (image-only) | Use a PDF with selectable text |
| `sentence_transformers not found` | Missing package | Run `pip install sentence-transformers` |
| `faiss not found` | Missing package | Run `pip install faiss-cpu` |
| `ModuleNotFoundError: langchain_groq` | Missing package | Run `pip install langchain-groq` |
| Frontend can't reach backend | Backend not running | Run `uvicorn main:app --reload` in `backend/` |

---

## Evaluation criteria coverage

| Criterion                  | Implementation                                           |
|----------------------------|----------------------------------------------------------|
| Compréhension du RAG (25%) | Full pipeline: embed → FAISS → retrieve → generate      |
| Implémentation technique (25%) | LangChain agent, FAISS, FastAPI, Tavily, 6 tools    |
| Qualité des réponses (15%) | llama-3.1-8b-instant with structured prompts + memory   |
| Innovation options avancées (20%) | Agentic decision-making, semantic search tool    |
| Rapport & présentation (15%) | This README                                           |

---

## Authors
- TEK-UP University — ING-3 — IA Générative module
