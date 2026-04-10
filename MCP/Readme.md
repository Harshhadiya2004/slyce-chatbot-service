# Slyce MCP Chatbot — Setup Guide

## What's in this folder

```
slyce_mcp/
├── build_embeddings.py   ← Run ONCE to build the search index
├── mcp_server.py         ← MCP HTTP server (always running)
├── chatbot.py            ← Conversational chatbot (CLI)
├── products_raw.json     ← 1657 raw product names from Slyce
├── requirements.txt      ← Python packages to install
├── .env.example          ← Copy to .env and fill your API key
└── data/                 ← Auto-created by build_embeddings.py
    ├── products_clean.txt
    ├── products_index.faiss
    └── products_meta.json
```

---

## Step-by-step setup

### 1. Prerequisites
- Python 3.10 or higher
- pip

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> First install may take a few minutes — sentence-transformers downloads a ~90MB model.

### 4. Set your API key
```bash
# Copy the example file
cp .env.example .env

# Open .env and add your Groq API key
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
```

### 5. Build the search index (run ONCE)
```bash
python build_embeddings.py
```
This will:
- Call the Groq LLM to normalise all 1657 product names to clean English
- Embed them with `all-MiniLM-L6-v2` (runs fully offline)
- Save `data/products_index.faiss` and `data/products_meta.json`

⏱ Takes ~3–5 minutes (LLM batching + embedding)

### 6. Start the MCP server (keep this running)
```bash
python mcp_server.py
```
You should see:
```
✅ MCP Server ready — 1657 products indexed
```

### 7. Start the chatbot (in a new terminal)
```bash
python chatbot.py
```

---

## How it works

```
User types a message
       ↓
  chatbot.py (Groq LLM)
  decides which tool to use:
       ↓
  ┌──────────────────────────────────┐
  │  MCP Server (mcp_server.py)      │
  │                                  │
  │  POST /search_products           │
  │    → translates query to English │
  │    → FAISS similarity search     │
  │    → returns top matches         │
  │                                  │
  │  POST /add_to_cart               │
  │  GET  /view_cart                 │
  │  POST /remove_from_cart          │
  └──────────────────────────────────┘
       ↓
  LLM turns tool result into
  a natural reply for the user
```

---

## Example conversation

```
You: I want bhindi
Slyce: I found these in our catalogue:
       1. Bhindi (Okra / Lady Finger)
       2. Frozen Cut Bhindi 500g
       Which one would you like?

You: first one
Slyce: How many would you like, and in what unit — kg or pieces?

You: half kg
Slyce: Got it! Adding 0.5 kg of Bhindi (Okra) to your cart. 🛒

You: what's in my cart?
Slyce: You have 1 item in your cart:
       • Bhindi - Okra - Lady Finger — 0.5 kg

You: I want to add dudhi
Slyce: Found it — Dudhi (Bottle Gourd). How much would you like?
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `GROQ_API_KEY not found` | Make sure `.env` exists with your key |
| `MCP Server not reachable` | Run `python mcp_server.py` in a separate terminal first |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| Embeddings build fails midway | Re-run `build_embeddings.py` — it will redo all batches |
| Port 8000 in use | Edit `.env`: `MCP_BASE_URL=http://localhost:8001` and in `mcp_server.py` change `port=8001` |