# Slyce Chatbot - Setup Guide

This guide explains how to set up and run the Slyce chatbot project on your local machine.

---

## Prerequisites

| Requirement | Version | Purpose |
|-------------|---------|---------|
| Python | 3.10+ | Backend services |
| Node.js | 18+ | Frontend application |
| npm | 9+ | Package management |

**Verify installations:**
```bash
python --version    # Should be 3.10 or higher
node --version      # Should be 18 or higher
npm --version       # Should be 9 or higher
```

---

## Project Structure

```
test-chatbot/
├── MCP/                          # Backend (Python)
│   ├── api_server.py            # Frontend gateway (Port 8001)
│   ├── mcp_server.py            # Tool server (Port 8000)
│   ├── category_router.py       # LLM category routing
│   ├── build_index.py           # Build FAISS indices
│   ├── services/
│   │   ├── chat_service.py      # LLM orchestration
│   │   ├── session_manager.py   # Session management
│   │   └── speech_service.py    # Speech processing
│   ├── data/                    # Generated index files
│   ├── .env                     # Environment variables
│   ├── requirements.txt         # Python dependencies
│   └── Sheet1_cleaned.xlsx      # Product data
│
├── frontend/                     # Frontend (Next.js)
│   ├── src/
│   │   ├── app/                 # Next.js App Router
│   │   ├── components/          # React components
│   │   ├── context/             # State management
│   │   └── hooks/               # Custom hooks
│   ├── .env.local               # Frontend environment
│   └── package.json             # Node dependencies
│
└── docs/                         # Documentation
    ├── SYSTEM_FLOW.md
    ├── SETUP_GUIDE.md
    └── SMART_SEARCH.md
```

---

## Step 1: Clone the Repository

```bash
git clone <repository-url>
cd test-chatbot
```

---

## Step 2: Environment Variables Setup

### Backend Environment (MCP/.env)

Create or update `MCP/.env`:

```env
# OpenRouter API Key (Required - for LLM)
OPEN_ROUTE_API_KEY=sk-or-v1-your-key-here

# Sarvam AI API Key (Required - for speech processing)
SARVAM_API_KEY=sk_your-sarvam-key-here

# Groq API Key (Optional - fallback LLM)
GROQ_API_KEY=gsk_your-groq-key-here
```

**How to get API Keys:**

| Service | Purpose | Get Key From |
|---------|---------|--------------|
| OpenRouter | LLM (Gemini, Claude, etc.) | [openrouter.ai](https://openrouter.ai/) |
| Sarvam AI | Speech-to-text, Translation | [sarvam.ai](https://sarvam.ai/) |
| Groq | Fallback LLM | [console.groq.com](https://console.groq.com/) |

### Frontend Environment (frontend/.env.local)

Create or update `frontend/.env.local`:

```env
# Backend API URL
NEXT_PUBLIC_API_URL=http://localhost:8001
```

---

## Step 3: Backend Setup

### 3.1 Create Virtual Environment

```bash
cd MCP

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3.2 Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Key dependencies installed:**
- `fastapi` - API framework
- `uvicorn` - ASGI server
- `sentence-transformers` - Embedding model
- `faiss-cpu` - Vector search
- `groq` - LLM API client
- `pandas`, `openpyxl` - Excel processing
- `python-dotenv` - Environment variables

### 3.3 Prepare Product Data

Place your product Excel file at `MCP/Sheet1_cleaned.xlsx`.

**Required columns:**
| Column | Description |
|--------|-------------|
| `categoryname` | Product category (e.g., "Vegetables") |
| `productname` | Product name (e.g., "Bhindi (Okra) 500g") |
| `unitname` | Unit/weight (e.g., "500g") |
| `productdescription` | Product description (optional) |

### 3.4 Build FAISS Indices

This step creates the vector search indices from your product data.

```bash
python build_index.py
```

**Expected output:**
```
============================================================
  Slyce Index Builder
============================================================

[1/6] Loading Sheet1_cleaned.xlsx ...
  Loaded 2876 products across 15 categories

[2/6] Building embedding texts ...
  2876 texts prepared

[3/6] Embedding with 'all-MiniLM-L6-v2' ...
  Embeddings shape: (2876, 384)

[4/6] Building main FAISS index ...
  Saved: data/products_index.faiss (2876 vectors)

[5/6] Saving metadata ...
  Saved: data/products_meta.json (2876 products)

[6/6] Building per-category indices & examples ...
  Vegetables: 150 products → Vegetables.faiss
  ...

============================================================
  ✅ Index build complete!
============================================================
```

**Generated files:**
```
MCP/data/
├── products_index.faiss      # Main FAISS index
├── products_meta.json        # Product metadata
├── products_clean.txt        # Product names list
├── category_meta.json        # Category mappings
├── category_examples.json    # Examples for LLM router
├── grouped_products.json     # Products with variants
└── category_indices/         # Per-category FAISS indices
    ├── Vegetables.faiss
    ├── Fruits.faiss
    └── ...
```

### 3.5 Start Backend Servers

**Option A: Start both servers manually (2 terminals)**

Terminal 1 - MCP Server (Port 8000):
```bash
cd MCP
python mcp_server.py
```

Terminal 2 - API Server (Port 8001):
```bash
cd MCP
python api_server.py
```

**Option B: Start with one command (if configured)**

```bash
# Using concurrently or similar tool
# MCP Server on port 8000, API Server on port 8001
```

**Expected output:**

MCP Server:
```
Loading FAISS index... 2876 products
Loading category indices... 15 categories
MCP Server running on http://localhost:8000
```

API Server:
```
API Server running on http://localhost:8001
```

**Verify servers are running:**
```bash
curl http://localhost:8000/health
curl http://localhost:8001/health
```

---

## Step 4: Frontend Setup

### 4.1 Install Node Dependencies

```bash
cd frontend
npm install
```

**Key dependencies installed:**
- `next` 16.2.1 - Next.js framework
- `react` 19.2.4 - React library
- `tailwindcss` 4 - CSS framework

### 4.2 Start Development Server

```bash
npm run dev
```

**Expected output:**
```
   ▲ Next.js 16.2.1
   - Local:        http://localhost:3000
   - Environments: .env.local

 ✓ Starting...
 ✓ Ready in 2.3s
```

### 4.3 Access the Application

Open your browser and navigate to:
- **Frontend:** http://localhost:3000
- **API Health:** http://localhost:8001/health
- **MCP Health:** http://localhost:8000/health

---

## Step 5: Testing the Setup

### Test Chat Endpoint

```bash
curl -X POST http://localhost:8001/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Find bhindi", "input_type": "text"}'
```

**Expected response:**
```json
{
  "session_id": "uuid-here",
  "reply": "Here are some bhindi options...",
  "cart_summary": {"total_items": 0, "items": []},
  "structured": {
    "type": "search_results",
    "sections": [...]
  }
}
```

### Test Search Endpoint

```bash
curl -X POST http://localhost:8000/smart_search \
  -H "Content-Type: application/json" \
  -d '{"query": "pizza toppings"}'
```

### Test Frontend

1. Open http://localhost:3000
2. Click the chat button (floating button)
3. Type a message: "Find bhindi"
4. You should see product cards with "Add to Cart" buttons

---

## Troubleshooting

### Common Issues

#### 1. "FAISS index not found"
**Error:** `FileNotFoundError: products_index.faiss`

**Solution:** Run the index builder first:
```bash
cd MCP
python build_index.py
```

#### 2. "OpenRouter API key invalid"
**Error:** `401 Unauthorized` or `Invalid API key`

**Solution:**
- Verify your API key at [openrouter.ai](https://openrouter.ai/)
- Check that `OPEN_ROUTE_API_KEY` is set correctly in `MCP/.env`
- Ensure no extra spaces or quotes in the .env file

#### 3. "Embedding model download failed"
**Error:** `Failed to download all-MiniLM-L6-v2`

**Solution:**
- Check internet connection
- The model downloads on first run (~90MB)
- Try: `pip install --upgrade sentence-transformers`

#### 4. "Port already in use"
**Error:** `Address already in use: 8000` or `8001`

**Solution:**
```bash
# Find process using port (Windows)
netstat -ano | findstr :8000

# Kill process (replace PID)
taskkill /PID <PID> /F

# Or change port in the server files
```

#### 5. "CORS error in browser"
**Error:** `Access-Control-Allow-Origin`

**Solution:**
- Ensure API server is running on port 8001
- Check `NEXT_PUBLIC_API_URL` in frontend/.env.local
- Verify CORS is enabled in api_server.py

#### 6. "Speech not working"
**Error:** Speech input not transcribed

**Solution:**
- Verify `SARVAM_API_KEY` is set correctly
- Check browser microphone permissions
- Test with text input first to isolate the issue

---

## Production Deployment

### Backend (API + MCP Servers)

1. **Use production WSGI server:**
```bash
pip install gunicorn
gunicorn -w 4 -k uvicorn.workers.UvicornWorker api_server:app
```

2. **Set environment variables:**
```bash
export OPEN_ROUTE_API_KEY=your-key
export SARVAM_API_KEY=your-key
```

3. **Use process manager (PM2, systemd):**
```bash
pm2 start "python api_server.py" --name api-server
pm2 start "python mcp_server.py" --name mcp-server
```

### Frontend (Next.js)

1. **Build for production:**
```bash
cd frontend
npm run build
```

2. **Start production server:**
```bash
npm run start
```

3. **Or use Docker/Vercel:**
- Docker: Create Dockerfile with `npm run start`
- Vercel: Connect repository for auto-deployment

---

## Quick Reference

### Commands Summary

| Task | Command | Directory |
|------|---------|-----------|
| Install Python deps | `pip install -r requirements.txt` | MCP/ |
| Build FAISS index | `python build_index.py` | MCP/ |
| Start MCP Server | `python mcp_server.py` | MCP/ |
| Start API Server | `python api_server.py` | MCP/ |
| Install Node deps | `npm install` | frontend/ |
| Start Frontend | `npm run dev` | frontend/ |

### Ports

| Service | Port | URL |
|---------|------|-----|
| MCP Server | 8000 | http://localhost:8000 |
| API Server | 8001 | http://localhost:8001 |
| Frontend | 3000 | http://localhost:3000 |

---

## See Also

- [SYSTEM_FLOW.md](./SYSTEM_FLOW.md) - Architecture and data flow
- [SMART_SEARCH.md](./SMART_SEARCH.md) - Search and embeddings deep dive
