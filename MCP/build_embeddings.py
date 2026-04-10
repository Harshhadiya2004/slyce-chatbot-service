"""
build_embeddings.py
===================
Run ONCE to create:
  data/products_clean.txt   — one English product name per line
  data/products_index.faiss — FAISS vector index
  data/products_meta.json   — id → original name + clean name

Steps
-----
1. Load raw product names from products_raw.json
2. Ask Groq LLM to normalise each name to clean English
   (handles Gujarati/Hindi words like "Bhindi", "Dudhi", abbreviations, etc.)
3. Embed with sentence-transformers (all-MiniLM-L6-v2, runs fully offline)
4. Build FAISS index and save everything to data/

Usage
-----
    python build_embeddings.py

Requires: GROQ_API_KEY in .env
"""

import os, json, re, time
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

# ── paths ──────────────────────────────────────────────────────────────────────
BASE    = Path(__file__).parent
DATA    = BASE / "data"
RAW     = BASE / "products_raw.json"

DATA.mkdir(exist_ok=True)

CLEAN_TXT   = DATA / "products_clean.txt"
INDEX_FILE  = DATA / "products_index.faiss"
META_FILE   = DATA / "products_meta.json"

BATCH_SIZE  = 80          # names per LLM call
EMBED_MODEL = "all-MiniLM-L6-v2"

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# ── 1. load raw products ───────────────────────────────────────────────────────
print("Loading raw products …")
with open(RAW) as f:
    raw_products: list[str] = json.load(f)
print(f"  {len(raw_products)} products loaded")


# ── 2. LLM normalisation ───────────────────────────────────────────────────────
def normalise_batch(names: list[str]) -> list[str]:
    """
    Ask LLM to convert each name to clean English.
    Returns a list of the same length.
    """
    numbered = "\n".join(f"{i+1}. {n}" for i, n in enumerate(names))
    prompt = f"""You are a grocery product name normaliser for an Indian gourmet store.

For EACH numbered product name below, output ONLY the clean English name.
Rules:
- Translate Gujarati/Hindi words to English (e.g. "Bhindi" → "Okra", "Dudhi" → "Bottle Gourd")
- If the name already has an English translation after a dash, use that
- Keep brand names as-is (e.g. "Happy Jars", "Barilla", "Wingreens")
- Remove weight/size info like "500g", "1Kg", "(200-250g)" — keep only the product name
- Remove suffixes like "- Kitchen", "- Imported", "from Turkey", "from Australia"
- Keep descriptors that matter: colour, variety (e.g. "Red Bell Pepper", "Black Seedless Grapes")
- Output EXACTLY {len(names)} lines, one per product, numbered the same way
- Format: N. <clean english name>
- No extra text, no explanations

Products:
{numbered}"""

    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=2048,
    )
    text = resp.choices[0].message.content.strip()

    cleaned = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # strip leading "N. "
        m = re.match(r"^\d+\.\s*(.+)$", line)
        if m:
            cleaned.append(m.group(1).strip())

    # safety: if count mismatch, fall back to raw names for this batch
    if len(cleaned) != len(names):
        print(f"  ⚠ LLM returned {len(cleaned)} lines for batch of {len(names)}, using raw names")
        return names
    return cleaned


print("\nNormalising product names with LLM …")
clean_names: list[str] = []

for start in range(0, len(raw_products), BATCH_SIZE):
    batch = raw_products[start : start + BATCH_SIZE]
    batch_idx = start // BATCH_SIZE + 1
    total_batches = (len(raw_products) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"  Batch {batch_idx}/{total_batches} …", end=" ", flush=True)

    try:
        result = normalise_batch(batch)
        clean_names.extend(result)
        print("✓")
    except Exception as e:
        print(f"✗ error: {e} — using raw names")
        clean_names.extend(batch)

    time.sleep(0.3)   # small pause to stay within rate limits

print(f"  Normalised {len(clean_names)} names")


# ── 3. save clean txt (one per line) ──────────────────────────────────────────
with open(CLEAN_TXT, "w", encoding="utf-8") as f:
    for name in clean_names:
        f.write(name + "\n")
print(f"\nSaved clean names → {CLEAN_TXT}")


# ── 4. build FAISS embeddings ──────────────────────────────────────────────────
print(f"\nLoading embedding model '{EMBED_MODEL}' …")
model = SentenceTransformer(EMBED_MODEL)

print("Embedding all products …")
embeddings = model.encode(clean_names, show_progress_bar=True, batch_size=64)
embeddings = np.array(embeddings, dtype="float32")

# Normalise for cosine similarity
faiss.normalize_L2(embeddings)

dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)   # inner product on normalised = cosine sim
index.add(embeddings)

faiss.write_index(index, str(INDEX_FILE))
print(f"Saved FAISS index ({index.ntotal} vectors) → {INDEX_FILE}")


# ── 5. save metadata ───────────────────────────────────────────────────────────
meta = {
    str(i): {"original": raw_products[i], "clean": clean_names[i]}
    for i in range(len(raw_products))
}
with open(META_FILE, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print(f"Saved metadata → {META_FILE}")

print("\n✅ Done! Run mcp_server.py next.")