"""
build_enhanced_index.py
=======================
Run ONCE to create enhanced search indices from Excel data:
  data/products_index.faiss   — Main FAISS vector index
  data/products_meta.json     — Enhanced metadata (category, unit, description)
  data/category_indices/      — Per-category FAISS indices
  data/category_meta.json     — Category-grouped metadata
  data/grouped_products.json  — Products grouped by name with variants

Steps
-----
1. Load products from Sheet1_cleaned.xlsx (1,874 products with categories)
2. Normalize names with Groq LLM (like build_embeddings.py)
3. Embed combined text: "{productname} | {categoryname} | {productdescription}"
4. Build main FAISS index + per-category indices
5. Generate grouped products file (combine variants)

Usage
-----
    python build_enhanced_index.py

Requires: GROQ_API_KEY in .env
"""

import os
import json
import re
import time
from pathlib import Path
from collections import defaultdict
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from groq import Groq
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# ── paths ──────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
DATA = BASE / "data"
EXCEL_FILE = BASE / "Sheet1_cleaned.xlsx"

DATA.mkdir(exist_ok=True)
(DATA / "category_indices").mkdir(exist_ok=True)

MAIN_INDEX_FILE = DATA / "products_index.faiss"
META_FILE = DATA / "products_meta.json"
GROUPED_FILE = DATA / "grouped_products.json"
CATEGORY_META_FILE = DATA / "category_meta.json"
CATEGORY_INDEX_DIR = DATA / "category_indices"

BATCH_SIZE = 80  # names per LLM call
EMBED_MODEL = "all-MiniLM-L6-v2"

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# ── 1. Load products from Excel ────────────────────────────────────────────────
print("Loading products from Excel...")
df = pd.read_excel(EXCEL_FILE)

# Clean column names
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
print(f"  Columns: {list(df.columns)}")
print(f"  {len(df)} products loaded")

# Fill missing descriptions
df["productdescription"] = df["productdescription"].fillna("")
df["unitname"] = df["unitname"].fillna("")

# Get unique categories
categories = df["categoryname"].unique().tolist()
print(f"  {len(categories)} categories: {categories[:5]}...")


# ── 2. LLM normalisation (same as build_embeddings.py) ─────────────────────────
def normalise_batch(names: list[str]) -> list[str]:
    """
    Ask LLM to convert each name to clean English.
    Returns a list of the same length.
    """
    numbered = "\n".join(f"{i+1}. {n}" for i, n in enumerate(names))
    prompt = f"""You are a grocery product name normaliser for an Indian gourmet store.

For EACH numbered product name below, output ONLY the clean English name.
Rules:
- Translate Gujarati/Hindi words to English (e.g. "Bhindi" -> "Okra", "Dudhi" -> "Bottle Gourd")
- If the name already has an English translation after a dash, use that
- Keep brand names as-is (e.g. "Happy Jars", "Barilla", "Wingreens")
- Remove weight/size info like "500g", "1Kg", "(200-250g)" - keep only the product name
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


print("\nNormalising product names with LLM...")
original_names = df["productname"].tolist()
clean_names = []

for start in range(0, len(original_names), BATCH_SIZE):
    batch = original_names[start : start + BATCH_SIZE]
    batch_idx = start // BATCH_SIZE + 1
    total_batches = (len(original_names) + BATCH_SIZE - 1) // BATCH_SIZE
    print(f"  Batch {batch_idx}/{total_batches} ...", end=" ", flush=True)

    try:
        result = normalise_batch(batch)
        clean_names.extend(result)
        print("✓")
    except Exception as e:
        print(f"✗ error: {e} - using raw names")
        clean_names.extend(batch)

    time.sleep(0.3)  # small pause to stay within rate limits

print(f"  Normalised {len(clean_names)} names")

# Add clean names to dataframe
df["clean_name"] = clean_names


# ── 3. Build embedding texts (product | category | description) ───────────────
print("\nBuilding embedding texts...")
embedding_texts = []
for _, row in df.iterrows():
    text = f"{row['clean_name']} | {row['categoryname']} | {row['productdescription']}"
    embedding_texts.append(text)


# ── 4. Build main FAISS index ──────────────────────────────────────────────────
print(f"\nLoading embedding model '{EMBED_MODEL}' ...")
model = SentenceTransformer(EMBED_MODEL)

print("Embedding all products...")
embeddings = model.encode(embedding_texts, show_progress_bar=True, batch_size=64)
embeddings = np.array(embeddings, dtype="float32")

# Normalize for cosine similarity
faiss.normalize_L2(embeddings)

dim = embeddings.shape[1]
main_index = faiss.IndexFlatIP(dim)  # inner product on normalized = cosine sim
main_index.add(embeddings)

faiss.write_index(main_index, str(MAIN_INDEX_FILE))
print(f"Saved main FAISS index ({main_index.ntotal} vectors) -> {MAIN_INDEX_FILE}")


# ── 5. Build per-category indices ──────────────────────────────────────────────
print("\nBuilding per-category indices...")
category_meta = {}

for category in categories:
    # Filter products by category
    cat_mask = df["categoryname"] == category
    cat_df = df[cat_mask]

    if len(cat_df) == 0:
        continue

    cat_embeddings = embeddings[cat_mask.values]
    cat_product_ids = cat_df.index.tolist()

    # Build category-specific index
    cat_index = faiss.IndexFlatIP(dim)
    cat_index.add(cat_embeddings)

    # Save index
    safe_cat_name = re.sub(r'[^\w\s-]', '', category).replace(' ', '_')
    index_file = CATEGORY_INDEX_DIR / f"{safe_cat_name}.faiss"
    faiss.write_index(cat_index, str(index_file))

    # Store metadata
    category_meta[category] = {
        "product_ids": [str(pid) for pid in cat_product_ids],
        "index_file": str(index_file.relative_to(BASE)),
        "count": len(cat_df)
    }
    print(f"  {category}: {len(cat_df)} products")


# ── 6. Save enhanced metadata ──────────────────────────────────────────────────
print("\nSaving metadata...")
meta = {}
for idx, row in df.iterrows():
    meta[str(idx)] = {
        "product_id": str(idx),
        "original_name": row["productname"],
        "clean_name": row["clean_name"],
        "category": row["categoryname"],
        "unit": row["unitname"],
        "description": row["productdescription"][:500] if row["productdescription"] else ""
    }

with open(META_FILE, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print(f"Saved product metadata -> {META_FILE}")

with open(CATEGORY_META_FILE, "w", encoding="utf-8") as f:
    json.dump(category_meta, f, ensure_ascii=False, indent=2)
print(f"Saved category metadata -> {CATEGORY_META_FILE}")


# ── 7. Build grouped products (combine variants) ───────────────────────────────
print("\nGrouping products by name...")
grouped = defaultdict(lambda: {
    "clean_name": "",
    "category": "",
    "description": "",
    "variants": []
})

for idx, row in df.iterrows():
    key = row["clean_name"]
    grouped[key]["clean_name"] = key
    grouped[key]["category"] = row["categoryname"]
    grouped[key]["description"] = row["productdescription"][:500] if row["productdescription"] else ""
    grouped[key]["variants"].append({
        "product_id": str(idx),
        "unit": row["unitname"],
        "original_name": row["productname"]
    })

with open(GROUPED_FILE, "w", encoding="utf-8") as f:
    json.dump(grouped, f, ensure_ascii=False, indent=2)
print(f"Saved grouped products -> {GROUPED_FILE}")
print(f"  {len(grouped)} unique products (from {len(df)} variants)")


# ── 8. Build category examples (for LLM router) ────────────────────────────────
print("\nBuilding category examples for LLM router...")
CATEGORY_EXAMPLES_FILE = DATA / "category_examples.json"

category_examples = {}
for category in categories:
    cat_products = df[df["categoryname"] == category]["clean_name"].unique().tolist()
    # Take up to 8 example products per category
    examples = cat_products[:8] if len(cat_products) >= 8 else cat_products
    category_examples[category] = {
        "examples": examples,
        "count": len(cat_products)
    }

with open(CATEGORY_EXAMPLES_FILE, "w", encoding="utf-8") as f:
    json.dump(category_examples, f, ensure_ascii=False, indent=2)
print(f"Saved category examples -> {CATEGORY_EXAMPLES_FILE}")
print(f"  {len(category_examples)} categories with example products")


# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("✅ Enhanced index build complete!")
print("="*60)
print(f"  Products indexed: {main_index.ntotal}")
print(f"  Categories: {len(category_meta)}")
print(f"  Unique products (grouped): {len(grouped)}")
print(f"\nOutput files:")
print(f"  - {MAIN_INDEX_FILE}")
print(f"  - {META_FILE}")
print(f"  - {CATEGORY_META_FILE}")
print(f"  - {GROUPED_FILE}")
print(f"  - {CATEGORY_EXAMPLES_FILE}")
print(f"  - {CATEGORY_INDEX_DIR}/")
print("\nRun mcp_server.py next.")
