"""
build_index.py
==============
Single script to build all search indices from Sheet1_cleaned.xlsx.

Replaces build_embeddings.py + build_enhanced_index.py.

Columns used: categoryname, productname, unitname, productdescription

Output
------
  data/products_index.faiss      — Main FAISS vector index (all products)
  data/products_meta.json        — id → {original_name, category, unit, description}
  data/products_clean.txt        — one product name per line (for reference)
  data/category_indices/         — Per-category FAISS indices
  data/category_meta.json        — {category: {product_ids, count, index_file}}
  data/category_examples.json    — {category: {examples: [...], count: N}} for LLM router
  data/grouped_products.json     — Products grouped by name with unit variants

Key improvement over old scripts
---------------------------------
- NO LLM normalisation pass (saves Groq API calls, avoids rate limits)
- Embeds: "{productname} | {categoryname} | {productdescription[:300]}"
  → descriptions give semantic richness so "pizza sauce" matches "tomato paste"
- Stores original productname exactly (no cleaning artifacts)

Usage
-----
    pip install sentence-transformers faiss-cpu pandas openpyxl numpy
    python build_index.py
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
DATA = BASE / "data"
EXCEL_FILE = BASE / "Sheet1_cleaned.xlsx"

DATA.mkdir(exist_ok=True)
(DATA / "category_indices").mkdir(exist_ok=True)

MAIN_INDEX_FILE     = DATA / "products_index.faiss"
META_FILE           = DATA / "products_meta.json"
CLEAN_TXT_FILE      = DATA / "products_clean.txt"
GROUPED_FILE        = DATA / "grouped_products.json"
CATEGORY_META_FILE  = DATA / "category_meta.json"
CATEGORY_EXAMPLES_FILE = DATA / "category_examples.json"
CATEGORY_INDEX_DIR  = DATA / "category_indices"

EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_BATCH = 64


# ── 1. Load Excel ──────────────────────────────────────────────────────────────
print("=" * 60)
print("  Slyce Index Builder")
print("=" * 60)

print(f"\n[1/6] Loading {EXCEL_FILE.name} ...")
if not EXCEL_FILE.exists():
    raise FileNotFoundError(f"Excel file not found: {EXCEL_FILE}")

df = pd.read_excel(EXCEL_FILE)
# Normalise column names to lowercase
df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

required = {"categoryname", "productname", "unitname"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in Excel: {missing}. Found: {list(df.columns)}")

# Fill nulls
df["productdescription"] = df.get("productdescription", pd.Series(dtype=str)).fillna("")
df["unitname"] = df["unitname"].fillna("").astype(str).str.strip()
df["productname"] = df["productname"].astype(str).str.strip()
df["categoryname"] = df["categoryname"].astype(str).str.strip()

# Drop rows with empty product name
df = df[df["productname"] != ""].reset_index(drop=True)

categories = df["categoryname"].unique().tolist()
print(f"  Loaded {len(df)} products across {len(categories)} categories")
print(f"  Categories: {categories}")


# ── 2. Build embedding texts ───────────────────────────────────────────────────
print("\n[2/6] Building embedding texts ...")

embedding_texts = []
for _, row in df.iterrows():
    desc = str(row["productdescription"])[:300] if row["productdescription"] else ""
    # Format: "productname | category | description"
    text = f"{row['productname']} | {row['categoryname']}"
    if desc:
        text += f" | {desc}"
    embedding_texts.append(text)

print(f"  {len(embedding_texts)} texts prepared")
print(f"  Example: {embedding_texts[0][:120]}")


# ── 3. Embed all products ──────────────────────────────────────────────────────
print(f"\n[3/6] Embedding with '{EMBED_MODEL}' ...")
model = SentenceTransformer(EMBED_MODEL)

embeddings = model.encode(
    embedding_texts,
    show_progress_bar=True,
    batch_size=EMBED_BATCH,
    normalize_embeddings=True,   # L2-normalize for cosine similarity
)
embeddings = np.array(embeddings, dtype="float32")
dim = embeddings.shape[1]
print(f"  Embeddings shape: {embeddings.shape}")


# ── 4. Build main FAISS index ──────────────────────────────────────────────────
print("\n[4/6] Building main FAISS index ...")
main_index = faiss.IndexFlatIP(dim)   # inner product on normalised vectors = cosine
main_index.add(embeddings)
faiss.write_index(main_index, str(MAIN_INDEX_FILE))
print(f"  Saved: {MAIN_INDEX_FILE} ({main_index.ntotal} vectors)")


# ── 5. Save product metadata ───────────────────────────────────────────────────
print("\n[5/6] Saving metadata ...")

meta = {}
for idx, row in df.iterrows():
    meta[str(idx)] = {
        "product_id": str(idx),
        "original_name": row["productname"],
        "category": row["categoryname"],
        "unit": row["unitname"],
        "description": str(row["productdescription"])[:500] if row["productdescription"] else "",
    }

with open(META_FILE, "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=2)
print(f"  Saved: {META_FILE} ({len(meta)} products)")

# Save clean names TXT (one per line, for reference)
with open(CLEAN_TXT_FILE, "w", encoding="utf-8") as f:
    for row in df.itertuples():
        f.write(f"{row.productname}\n")
print(f"  Saved: {CLEAN_TXT_FILE}")


# ── 6. Build per-category indices + examples ──────────────────────────────────
print("\n[6/6] Building per-category indices & examples ...")

category_meta = {}
category_examples = {}

for category in categories:
    cat_mask = (df["categoryname"] == category).values
    cat_indices_in_df = [i for i, m in enumerate(cat_mask) if m]

    if not cat_indices_in_df:
        continue

    cat_embeddings = embeddings[cat_mask]
    cat_product_ids = [str(i) for i in cat_indices_in_df]

    # Build per-category FAISS index
    cat_index = faiss.IndexFlatIP(dim)
    cat_index.add(cat_embeddings)

    # Save category index with safe filename
    safe_name = re.sub(r"[^\w\s-]", "", category).replace(" ", "_")
    index_path = CATEGORY_INDEX_DIR / f"{safe_name}.faiss"
    faiss.write_index(cat_index, str(index_path))

    # Category metadata
    category_meta[category] = {
        "product_ids": cat_product_ids,
        "index_file": str(index_path.relative_to(BASE)),
        "count": len(cat_product_ids),
    }

    # Category examples (up to 8 unique product names)
    example_names = df[cat_mask]["productname"].unique().tolist()[:8]
    category_examples[category] = {
        "examples": example_names,
        "count": len(cat_product_ids),
    }

    print(f"  {category}: {len(cat_product_ids)} products → {index_path.name}")

with open(CATEGORY_META_FILE, "w", encoding="utf-8") as f:
    json.dump(category_meta, f, ensure_ascii=False, indent=2)
print(f"\n  Saved: {CATEGORY_META_FILE}")

with open(CATEGORY_EXAMPLES_FILE, "w", encoding="utf-8") as f:
    json.dump(category_examples, f, ensure_ascii=False, indent=2)
print(f"  Saved: {CATEGORY_EXAMPLES_FILE}")


# ── 7. Build grouped products (variants) ──────────────────────────────────────
print("\n[7] Building grouped products (variant grouping) ...")

# Group by productname (without unit) within same category
# Key = (productname without unit suffix, category)
grouped: dict = defaultdict(lambda: {
    "clean_name": "",
    "category": "",
    "description": "",
    "variants": []
})

for idx, row in df.iterrows():
    name = row["productname"]
    cat = row["categoryname"]
    # Strip trailing weight/unit patterns for grouping key
    base_name = re.sub(r"\s*[\(\-]?\s*\d+\s*(?:g|kg|ml|l|gm|litre|ltr|piece|pack)\b.*$",
                       "", name, flags=re.IGNORECASE).strip()
    key = f"{base_name}___{cat}"

    grouped[key]["clean_name"] = base_name
    grouped[key]["category"] = cat
    grouped[key]["description"] = str(row["productdescription"])[:300] if row["productdescription"] else ""
    grouped[key]["variants"].append({
        "product_id": str(idx),
        "unit": row["unitname"],
        "original_name": name,
    })

with open(GROUPED_FILE, "w", encoding="utf-8") as f:
    json.dump(grouped, f, ensure_ascii=False, indent=2)
print(f"  Saved: {GROUPED_FILE} ({len(grouped)} unique products from {len(df)} rows)")


# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  ✅ Index build complete!")
print("=" * 60)
print(f"  Products indexed : {main_index.ntotal}")
print(f"  Categories       : {len(category_meta)}")
print(f"  Grouped products : {len(grouped)}")
print(f"\n  Output files:")
print(f"    {MAIN_INDEX_FILE.relative_to(BASE)}")
print(f"    {META_FILE.relative_to(BASE)}")
print(f"    {CLEAN_TXT_FILE.relative_to(BASE)}")
print(f"    {CATEGORY_META_FILE.relative_to(BASE)}")
print(f"    {CATEGORY_EXAMPLES_FILE.relative_to(BASE)}")
print(f"    {GROUPED_FILE.relative_to(BASE)}")
print(f"    data/category_indices/ ({len(category_meta)} files)")
print(f"\n  Run next: python mcp_server.py")
