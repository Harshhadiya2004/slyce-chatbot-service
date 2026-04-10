# Slyce Chatbot - Smart Search Deep Dive

This document explains how the intelligent search system works, including embedding generation, FAISS indexing, and the multi-pass search algorithm.

---

## Overview

The Slyce smart search system uses a **dual-vector search approach** that combines:

1. **Semantic Vector Search** - FAISS with sentence embeddings
2. **LLM Category Routing** - Intelligent category selection
3. **Query Expansion** - LLM-generated synonyms and rewrites
4. **Product Grouping** - Combining product variants

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        SMART SEARCH PIPELINE                                 │
└─────────────────────────────────────────────────────────────────────────────┘

User Query: "pizza toppings"
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  1. TRANSLATION (if needed)                                                  │
│  Sarvam AI / OpenRouter fallback                                             │
│  Gujarati: "પિઝા ટોપિંગ્સ" → English: "pizza toppings"                      │
└─────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  2. CATEGORY ROUTING (LLM)                                                   │
│  CategoryRouter with Gemini                                                  │
│  Input: query + category examples                                            │
│  Output: ["Vegetables", "Exotic Cheeses"]                                    │
│  Type: multi_category                                                        │
└─────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  3. DUAL-VECTOR SEARCH (3 Passes)                                            │
│                                                                              │
│  PASS 1: Original Query                                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  Embed "pizza toppings" → [0.12, -0.34, 0.56, ...] (384 dims)       │    │
│  │  Search Vegetables index → Top 10 results                            │    │
│  │  Search Cheeses index → Top 10 results                               │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  PASS 2: LLM Item Expansion                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  LLM: "For pizza toppings, you need capsicum, olives, mushroom"     │    │
│  │  Embed each item separately → Search → Merge scores (0.9x discount) │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  PASS 3: Query Rewriting                                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐    │
│  │  LLM rewrites: "pizza garnish", "pizza vegetable toppings"           │    │
│  │  Embed rewrites → Search → Merge scores (0.9x discount)             │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  4. SCORE MERGING                                                            │
│  MAX aggregation per product_id                                              │
│  Original matches ranked higher (no discount)                                │
│  Expanded/rewritten matches get 0.9x discount                                │
└─────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  5. PRODUCT GROUPING                                                         │
│  Combine variants:                                                           │
│  Capsicum (250g) + Capsicum (500g) + Capsicum (1kg)                          │
│  → Single product with units: ["250g", "500g", "1kg"]                        │
└─────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  6. NAME-RELEVANCE FILTER                                                    │
│  Drop results whose name doesn't contain query words                         │
│  (unless similarity >= 0.55)                                                 │
└─────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  7. RESULTS                                                                  │
│  Max 5 products per category, sorted by similarity                           │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Embedding Generation

### Model: `all-MiniLM-L6-v2`

| Property | Value |
|----------|-------|
| Model Name | `sentence-transformers/all-MiniLM-L6-v2` |
| Dimensions | 384 |
| Max Sequence Length | 256 tokens |
| Model Size | ~80MB |
| Speed | Very fast (~14ms per sentence) |

### Embedding Text Format

Each product is embedded using this format:

```python
embedding_text = f"{productname} | {categoryname} | {description[:300]}"
```

**Example:**
```
"Organic Bhindi (Okra) | Exotic Vegetables | Fresh organic okra, perfect for Indian curries and stir-fries. High in fiber and vitamins."
```

### Embedding Process

**File:** [build_index.py](../MCP/build_index.py)

```python
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Build embedding texts
for _, row in df.iterrows():
    desc = str(row["productdescription"])[:300] if row["productdescription"] else ""
    text = f"{row['productname']} | {row['categoryname']}"
    if desc:
        text += f" | {desc}"
    embedding_texts.append(text)

# Generate embeddings (L2-normalized for cosine similarity)
embeddings = model.encode(
    embedding_texts,
    batch_size=64,
    normalize_embeddings=True  # L2 normalization
)
embeddings = np.array(embeddings, dtype="float32")
```

### Why This Format Works

| Component | Purpose |
|-----------|---------|
| `productname` | Exact matching for specific searches |
| `categoryname` | Category context for ambiguous queries |
| `description` | Semantic richness for related concepts |

**Example:**
- Query: "pizza sauce"
- Product: "Tomato Paste | Gourmet & World Food | Rich concentrated tomato paste, perfect base for pizzas and pasta sauces"
- Even though "pizza sauce" ≠ "tomato paste", the description creates semantic similarity

---

## FAISS Index Structure

### Index Types

```python
# Main index - Inner Product (cosine similarity on normalized vectors)
main_index = faiss.IndexFlatIP(dim)  # 384 dimensions
main_index.add(embeddings)
```

### Files Generated

**Directory:** `MCP/data/`

| File | Size | Purpose |
|------|------|---------|
| `products_index.faiss` | ~2.8 MB | Main index (2,876 products) |
| `products_meta.json` | ~708 KB | Product ID → metadata mapping |
| `category_meta.json` | ~30 KB | Category → product IDs mapping |
| `category_examples.json` | ~8.6 KB | Category → example products |
| `grouped_products.json` | ~848 KB | Products grouped by name |
| `category_indices/*.faiss` | varies | Per-category FAISS indices |

### Per-Category Indices

Each category has its own FAISS index for targeted search:

```
data/category_indices/
├── Vegetables.faiss
├── Exotic_Fruits.faiss
├── Exotic_Cheeses.faiss
├── Dairy_Products.faiss
├── Gourmet_World_Food.faiss
└── ... (15+ categories)
```

**Benefits:**
- Faster search (smaller indices)
- Better relevance (category-specific)
- Enables multi-category search

### Metadata Structure

**products_meta.json:**
```json
{
  "123": {
    "product_id": "123",
    "original_name": "Bhindi (Okra) 500g",
    "category": "Exotic Vegetables",
    "unit": "500g",
    "description": "Fresh bhindi, perfect for Indian cooking..."
  }
}
```

**category_meta.json:**
```json
{
  "Vegetables": {
    "product_ids": ["1", "5", "12", "45", ...],
    "index_file": "data/category_indices/Vegetables.faiss",
    "count": 150
  }
}
```

---

## Search Algorithm

### Step 1: Query Translation

**File:** [mcp_server.py](../MCP/mcp_server.py) - `translate_to_english()`

```python
def translate_to_english(user_query: str) -> str:
    # If already English, return as-is
    if all(ord(c) < 128 or c.isspace() for c in user_query):
        return user_query

    # Use Sarvam AI for translation
    response = requests.post(
        "https://api.sarvam.ai/translate",
        headers={"api-subscription-key": SARVAM_API_KEY},
        json={
            "input": user_query,
            "source_language_code": "gu-IN",
            "target_language_code": "en-IN",
        }
    )
    return response.json()["translated_text"]
```

**Supported Languages:**
- Hindi (hi-IN)
- Gujarati (gu-IN)
- English (en-IN)
- +8 more Indian languages

---

### Step 2: Category Routing

**File:** [category_router.py](../MCP/category_router.py)

The LLM determines which categories to search based on the query type:

| Search Type | Example Query | Categories |
|-------------|---------------|------------|
| `direct` | "potato" | ["Vegetables"] |
| `multi_category` | "pizza toppings" | ["Vegetables", "Exotic Cheeses"] |
| `fallback` | "juice" | ["Exotic Fruits", "Vegetables"] |

**LLM Prompt (simplified):**
```
You are a category router for Slyce, a premium grocery store.

User Query: "pizza toppings"
English Query: "pizza toppings"

Available Categories:
• Vegetables (150 products): Potato, Onion, Tomato, Capsicum, Mushroom
• Exotic Cheeses (141 products): Mozzarella, Cheddar, Parmesan, Cream Cheese
• ...

Rules:
1. DIRECT PRODUCT (specific item): Select ONE category
2. USE-CASE / TOPPINGS: Select MULTIPLE categories (max 3)
3. MAKING SOMETHING (juice, soup): Select RAW INGREDIENTS, set is_fallback: true

Respond in JSON:
{categories: [...], search_type: "...", reasoning: "...", is_fallback: true/false}
```

**Response:**
```json
{
  "categories": ["Vegetables", "Exotic Cheeses"],
  "search_type": "multi_category",
  "reasoning": "Pizza toppings — fresh vegetables and melty cheeses",
  "is_fallback": false,
  "original_intent": "pizza toppings"
}
```

---

### Step 3: Dual-Vector Search

**File:** [mcp_server.py](../MCP/mcp_server.py) - `dual_vector_search()`

This is the core search innovation - combining multiple search passes:

```python
def dual_vector_search(english_query: str, categories: list, k: int = 10) -> dict[str, float]:
    scores: dict[str, float] = {}

    # ── PASS 1: Original Query Vector ─────────────────────────
    original_vec = embed_query(english_query)
    for cat in categories:
        hits = search_in_category(cat, original_vec, k=k)
        for h in hits:
            pid = h["product_id"]
            scores[pid] = max(scores.get(pid, 0.0), h["similarity"])

    # ── PASS 2: LLM Item Expansion ───────────────────────────
    expansion_data = llm_expand_query(english_query, categories)
    expansions = expansion_data["expansions"]

    for cat, items in expansions.items():
        for item in items:
            item_vec = embed_query(item)
            hits = search_in_category(cat, item_vec, k=3)
            for h in hits:
                pid = h["product_id"]
                discounted = h["similarity"] * 0.9  # Discount for expanded
                scores[pid] = max(scores.get(pid, 0.0), discounted)

    # ── PASS 3: Query Rewriting ───────────────────────────────
    rewrites = expansion_data["rewrites"]

    for rewrite in rewrites:
        rewrite_vec = embed_query(rewrite)
        for cat in categories:
            hits = search_in_category(cat, rewrite_vec, k=5)
            for h in hits:
                pid = h["product_id"]
                discounted = h["similarity"] * 0.9
                scores[pid] = max(scores.get(pid, 0.0), discounted)

    return scores
```

**LLM Expansion Example:**

Query: `"pizza toppings"`

LLM Response:
```json
{
  "expansions": {
    "Vegetables": ["capsicum", "mushroom", "olives", "onion", "tomato"],
    "Exotic Cheeses": ["mozzarella", "cheddar", "parmesan"]
  },
  "rewrites": ["pizza garnish", "pizza vegetable toppings"]
}
```

**Score Merging Logic:**

| Source | Discount | Reason |
|--------|----------|--------|
| Original query | 1.0x (no discount) | Direct matches should rank highest |
| LLM expansion | 0.9x | Expanded terms may be less relevant |
| Query rewrite | 0.9x | Rewrites are approximations |

---

### Step 4: Product Grouping

**File:** [mcp_server.py](../MCP/mcp_server.py) - `group_products_by_name()`

Combines product variants into single entries:

```python
def group_products_by_name(products: list) -> list:
    grouped = {}

    for p in products:
        name_key = p.get("clean_name") or p.get("original_name", "unknown")
        key = f"{name_key}___{p.get('category', '')}"

        if key not in grouped:
            grouped[key] = {
                "clean_name": name_key,
                "category": p.get("category", ""),
                "units": [],
                "product_ids": [],
                "similarity": p["similarity"]
            }

        # Add variant info
        if p["unit"] not in grouped[key]["units"]:
            grouped[key]["units"].append(p["unit"])
        grouped[key]["product_ids"].append(p["product_id"])

    return sorted(grouped.values(), key=lambda x: -x["similarity"])
```

**Before Grouping:**
```json
[
  {"product_id": "42", "original_name": "Capsicum (250g)", "similarity": 0.82},
  {"product_id": "43", "original_name": "Capsicum (500g)", "similarity": 0.81},
  {"product_id": "44", "original_name": "Capsicum (1kg)", "similarity": 0.80}
]
```

**After Grouping:**
```json
[
  {
    "clean_name": "Capsicum",
    "category": "Vegetables",
    "units": ["250g", "500g", "1kg"],
    "product_ids": ["42", "43", "44"],
    "similarity": 0.82
  }
]
```

---

### Step 5: Name-Relevance Filter

Prevents unrelated category-mates from leaking into results:

```python
# For "apple" query in "Exotic Fruits" category
# Without filter: might return Apple, Orange, Peach, Banana (all in same category)
# With filter: only returns products with "apple" in name (or very high similarity)

query_words = {"apple", "appl"}  # Stemmed

def name_contains_query_word(group: dict) -> bool:
    name_text = " ".join(group.get("original_names", [])).lower()
    for word in query_words:
        if word in name_text:
            return True
    return False

# Keep if name matches OR similarity is very high (>= 0.55)
filtered = [
    g for g in grouped_results
    if name_contains_query_word(g) or g.get("similarity", 0) >= 0.55
]
```

---

## Configuration Parameters

**File:** [mcp_server.py](../MCP/mcp_server.py)

| Parameter | Value | Description |
|-----------|-------|-------------|
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `TOP_K` | `5` | Max results per category |
| `SIM_THRESHOLD` | `0.35` | Minimum similarity score |
| `HIGH_SIM` | `0.55` | Threshold for name-mismatch bypass |
| `EXPANSION_DISCOUNT` | `0.9` | Score multiplier for expanded results |
| `MAX_CATEGORIES` | `3` | Max categories to search |

---

## Example Search Queries

### Example 1: Direct Product Search

**Query:** `"bhindi"`

```
Step 1: Translation
  "bhindi" → "bhindi" (already English)

Step 2: Category Routing
  Categories: ["Exotic Vegetables"]
  Type: direct

Step 3: Dual-Vector Search
  Pass 1: Embed "bhindi" → Search Exotic Vegetables
  Pass 2: LLM expansion: ["okra", "lady finger"] → Search
  Pass 3: Rewrites: ["bhindi vegetable", "okra indian"] → Search

Step 4: Group & Filter
  Combine variants, filter by name

Results:
  [
    {
      "clean_name": "Bhindi (Okra)",
      "units": ["250g", "500g", "1kg"],
      "similarity": 0.89
    }
  ]
```

### Example 2: Multi-Category Search

**Query:** `"pizza toppings"`

```
Step 1: Translation
  "pizza toppings" → "pizza toppings"

Step 2: Category Routing
  Categories: ["Vegetables", "Exotic Cheeses"]
  Type: multi_category

Step 3: Dual-Vector Search
  Pass 1: Search both categories with "pizza toppings"
  Pass 2: LLM expansion:
    Vegetables: ["capsicum", "mushroom", "olives", "onion"]
    Cheeses: ["mozzarella", "cheddar", "parmesan"]
  Pass 3: Rewrites: ["pizza garnish", "pizza ingredients"]

Step 4: Group & Filter
  Max 5 per category

Results:
  [
    {"clean_name": "Capsicum", "category": "Vegetables", "units": [...], "similarity": 0.75},
    {"clean_name": "Mushroom", "category": "Vegetables", "units": [...], "similarity": 0.72},
    {"clean_name": "Mozzarella", "category": "Exotic Cheeses", "units": [...], "similarity": 0.82},
    {"clean_name": "Cheddar", "category": "Exotic Cheeses", "units": [...], "similarity": 0.78},
    ...
  ]
```

### Example 3: Fallback Search

**Query:** `"orange juice"`

```
Step 1: Translation
  "orange juice" → "orange juice"

Step 2: Category Routing
  Categories: ["Exotic Fruits"]
  Type: fallback
  Reasoning: "We don't carry ready-made juice — showing oranges to make fresh juice"

Step 3: Dual-Vector Search
  Pass 1: Search Exotic Fruits for "orange juice"
  Pass 2: LLM expansion: ["orange", "citrus", "fresh orange"]
  Pass 3: Rewrites: ["fresh oranges", "juicing oranges"]

Step 4: Group & Filter
  is_fallback: true

Results:
  [
    {"clean_name": "Orange", "units": ["1kg", "2kg"], "similarity": 0.68},
    ...
  ]

Bot Response: "We don't have ready-made orange juice, but here are fresh oranges you can juice at home!"
```

---

## Performance Metrics

| Metric | Value |
|--------|-------|
| Products Indexed | 2,876 |
| Categories | 15+ |
| Embedding Dimensions | 384 |
| Search Latency | ~200-500ms (including LLM calls) |
| LLM Calls per Search | 2 (routing + expansion) |
| Index Size | ~2.8 MB |

---

## File Reference

| File | Purpose |
|------|---------|
| [build_index.py](../MCP/build_index.py) | Build FAISS indices from Excel |
| [mcp_server.py](../MCP/mcp_server.py) | Search endpoints and dual-vector search |
| [category_router.py](../MCP/category_router.py) | LLM category routing |
| [data/products_index.faiss](../MCP/data/products_index.faiss) | Main FAISS index |
| [data/category_indices/](../MCP/data/category_indices/) | Per-category indices |

---

## See Also

- [SYSTEM_FLOW.md](./SYSTEM_FLOW.md) - Architecture and data flow
- [SETUP_GUIDE.md](./SETUP_GUIDE.md) - How to set up the project
