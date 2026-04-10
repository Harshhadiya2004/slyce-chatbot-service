# Smart Search — How It Works

Complete technical reference for the Slyce smart search pipeline.

---

## Overview

Smart search is a **3-stage pipeline** that combines:
1. **Sentence embeddings** (all-MiniLM-L6-v2) for semantic similarity
2. **FAISS vector indices** for fast nearest-neighbour retrieval
3. **LLM category routing** (Gemini 2.0 Flash via OpenRouter) to decide *where* to search

```
User Query
    │
    ▼
[1] Translate to English          ← Sarvam AI (or OpenRouter fallback)
    │
    ▼
[2] LLM Category Router           ← Gemini 2.0 Flash (category_router.py)
    │   Picks 1–3 categories
    ▼
[3] Embed query                   ← all-MiniLM-L6-v2 (384-dim vector)
    │
    ▼
[4] FAISS search per category     ← IndexFlatIP (cosine similarity)
    │   Top 5 per category, score ≥ 0.35
    ▼
[5] Group by product name         ← combine unit variants (500g, 1kg, etc.)
    │
    ▼
[6] Return structured results     ← {found, products[], is_fallback, categories_searched}
```

---

## Files Involved

| File | Role |
|---|---|
| `build_index.py` | **One-time** index builder — runs offline |
| `mcp_server.py` | Serves `/smart_search` endpoint, orchestrates the pipeline |
| `category_router.py` | LLM-based category selection |
| `data/products_index.faiss` | Main FAISS index (all 1874 products) |
| `data/category_indices/*.faiss` | Per-category FAISS indices (22 files) |
| `data/products_meta.json` | product_id → name, category, unit, description |
| `data/category_meta.json` | category → product_ids + index file path |
| `data/category_examples.json` | category → sample product names (fed to LLM router) |
| `data/grouped_products.json` | Products grouped by base name + unit variants |

---

## Stage 1 — Index Building (`build_index.py`)

Run **once** before starting the server. Reads `Sheet1_cleaned.xlsx`.

### Embedding Text Format

Each product is embedded as a single string:

```
"{productname} | {categoryname} | {productdescription[:300]}"
```

**Why include category and description?**  
So that semantic queries like *"pizza sauce"* can match *"Bella Cucina Puttanesca Pasta & Pizza Sauce"* even if the word "pizza" only appears in the description.

### Embedding Model

```
Model : all-MiniLM-L6-v2  (sentence-transformers)
Output: 384-dimensional float32 vectors
Norm  : L2-normalized before indexing (enables cosine similarity via dot product)
```

### FAISS Index Type

```python
faiss.IndexFlatIP(dim)   # Inner Product on L2-normalized vectors = Cosine similarity
```

`IndexFlatIP` = exact brute-force search (no approximation). Chosen because:
- Catalogue is small (≤ 2000 products) — exact search is fast enough
- No accuracy loss from quantization or clustering

### What Gets Built

```
data/products_index.faiss          ← all products in one index
data/category_indices/Vegetables.faiss
data/category_indices/Exotic_Cheeses.faiss
... (22 category files total)

data/products_meta.json            ← {product_id: {name, category, unit, description}}
data/category_meta.json            ← {category: {product_ids: [...], index_file, count}}
data/category_examples.json        ← {category: {examples: [top 8 names], count}}
data/grouped_products.json         ← {base_name___category: {variants: [{unit, product_id}]}}
```

---

## Stage 2 — Translation (`mcp_server.py → translate_to_english()`)

If the query contains non-ASCII characters (Gujarati/Hindi script), it is translated before embedding:

```
Priority 1: Sarvam AI  (api.sarvam.ai/translate)
            source: gu-IN, target: en-IN
Priority 2: OpenRouter LLM fallback
            prompt: "Translate grocery item to English. Output ONLY the name."
Priority 3: Use original query as-is
```

If the query is already ASCII (English), this step is skipped entirely.

---

## Stage 3 — LLM Category Router (`category_router.py`)

The most important decision: **which of the 22 category FAISS indices to search**.

### Why not just search the main index?

The main index has all 1874 products. Searching it returns the top-5 globally — which for a query like *"pizza toppings"* would likely return only pizza sauces (Gourmet category). The category router ensures the right mix of categories (Vegetables + Exotic Cheeses) is searched.

### How the Router Works

**Input sent to Gemini 2.0 Flash:**
```
User Query: "pizza toppings"
English Query: "pizza toppings"

Available Categories with Example Products:
• Vegetables (107 products): Potato, Onion, Tomato, Bhindi, Cauliflower
• Exotic Cheeses (141 products): Mozzarella, Cheddar, Parmesan, Cream Cheese
• Gourmet & World Food (695 products): Pasta Sauce, Olive Oil, Pasta, Vinegar
• Dairy Products (45 products): Milk, Paneer, Curd, Butter
... (all 22 categories)
```

**LLM Output (JSON only, temperature=0.1):**
```json
{
  "categories": ["Vegetables", "Exotic Cheeses"],
  "search_type": "multi_category",
  "reasoning": "Pizza toppings — fresh vegetables and melty cheeses",
  "is_fallback": false,
  "original_intent": "pizza toppings"
}
```

### Search Types

| `search_type` | Meaning | Example Query |
|---|---|---|
| `direct` | Single specific product | `"potato"`, `"paneer"`, `"milk"` |
| `multi_category` | Use-case spanning multiple categories | `"pizza toppings"`, `"healthy breakfast"`, `"sandwich fillings"` |
| `fallback` | Product not sold — show ingredients instead | `"juice"`, `"smoothie"`, `"soup"` |

### Fallback Mode

When the user asks for something Slyce doesn't sell as a ready product (e.g. *"orange juice"*), the router sets `is_fallback: true` and routes to **ingredient categories**:

```
"juice"    → Exotic Fruits + Vegetables
"smoothie" → Exotic Fruits + Super Food + Dairy Products
"soup"     → Vegetables + Gourmet & World Food
```

The bot's reply is then adjusted: *"We don't carry ready-made juice, but here are fresh fruits perfect for juicing at home! 🍊"*

### Fallback for No API Key

If `OPEN_ROUTE_API_KEY` is missing, the router falls back to **keyword matching** (`_default_routing()`):

```python
"Vegetables": ["vegetable", "bhindi", "aloo", "potato", "tomato", ...]
"Exotic Fruits": ["fruit", "apple", "juice", "smoothie", ...]
"Exotic Cheeses": ["cheese", "mozzarella", "pizza topping", ...]
...
```

If no keyword matches, defaults to the largest category by product count.

---

## How the Category Connects to Products — The Link Explained

After the LLM router returns e.g. `["Vegetables", "Exotic Cheeses"]`, the server needs to know:
1. **Which FAISS index file** holds the vectors for that category
2. **Which product IDs** those FAISS positions map to

This is answered by **two data structures loaded at server startup**:

### `category_meta.json` — The Index Map

```json
{
  "Vegetables": {
    "product_ids": ["0", "1", "2", "5", "9", ...],   ← global product IDs in this category
    "index_file":  "data/category_indices/Vegetables.faiss",
    "count": 107
  },
  "Exotic Cheeses": {
    "product_ids": ["210", "211", "213", ...],
    "index_file":  "data/category_indices/Exotic_Cheeses.faiss",
    "count": 141
  }
}
```

### `products_meta.json` — The Product Lookup

```json
{
  "0":  { "original_name": "Bhindi", "category": "Vegetables", "unit": "500g", ... },
  "1":  { "original_name": "Potato", "category": "Vegetables", "unit": "1Kg",  ... },
  "210": { "original_name": "Mozzarella 200g", "category": "Exotic Cheeses", ... }
}
```

### What Happens at Server Startup

When `mcp_server.py` starts, it pre-loads **all 22 category FAISS indices into RAM**:

```python
category_indices: Dict[str, faiss.IndexFlatIP] = {}

for cat_name, cat_info in category_meta.items():
    index_path = Path(cat_info.get("index_file", ""))
    category_indices[cat_name] = faiss.read_index(str(index_path))
    # e.g. category_indices["Vegetables"] = <FAISS index with 107 vectors>
```

So `category_indices` is a **dict of in-memory FAISS indices**, keyed by category name.

### The Position → Product ID Mapping

This is the critical piece. Each category FAISS index stores vectors at **positions 0, 1, 2, ...** — but those positions are **not** the same as global product IDs.

```
Vegetables FAISS index positions:  0      1       2       3      4  ...
Actual global product_ids:        "0"    "1"     "2"     "5"    "9" ...
                                   ↑
                          stored in category_meta["Vegetables"]["product_ids"]
```

So after FAISS returns a position `idx`, the server maps it back:

```python
cat_product_ids = category_meta["Vegetables"]["product_ids"]
# ["0", "1", "2", "5", "9", ...]

pid = cat_product_ids[idx]          # map FAISS position → real product_id
product_info = meta[pid]            # look up name, unit, description
```

### Full Connection Chain

```
LLM says: "Vegetables"
    │
    ├─► category_indices["Vegetables"]        → the FAISS index in RAM
    ├─► category_meta["Vegetables"]["product_ids"] → position→ID mapping
    └─► products_meta[pid]                    → product name, unit, description

Query vector → FAISS.search() → position 3 → product_id "5" → "Tomato 500g"
```

### Why Per-Category Indices Instead of One Main Index?

If you searched the **main index** (all 1874 products) for `"pizza toppings"`:
- FAISS returns the **globally** top-5 similar vectors
- Those top-5 would likely all be from Gourmet & World Food (pizza sauces, seasonings)
- You'd **never see Vegetables or Cheeses** because they rank lower globally

With per-category indices:
- You search **Vegetables** index → top-5 vegetables relevant to pizza
- You search **Exotic Cheeses** index → top-5 cheeses relevant to pizza
- Both sets returned together → meaningful multi-category results

---

## Stage 4 — FAISS Vector Search (`mcp_server.py → search_in_category()`)

### The Two Jobs: Category vs. Query Vector

This is the most important concept to understand:

```
Category Router  →  decides WHICH index files to open   (the search space)
Query Vector     →  decides WHAT scores high inside      (the relevance ranking)
```

The category router **narrows the search space** from 1874 products down to ~300 (across 3 categories).  
The query vector then **ranks those ~300** by relevance and picks the top 5 from each.

---

### Step 1 — Query Gets Embedded into a Vector

```
"pizza toppings"  →  all-MiniLM-L6-v2  →  [0.12, -0.45, 0.33, ...]  (384 numbers)
```

This vector **encodes the semantic meaning** of "pizza toppings". It sits close in 384-dimensional space to vectors for "mozzarella", "capsicum", "cherry tomato", "basil" — because the model was trained on billions of sentences and learned these word associations.

---

### Step 2 — The Same Query Vector Searches Every Selected Category

```python
query_vec = embed_model.encode(["pizza toppings"])
faiss.normalize_L2(query_vec)

for cat in ["Vegetables", "Exotic Cheeses", "Exotic Vegetables"]:
    scores, ids = category_indices[cat].search(query_vec, k=5)
```

The **same vector** is reused for every category — only the index being searched changes.

---

### Step 3 — FAISS Computes Cosine Similarity Against Every Product in That Category

Inside the **Vegetables** index (107 product vectors), FAISS compares the query vector against every stored product vector:

```
"pizza toppings" vector  vs  "Capsicum 500g | Vegetables | ..."        → 0.61 ✅ returned
"pizza toppings" vector  vs  "Cherry Tomatoes | Vegetables | ..."      → 0.58 ✅ returned
"pizza toppings" vector  vs  "Baby Corn | Vegetables | ..."            → 0.54 ✅ returned
"pizza toppings" vector  vs  "Bitter Gourd | Vegetables | ..."         → 0.28 ❌ below threshold
"pizza toppings" vector  vs  "Drumstick | Vegetables | ..."            → 0.22 ❌ below threshold
```

Inside the **Exotic Cheeses** index (141 product vectors):

```
"pizza toppings" vector  vs  "Mozzarella 200g | Exotic Cheeses | ..."  → 0.79 ✅ returned
"pizza toppings" vector  vs  "Parmesan | Exotic Cheeses | ..."         → 0.71 ✅ returned
"pizza toppings" vector  vs  "Blue Cheese | Exotic Cheeses | ..."      → 0.38 ✅ returned
"pizza toppings" vector  vs  "Cream Cheese | Exotic Cheeses | ..."     → 0.36 ✅ returned
```

---

### Why Does "Mozzarella" Score High for "Pizza Toppings"?

During `build_index.py`, mozzarella was embedded as:

```
"Mozzarella 200g | Exotic Cheeses | Fresh mozzarella, perfect for pizza, salads and pasta"
```

The embedding model learned from training data that **mozzarella ↔ pizza** is a strong association. So both vectors point in a similar direction in 384-dim space → high cosine similarity score.

The same applies to capsicum, cherry tomatoes, olives etc. — the model knows these are pizza-relevant even without exact keyword matches.

---

### Step 4 — Map FAISS Position → Real Product ID → Product Details

```python
# FAISS returns positions (0, 1, 2...) inside the category index — not global product IDs
scores, ids = cat_index.search(query_vec, k=5)

cat_product_ids = category_meta["Vegetables"]["product_ids"]
# ["0", "1", "2", "5", "9", ...]   ← stored during build_index.py

for score, idx in zip(scores[0], ids[0]):
    if score < 0.35:
        continue                        # discard low-confidence matches

    pid = cat_product_ids[idx]          # position 3 → product_id "5"
    product_info = meta[pid]            # look up "Tomato 500g", unit, description
```

---

### Similarity Score Reference

| Score Range | Meaning |
|---|---|
| `≥ 0.80` | Near-exact match (e.g. "mozzarella" → Mozzarella) |
| `0.50–0.79` | Strong semantic match (e.g. "pizza topping" → Capsicum) |
| `0.35–0.49` | Reasonable match, included |
| `< 0.35` | Too weak — discarded |

**Why cosine similarity (not keyword search)?**  
It measures the *angle* between embedding vectors, not string overlap — so *"bhindi"* matches *"Okra / Lady Finger 500g"*, and *"pizza toppings"* matches *"Mozzarella"* even though none of those words appear in each other.

---

## Stage 5 — Product Grouping (`mcp_server.py → group_products_by_name()`)

Raw FAISS results may return the same product in multiple units:
```
Potato 500g   (product_id: 12)
Potato 1Kg    (product_id: 13)
Potato 2Kg    (product_id: 14)
```

These are grouped into a single card:
```json
{
  "clean_name": "Potato",
  "category": "Vegetables",
  "units": ["500g", "1Kg", "2Kg"],
  "product_ids": ["12", "13", "14"],
  "similarity": 0.82
}
```

**Grouping key:** `"{clean_name}___{category}"` — so two products with the same name but different categories remain separate cards.

**Sorting:** Groups sorted by `max_similarity` descending — most relevant product appears first.

---

## Stage 6 — Result Capping

```
Single category selected  → top 5 grouped products
Multiple categories       → top 5 per category (capped per-category)
```

This ensures multi-category results aren't dominated by one category.

---

## Full Example: "pizza toppings"

```
Query: "pizza toppings"

[Translate]     Already English → skip

[CategoryRouter] LLM call →
  categories: ["Vegetables", "Exotic Cheeses"]
  search_type: multi_category
  is_fallback: false

[Embed]         "pizza toppings" → 384-dim vector

[FAISS Vegetables]    Top 5 results:
  Cherry Tomatoes (0.61), Capsicum (0.58), Onion (0.55),
  Baby Spinach (0.52), Mushroom (0.51)

[FAISS Exotic Cheeses]  Top 5 results:
  Mozzarella (0.79), Parmesan (0.71), Cheddar (0.65),
  Cream Cheese (0.58), Gouda (0.54)

[Group]         Combine unit variants per product

[Response]
  found: true
  is_fallback: false
  categories_searched: ["Vegetables", "Exotic Cheeses"]
  products: [Mozzarella (units: 200g, 500g), Parmesan (...), ..., Cherry Tomatoes (...), ...]
```

---

## Full Example: "I want juice"

```
Query: "juice"

[Translate]     Already English → skip

[CategoryRouter] LLM call →
  categories: ["Exotic Fruits", "Vegetables"]
  search_type: fallback
  is_fallback: true
  reasoning: "We don't carry ready-made juices — showing fresh fruits and
              vegetables to make juice at home"

[Embed]         "juice" → 384-dim vector

[FAISS Exotic Fruits]   Top 5: Orange, Kiwi, Pomegranate, Watermelon, Apple
[FAISS Vegetables]      Top 5: Carrot, Beetroot, Cucumber, Ginger, Amla

[Response]
  found: true
  is_fallback: true
  Bot reply: "We don't carry ready-made juice, but these fresh fruits
              and veggies are perfect for juicing at home! 🍊"
```

---

## API Reference

### `POST /smart_search`

**Request:**
```json
{ "query": "pizza toppings" }
```

**Response:**
```json
{
  "query": "pizza toppings",
  "english_query": "pizza toppings",
  "found": true,
  "search_type": "multi_category",
  "is_fallback": false,
  "reasoning": "Pizza toppings — fresh vegetables and melty cheeses",
  "original_intent": "pizza toppings",
  "categories_searched": ["Vegetables", "Exotic Cheeses"],
  "products": [
    {
      "clean_name": "Mozzarella",
      "category": "Exotic Cheeses",
      "units": ["200g", "500g"],
      "product_ids": ["304", "305"],
      "original_names": ["Mozzarella 200g", "Mozzarella 500g"],
      "similarity": 0.79
    }
  ]
}
```

---

## Configuration Constants

```python
# mcp_server.py
EMBED_MODEL    = "all-MiniLM-L6-v2"   # sentence-transformers model
TOP_K          = 5                      # max results per FAISS search
SIM_THRESHOLD  = 0.35                   # minimum cosine similarity to include

# category_router.py
ROUTER_MODEL   = "google/gemini-2.0-flash-001"   # LLM for category routing
MAX_CATEGORIES = 3                                # max categories per query
TEMPERATURE    = 0.1                              # low = consistent routing
```

---

## Technology Stack Summary

| Component | Technology | Why |
|---|---|---|
| Embedding model | `all-MiniLM-L6-v2` | Fast, 384-dim, multilingual-friendly, runs locally |
| Vector index | FAISS `IndexFlatIP` | Exact cosine search, no accuracy loss, fast for <2000 items |
| Category routing | Gemini 2.0 Flash (OpenRouter) | Fast LLM, cheap, understands context and intent |
| Translation | Sarvam AI + OpenRouter fallback | Gujarati/Hindi → English for embedding |
| Index format | Per-category `.faiss` files | Faster focused search vs. filtering main index |
| Grouping | In-memory dict grouping | Combines unit variants into single product cards |
