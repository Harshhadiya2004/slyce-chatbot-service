"""
mcp_server.py
=============
Slyce MCP Server — exposes 4 tools to the chatbot LLM:

  search_products(query)            → find matching products from Slyce catalogue
  add_to_cart(product_id, qty, unit)→ add a confirmed product to cart
  view_cart()                       → return current cart contents
  remove_from_cart(product_id)      → remove a product from cart

The chatbot (classify_intent_entity.py) calls this server via HTTP.
The server runs locally on http://localhost:8000

Usage
-----
    python mcp_server.py
"""

import os, json, re
from pathlib import Path
from typing import Optional, Dict, List
from collections import defaultdict
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import uvicorn
import requests

# Import category router
from category_router import route_categories

# Explicitly load .env from the MCP root (same directory as this file)
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# ── paths ──────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
DATA       = BASE / "data"
INDEX_FILE = DATA / "products_index.faiss"
META_FILE  = DATA / "products_meta.json"
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K       = 5          # max candidates from FAISS
SIM_THRESHOLD = 0.35     # minimum cosine similarity to return a result

OPENROUTER_API_KEY  = os.getenv("OPEN_ROUTE_API_KEY", "")
OPENROUTER_MODEL    = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-001")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Running token counter
_mcp_total_tokens: int = 0

# LLM call logger
import sys as _sys
_sys.path.insert(0, str(BASE))
from token_logger import log_llm_call as _log_llm_call


def _call_azure_llm(messages: list, max_tokens: int = 300, temperature: float = 0.2, call_type: str = "mcp_llm") -> str:
    """Shared OpenRouter helper for mcp_server. Returns message content string."""
    if not OPENROUTER_API_KEY:
        return ""
    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": OPENROUTER_MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=15)
        if resp.status_code == 200:
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            _log_llm_call("mcp_server", call_type, data.get("usage", {}), messages, content)
            return content
        print(f"[OpenRouter LLM] Error {resp.status_code}: {resp.text[:200]}")
    except Exception as e:
        print(f"[OpenRouter LLM] Exception: {e}")
    return ""
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")

# ── load index + meta at startup ──────────────────────────────────────────────
print("Loading FAISS index …")
index = faiss.read_index(str(INDEX_FILE))

with open(META_FILE, encoding="utf-8") as f:
    meta: dict = json.load(f)

print("Loading embedding model …")
embed_model = SentenceTransformer(EMBED_MODEL)

# Load grouped products for variant grouping
GROUPED_FILE = DATA / "grouped_products.json"
grouped_products: dict = {}
if GROUPED_FILE.exists():
    with open(GROUPED_FILE, encoding="utf-8") as f:
        grouped_products = json.load(f)
    print(f"Loaded {len(grouped_products)} grouped products")

# Load category metadata
CATEGORY_META_FILE = DATA / "category_meta.json"
CATEGORY_EXAMPLES_FILE = DATA / "category_examples.json"
category_meta: dict = {}
category_indices: Dict[str, faiss.IndexFlatIP] = {}
category_examples: dict = {}

if CATEGORY_META_FILE.exists():
    with open(CATEGORY_META_FILE, encoding="utf-8") as f:
        category_meta = json.load(f)

    # Load per-category FAISS indices
    for cat_name, cat_info in category_meta.items():
        index_path = Path(cat_info.get("index_file", ""))
        if index_path.exists():
            try:
                category_indices[cat_name] = faiss.read_index(str(index_path))
                print(f"  Loaded category index: {cat_name}")
            except Exception as e:
                print(f"  ⚠ Failed to load {cat_name}: {e}")

# Load category examples for LLM router
if CATEGORY_EXAMPLES_FILE.exists():
    with open(CATEGORY_EXAMPLES_FILE, encoding="utf-8") as f:
        category_examples = json.load(f)
    print(f"Loaded {len(category_examples)} category examples for router")

print(f"✅ MCP Server ready — {index.ntotal} products indexed, {len(category_indices)} category indices\n")

# ── in-memory cart (per session — resets on server restart) ───────────────────
# cart = { product_id: { "original": str, "clean": str, "qty": float, "unit": str } }
cart: dict[str, dict] = {}


# ── helpers ───────────────────────────────────────────────────────────────────
def call_openrouter_llm(prompt: str) -> str:
    """Call Azure OpenAI for translation fallback."""
    return _call_azure_llm([{"role": "user", "content": prompt}], max_tokens=50, temperature=0.0, call_type="translate")


def llm_expand_query(english_query: str, categories: list) -> dict:
    """
    Ask LLM to expand the query into specific product names per category,
    AND generate 2 rewritten versions of the query for better FAISS coverage.

    Returns:
        {
            "expansions": {"Vegetables": ["capsicum", "mushroom", "olives"], ...},
            "rewrites":   ["ingredients to put on pizza", "pizza vegetable garnish"]
        }
    Both are used to generate extra search vectors (dual-vector search).
    Returns empty dicts/lists if LLM unavailable or fails — safe fallback.
    """
    cats_str = "\n".join(f"- {c}" for c in categories)

    prompt = f"""You are a grocery search assistant for Slyce, a premium Indian grocery store.

User is searching for: "{english_query}"

For each category below, list 3-5 SPECIFIC product names a customer searching for "{english_query}" would want.
Also rewrite the query 2 different ways to find more relevant products via semantic search.

Categories to expand:
{cats_str}

Respond in JSON ONLY (no markdown):
{{
  "expansions": {{
    "Category Name": ["specific item 1", "specific item 2", "specific item 3"],
    ...
  }},
  "rewrites": ["rewritten query 1", "rewritten query 2"]
}}

Rules:
- Only list items that realistically exist in a grocery store
- Keep item names short (1-3 words)
- Rewrites should approach the query from a different angle
- If a category clearly has no relevant items, return an empty list for it
"""

    content = _call_azure_llm([{"role": "user", "content": prompt}], max_tokens=300, temperature=0.2, call_type="expand")
    if not content:
        return {"expansions": {}, "rewrites": []}
    try:
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"```\s*$", "", content).strip()
        result = json.loads(content)
        expansions = result.get("expansions", {})
        rewrites = result.get("rewrites", [])
        print(f"[DualVector] Expansions: {expansions}")
        print(f"[DualVector] Rewrites: {rewrites}")
        return {"expansions": expansions, "rewrites": rewrites}
    except Exception as e:
        print(f"[DualVector] LLM expand failed: {e}")
    return {"expansions": {}, "rewrites": []}


def dual_vector_search(english_query: str, categories: list, k: int = 10) -> dict[str, float]:
    """
    Dual-vector search: combines original query + LLM-expanded item vectors + rewritten queries.

    Pass 1 — Original query vector searched in each category
    Pass 2 — LLM expands to specific items per category → each item embedded separately
    Pass 3 — Query rewriting: 2 alternative phrasings → searched across all categories

    Scores are merged with MAX per product_id.
    Expanded/rewritten results get a 0.9x discount so original matches rank higher when tied.

    Returns: {product_id: best_score}
    """
    scores: dict[str, float] = {}

    # ── Pass 1: Original query vector ─────────────────────────────────────────
    original_vec = embed_query(english_query)
    for cat in categories:
        hits = search_in_category(cat, original_vec, k=k)
        for h in hits:
            pid = h["product_id"]
            scores[pid] = max(scores.get(pid, 0.0), h["similarity"])
    print(f"[DualVector] Pass 1 (original): {len(scores)} unique products")

    # ── LLM expansion (Pass 2 + Pass 3) ───────────────────────────────────────
    expansion_data = llm_expand_query(english_query, categories)
    expansions = expansion_data["expansions"]
    rewrites    = expansion_data["rewrites"]

    # ── Pass 2: Per-category item expansion ───────────────────────────────────
    for cat, items in expansions.items():
        if cat not in category_indices:
            continue
        for item in items:
            item_vec = embed_query(item)
            hits = search_in_category(cat, item_vec, k=3)
            for h in hits:
                pid = h["product_id"]
                discounted = h["similarity"] * 0.9   # slight discount vs direct query
                scores[pid] = max(scores.get(pid, 0.0), discounted)
    print(f"[DualVector] Pass 2 (expansions): {len(scores)} unique products")

    # ── Pass 3: Query rewriting ────────────────────────────────────────────────
    for rewrite in rewrites:
        rewrite_vec = embed_query(rewrite)
        for cat in categories:
            hits = search_in_category(cat, rewrite_vec, k=5)
            for h in hits:
                pid = h["product_id"]
                discounted = h["similarity"] * 0.9
                scores[pid] = max(scores.get(pid, 0.0), discounted)
    print(f"[DualVector] Pass 3 (rewrites): {len(scores)} unique products total")

    return scores


def translate_to_english(user_query: str) -> str:
    """Use Sarvam AI to translate Gujarati/Hindi/mixed query to English."""
    # If already looks like English, return as-is
    if all(ord(c) < 128 or c.isspace() for c in user_query):
        return user_query

    # Use Sarvam AI for translation
    if SARVAM_API_KEY:
        try:
            response = requests.post(
                "https://api.sarvam.ai/translate",
                headers={
                    "api-subscription-key": SARVAM_API_KEY,
                    "Content-Type": "application/json"
                },
                json={
                    "input": user_query,
                    "source_language_code": "gu-IN",
                    "target_language_code": "en-IN",
                },
                timeout=10
            )

            print(f"[Sarvam Translate] Status: {response.status_code}")

            if response.status_code == 200:
                data = response.json()
                translated = data.get("translated_text") or data.get("output") or data.get("text", user_query)
                print(f"[Sarvam Translate] '{user_query}' -> '{translated}'")
                return translated
            else:
                print(f"[Sarvam Translate] Error: {response.status_code} - {response.text[:200]}")
        except Exception as e:
            print(f"[Sarvam Translate] Exception: {e}")
    else:
        print("[Sarvam Translate] No API key found")

    # Fallback to OpenRouter LLM if Sarvam fails
    print("[Translate] Using OpenRouter fallback")
    prompt = (
        f"Translate the following grocery item name to English. "
        f"Output ONLY the English name, nothing else. "
        f"If it's already in English, return it as-is.\n\n"
        f"Input: {user_query}"
    )
    result = call_openrouter_llm(prompt)
    return result.strip() if result else user_query


def embed_query(text: str) -> np.ndarray:
    vec = embed_model.encode([text], batch_size=1)
    vec = np.array(vec, dtype="float32")
    faiss.normalize_L2(vec)
    return vec


def search_index(query_vec: np.ndarray, k: int = TOP_K):
    scores, ids = index.search(query_vec, k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        if score < SIM_THRESHOLD:
            continue
        info = meta[str(idx)]
        original_name = info.get("original_name", info.get("original", ""))
        results.append({
            "product_id": str(idx),
            "original_name": original_name,
            "clean_name": info.get("clean_name", info.get("clean", original_name)),
            "category": info.get("category", ""),
            "unit": info.get("unit", ""),
            "description": info.get("description", ""),
            "similarity": round(float(score), 4),
        })
    return results


def search_in_category(category: str, query_vec: np.ndarray, k: int = 5) -> list:
    """Search within a specific category's FAISS index."""
    if category not in category_indices:
        print(f"[search_in_category] No index for category: {category}")
        return []

    cat_index = category_indices[category]
    scores, ids = cat_index.search(query_vec, k)

    # Get the actual product IDs for this category
    cat_product_ids = category_meta.get(category, {}).get("product_ids", [])

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        if score < SIM_THRESHOLD:
            continue

        # Map FAISS index position to actual product ID
        if idx >= len(cat_product_ids):
            continue

        pid = str(cat_product_ids[idx])
        if pid not in meta:
            continue

        info = meta[pid]
        original_name = info.get("original_name", info.get("original", ""))
        results.append({
            "product_id": pid,
            "original_name": original_name,
            "clean_name": info.get("clean_name", info.get("clean", original_name)),
            "category": info.get("category", category),
            "unit": info.get("unit", ""),
            "description": info.get("description", ""),
            "similarity": round(float(score), 4),
        })

    return results


def group_products_by_name(products: list) -> list:
    """
    Group products with same clean_name but different units.
    Returns grouped products with all available variants.

    Example:
        Input: [Potato (1Kg), Potato (2Kg), Potato (500g)]
        Output: [{clean_name: "Potato", units: ["1Kg", "2Kg", "500g"], product_ids: [...]}]
    """
    grouped = {}

    for p in products:
        # Group by (name, category) — handles both old metadata (clean_name) and new (original_name)
        name_key = p.get("clean_name") or p.get("original_name", "unknown")
        key = f"{name_key}___{p.get('category', '')}"
        if key not in grouped:
            grouped[key] = {
                "clean_name": name_key,
                "category": p.get("category", ""),
                "description": p.get("description", ""),
                "units": [],
                "product_ids": [],
                "original_names": [],
                "max_similarity": p["similarity"]
            }

        # Add variant info
        if p["unit"] and p["unit"] not in grouped[key]["units"]:
            grouped[key]["units"].append(p["unit"])
        grouped[key]["product_ids"].append(p["product_id"])
        grouped[key]["original_names"].append(p["original_name"])
        grouped[key]["max_similarity"] = max(grouped[key]["max_similarity"], p["similarity"])

    # Sort by similarity and format
    sorted_groups = sorted(grouped.values(), key=lambda x: -x["max_similarity"])

    # Clean up output
    for g in sorted_groups:
        g["similarity"] = g.pop("max_similarity")
        # Deduplicate product_ids
        g["product_ids"] = list(dict.fromkeys(g["product_ids"]))
        g["original_names"] = list(dict.fromkeys(g["original_names"]))

    return sorted_groups


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(title="Slyce MCP Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── request / response models ──────────────────────────────────────────────────
class SearchRequest(BaseModel):
    query: str                  # raw user text (can be Gujarati/Hindi/English)

class AddToCartRequest(BaseModel):
    product_id: str
    quantity: float
    unit: str                   # kg, g, piece, litre, pack, etc.

class RemoveFromCartRequest(BaseModel):
    product_id: str


# ── Tool 1: search_products ───────────────────────────────────────────────────
@app.post("/search_products")
async def search_products(req: SearchRequest):
    """
    Translate query to English, embed, and return TOP_K matching products.
    Returns a list of candidates the chatbot can confirm with the user.
    """
    query = req.query.strip()
    if not query:
        raise HTTPException(400, "query cannot be empty")

    # Step 1: translate to English
    english_query = translate_to_english(query)
    print(f"[search] '{query}' → '{english_query}'")

    # Step 2: embed
    vec = embed_query(english_query)

    # Step 3: FAISS search
    results = search_index(vec)

    if not results:
        return {
            "query": query,
            "english_query": english_query,
            "found": False,
            "products": [],
            "message": "No matching products found in Slyce catalogue."
        }

    return {
        "query": query,
        "english_query": english_query,
        "found": True,
        "products": results,
    }


# ── Tool 1b: smart_search (LLM-routed category search) ─────────────────────────
@app.post("/smart_search")
async def smart_search(req: SearchRequest):
    """
    Intelligent search with ALWAYS-ON LLM category routing.

    Flow:
    1. Translate query to English
    2. LLM determines relevant categories + intent
    3. Search within each category (Top 5 each)
    4. Group products by name (combine variants)
    5. Return with context (is_fallback, reasoning)
    """
    query = req.query.strip()
    if not query:
        raise HTTPException(400, "query cannot be empty")

    # Step 1: Translate to English
    english_query = translate_to_english(query)
    print(f"[smart_search] '{query}' → '{english_query}'")

    # Step 2: Use LLM to route categories (with category examples)
    category_decision = route_categories(query, english_query, category_examples)
    categories = category_decision["categories"]
    search_type = category_decision.get("search_type", "direct")
    is_fallback = category_decision["is_fallback"]
    reasoning = category_decision["reasoning"]
    original_intent = category_decision["original_intent"]

    print(f"[smart_search] Routed to: {categories} (type={search_type}, fallback={is_fallback})")

    # Step 3: Dual-vector search across all selected categories
    # Combines: original query vector + LLM item expansions + query rewrites
    if category_indices:
        pid_scores = dual_vector_search(english_query, categories, k=10)

        # Convert score map → full product dicts, applying SIM_THRESHOLD
        all_results = []
        for pid, score in pid_scores.items():
            if score < SIM_THRESHOLD:
                continue
            if pid not in meta:
                continue
            info = meta[pid]
            original_name = info.get("original_name", info.get("original", ""))
            all_results.append({
                "product_id": pid,
                "original_name": original_name,
                "clean_name": info.get("clean_name", info.get("clean", original_name)),
                "category": info.get("category", ""),
                "unit": info.get("unit", ""),
                "description": info.get("description", ""),
                "similarity": round(score, 4),
            })
        print(f"[smart_search] Dual-vector total results above threshold: {len(all_results)}")
    else:
        # Fallback to main index if category indices not available
        all_results = search_index(embed_query(english_query), k=10)

    # Step 4: Group products by name (combine variants)
    grouped_results = group_products_by_name(all_results)

    # Step 4b: Name-relevance post-filter (non-fallback searches only)
    # For direct searches (e.g. "apple"), drop results whose name doesn't
    # contain any word from the query unless they have very high similarity.
    # This prevents unrelated category-mates (PEACH, ORANGE) from leaking in.
    if not is_fallback:
        raw_words = {w for w in english_query.lower().split() if len(w) > 2}
        # Stem common plural/suffix forms so "apples"→"apple", "tomatoes"→"tomato"
        query_words = set()
        for w in raw_words:
            query_words.add(w)
            if w.endswith("ies") and len(w) > 4:
                query_words.add(w[:-3] + "y")   # berries → berry
            elif w.endswith("es") and len(w) > 4:
                query_words.add(w[:-2])           # tomatoes → tomat (close enough)
                query_words.add(w[:-1])           # tomatoes → tomatoes[-1] → tomatoe (skip)
            if w.endswith("s") and len(w) > 3:
                query_words.add(w[:-1])           # apples → apple, grapes → grape
        HIGH_SIM = 0.55  # fallback threshold for name-mismatched results

        def name_contains_query_word(group: dict) -> bool:
            names = [group.get("clean_name", "")] + group.get("original_names", [])
            name_text = " ".join(names).lower()
            for word in query_words:
                if word in name_text:
                    return True
            return False

        before = len(grouped_results)
        grouped_results = [
            g for g in grouped_results
            if name_contains_query_word(g) or g.get("similarity", 0) >= HIGH_SIM
        ]
        print(f"[smart_search] Name-relevance filter: {before} → {len(grouped_results)} results")

    if len(categories) > 1:
        # multi-category: cap at 5 per category
        per_cat: dict = {}
        filtered = []
        for g in grouped_results:
            cat = g.get("category", "")
            per_cat[cat] = per_cat.get(cat, 0)
            if per_cat[cat] < 5:
                filtered.append(g)
                per_cat[cat] += 1
        grouped_results = filtered
    else:
        grouped_results = grouped_results[:8]  # single category: show up to 8

    # Step 5: Return results with context
    if not grouped_results:
        return {
            "query": query,
            "english_query": english_query,
            "found": False,
            "search_type": search_type,
            "is_fallback": is_fallback,
            "reasoning": reasoning,
            "original_intent": original_intent,
            "categories_searched": categories,
            "products": [],
            "message": f"No products found for '{english_query}' in {', '.join(categories)}."
        }

    # No limit - show all products from all categories (5 per category)
    return {
        "query": query,
        "english_query": english_query,
        "found": True,
        "search_type": search_type,
        "is_fallback": is_fallback,
        "reasoning": reasoning,
        "original_intent": original_intent,
        "categories_searched": categories,
        "products": grouped_results,
    }


# ── Tool 2: add_to_cart ────────────────────────────────────────────────────────
@app.post("/add_to_cart")
async def add_to_cart(req: AddToCartRequest):
    """Add a product (by product_id from search results) to the cart."""
    pid = str(req.product_id).strip()   # normalise to string key
    if pid not in meta:
        raise HTTPException(404, f"product_id '{pid}' not found. Use the numeric ID from search results.")

    product_info = meta[pid]
    original_name = product_info.get("original_name") or product_info.get("original", "Unknown")
    cart[pid] = {
        "original_name": original_name,
        "quantity": req.quantity,
        "unit": req.unit,
    }
    print(f"[cart] Added: {req.quantity} {req.unit} of {original_name}")
    return {
        "success": True,
        "message": f"Added {req.quantity} {req.unit} of {original_name} to cart.",
        "cart_item": cart[pid],        "product_id": pid,
        "original_name": original_name,    }


# ── Tool 3: view_cart ─────────────────────────────────────────────────────────
@app.get("/view_cart")
async def view_cart():
    """Return all items currently in the cart."""
    if not cart:
        return {"cart": [], "total_items": 0, "message": "Your cart is empty."}

    items = []
    for pid, info in cart.items():
        items.append({
            "product_id": pid,
            "name": info["original_name"],
            "quantity": info["quantity"],
            "unit": info["unit"],
        })

    return {
        "cart": items,
        "total_items": len(items),
    }


# ── Tool 4: remove_from_cart ──────────────────────────────────────────────────
@app.post("/remove_from_cart")
async def remove_from_cart(req: RemoveFromCartRequest):
    """Remove a product from the cart by product_id."""
    if req.product_id not in cart:
        return {"success": False, "message": "That product is not in your cart."}

    removed = cart.pop(req.product_id)
    print(f"[cart] Removed: {removed['original_name']}")
    return {
        "success": True,
        "message": f"Removed {removed['original_name']} from cart.",
    }


# ── health check ──────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "products_indexed": index.ntotal, "cart_items": len(cart)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
