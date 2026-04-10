"""
category_router.py
==================
LLM-based category routing for smart search.

Uses OpenRouter API to determine which product categories are relevant
for a given user query. Sends EXAMPLE PRODUCTS per category to help LLM decide.

Usage
-----
    from category_router import route_categories

    result = route_categories("pizza toppings", "pizza toppings", category_examples)
    # Returns:
    # {
    #     "categories": ["Vegetables", "Exotic Cheeses"],
    #     "search_type": "multi_category",
    #     "reasoning": "User wants pizza toppings",
    #     "is_fallback": False,
    #     "original_intent": "pizza toppings"
    # }
"""

import os
import json
import requests
from typing import Optional, Dict, List
from pathlib import Path
from dotenv import load_dotenv
import re

# Explicitly load .env from the MCP root (same directory as this file)
load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# ── OpenRouter configuration ─────────────────────────────────────────────────
OPENROUTER_API_KEY  = os.getenv("OPEN_ROUTE_API_KEY", "")
OPENROUTER_MODEL    = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-001")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Running token counter
_router_total_tokens: int = 0

# LLM call logger
import sys as _sys
_sys.path.insert(0, str(Path(__file__).parent))
from token_logger import log_llm_call as _log_llm_call


def format_categories_with_examples(category_examples: Dict[str, dict]) -> str:
    """Format categories with example products for the LLM prompt."""
    lines = []
    for cat_name, cat_info in category_examples.items():
        examples = cat_info.get("examples", [])
        count = cat_info.get("count", 0)
        examples_str = ", ".join(examples[:5])  # Show max 5 examples
        lines.append(f"• {cat_name} ({count} products): {examples_str}")
    return "\n".join(lines)


def route_categories(
    query: str,
    english_query: str,
    category_examples: Dict[str, dict]
) -> dict:
    """
    Use LLM to determine which categories to search.

    Args:
        query: Original user query (may be in Gujarati/Hindi)
        english_query: Translated English query
        category_examples: Dict of {category: {examples: [...], count: N}}

    Returns:
        {
            "categories": ["Category1", "Category2"],
            "search_type": "direct|multi_category|fallback",
            "reasoning": "Brief explanation",
            "is_fallback": True/False,
            "original_intent": "what user wants"
        }
    """
    if not OPENROUTER_API_KEY:
        print("[CategoryRouter] OpenRouter not configured, using default category")
        return {
            "categories": ["Gourmet & World Food"],
            "search_type": "direct",
            "reasoning": "No LLM available, using default category",
            "is_fallback": True,
            "original_intent": english_query
        }

    # Format categories with examples
    categories_text = format_categories_with_examples(category_examples)

    prompt = CATEGORY_ROUTER_PROMPT.format(
        query=query,
        english_query=english_query,
        categories_with_examples=categories_text
    )

    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": 300,
    }

    try:
        global _router_total_tokens
        response = requests.post(url, headers=headers, json=payload, timeout=15)

        if response.status_code != 200:
            print(f"[CategoryRouter] Error: {response.status_code}")
            return _default_routing(english_query, category_examples)

        data = response.json()
        usage = data.get("usage", {})
        tokens = usage.get("total_tokens", 0)
        _router_total_tokens += tokens
        content = data["choices"][0]["message"]["content"].strip()
        _log_llm_call("category_router", "route", usage, payload["messages"], content)

        # Remove markdown code blocks if present
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"```\s*$", "", content)

        # Parse JSON response
        result = json.loads(content)

        # Validate categories (must exist in category_examples)
        valid_categories = [
            c for c in result.get("categories", [])
            if c in category_examples
        ]

        if not valid_categories:
            print(f"[CategoryRouter] No valid categories, using default")
            return _default_routing(english_query, category_examples)

        search_type = result.get("search_type", "direct")

        return {
            "categories": valid_categories[:3],  # Max 3 categories
            "search_type": search_type,
            "reasoning": result.get("reasoning", "Category routing"),
            "is_fallback": search_type == "fallback",
            "original_intent": result.get("original_intent", english_query)
        }

    except json.JSONDecodeError as e:
        print(f"[CategoryRouter] JSON parse error: {e}")
        return _default_routing(english_query, category_examples)
    except Exception as e:
        print(f"[CategoryRouter] Error: {e}")
        return _default_routing(english_query, category_examples)


def _default_routing(query: str, category_examples: Dict[str, dict]) -> dict:
    """Fallback routing when LLM fails - uses keyword matching."""
    query_lower = query.lower()

    # Keyword to category mapping (expanded with Gujarati/Hindi terms + use-cases)
    category_keywords = {
        "Vegetables": ["vegetable", "veggie", "sabzi", "bhindi", "aloo", "potato", "onion",
                       "tomato", "cauliflower", "cabbage", "spinach", "garlic", "ginger",
                       "carrot", "capsicum", "broccoli", "dudhi", "turai", "karela"],
        "Kitchen Products": ["tea", "chai", "coffee", "sauce", "ketchup", "chutney", "pickle"],
        "GROCERY": ["grocery", "flour", "atta", "maida", "sugar", "salt", "rice", "dal", "pulses"],
        "Exotic Fruits": ["fruit", "phal", "apple", "orange", "banana", "grapes", "mango",
                          "strawberry", "berry", "kiwi", "lemon", "citrus", "juice", "smoothie", "shake"],
        "Exotic Cheeses": ["cheese", "mozzarella", "cheddar", "parmesan", "cream cheese",
                           "feta", "brie", "paneer", "topping", "pizza topping"],
        "Dairy Products": ["milk", "dairy", "curd", "dahi", "yogurt", "butter", "ghee", "cream"],
        "Gourmet & World Food": ["gourmet", "pasta", "olive oil", "vinegar", "herbs",
                                  "peanut butter", "spread", "international", "soup", "stock",
                                  "sauce", "condiment", "world food"],
        "Breakfast Essentials": ["breakfast", "cereal", "oats", "muesli", "granola",
                                  "cornflakes", "honey", "jam", "toast", "morning"],
        "Dry Fruits, Nuts & Seeds": ["nuts", "dry fruit", "almond", "badam", "walnut",
                                      "cashew", "kaju", "seeds", "chia", "flax", "pista"],
        "Super Food": ["superfood", "super food", "protein", "nutrition", "quinoa",
                        "spirulina", "healthy", "keto", "diet", "wellness"],
        "Vegan": ["vegan", "plant based", "plant-based", "dairy free", "dairy-free"],
        "Salad Bowls": ["salad", "bowl", "greens"],
        "Soup Bowls": ["soup", "broth", "stock"],
        "Smoothie Bowls ": ["smoothie", "shake", "blend"],
        "Mexican Food Fiesta": ["mexican", "taco", "burrito", "salsa", "nachos", "guacamole"],
        "Maa Ke Haath Ka Khana": ["ready meal", "maa ke haath", "mummy", "ghar nu", "ghar ka",
                                    "homemade", "home cooked", "home-cooked", "tiffin",
                                    "maane", "mane", "माँ के हाथ", "घर का"],
        "Undhiyu Meal Kit": ["undhiyu", "meal kit", "kit", "thai curry", "taco soup", "stir fry kit"],
        "Exotic Vegetables": ["exotic veg", "bell pepper", "baby corn", "broccoli",
                               "celery", "lettuce", "basil", "parsley", "exotic vegetable"],
        "JAIN Salad": ["jain", "no onion", "no garlic", "jain salad"],
        "Salad Dressings & Dips": ["dressing", "dip", "tahini", "hummus", "salad dressing",
                                    "caesar dressing", "vinaigrette"],
        "Warm Bowls": ["warm bowl", "pasta bowl", "ramen", "noodles bowl", "burrito bowl",
                       "ravioli", "pasta alfredo", "laksa"],
        "Smoothie Bowls": ["smoothie bowl", "acai bowl", "bravocado"],
    }

    for category, keywords in category_keywords.items():
        if category in category_examples and any(kw in query_lower for kw in keywords):
            return {
                "categories": [category],
                "search_type": "direct",
                "reasoning": f"Keyword match for '{query}'",
                "is_fallback": False,
                "original_intent": query
            }

    # Default to largest category or fallback list
    if category_examples:
        largest_cat = max(category_examples.keys(), key=lambda c: category_examples[c].get("count", 0))
        return {
            "categories": [largest_cat],
            "search_type": "direct",
            "reasoning": "No specific match found, using largest category",
            "is_fallback": True,
            "original_intent": query
        }

    # Ultimate fallback if category_examples is empty
    return {
        "categories": ["Gourmet & World Food"],
        "search_type": "direct",
        "reasoning": "Using default category (no examples loaded)",
        "is_fallback": True,
        "original_intent": query
    }


# ── LLM Prompt Template ────────────────────────────────────────────────────────

CATEGORY_ROUTER_PROMPT = """You are a category router for Slyce, a premium gourmet grocery store in India.

User Query: "{query}"
English Query: "{english_query}"

Available Categories with Example Products:
{categories_with_examples}

Task: Select which category/categories to search for this query.

RULES:

1. **DIRECT PRODUCT** (specific item like "potato", "paneer", "milk", "mozzarella"):
   - Select ONE most relevant category
   - Set search_type: "direct"
   - Set is_fallback: false

2. **USE-CASE / TOPPINGS / INGREDIENTS** (purpose like "pizza toppings", "salad ingredients", "sandwich fillings", "pasta ingredients", "burger toppings"):
   - Select MULTIPLE relevant categories (max 3)
   - Set search_type: "multi_category"
   - Set is_fallback: false

3. **MAKING SOMETHING — no direct product** (want to make "juice", "soup", "smoothie", "shake", "cocktail"):
   - We do NOT sell ready-made versions; select categories with RAW INGREDIENTS to make it
   - Set search_type: "fallback"
   - Set is_fallback: true
   - Reasoning must say: "We don't carry ready-made [X] — showing ingredients to make it at home"
   - Examples: juice → Exotic Fruits + Vegetables; smoothie → Exotic Fruits + Super Food; soup → Vegetables + Gourmet & World Food

4. **HEALTHY/DIET** ("protein rich", "vegan", "keto", "superfood", "low carb", "weight loss"):
   - Select relevant nutrient-focused categories
   - Set search_type: "multi_category"
   - Set is_fallback: false

5. **MEAL / READY-TO-EAT / HOME-STYLE FOOD** ("ready meal", "lunch box", "undhiyu", "tiffin", "ghar nu khanu", "mummy na hath nu", "maa ke haath ka", "homemade", "घर का खाना", "माँ के हाथ"):
   - Select Maa Ke Haath Ka Khana and/or Undhiyu Meal Kit, Warm Bowls, Salad Bowls, Soup Bowls as appropriate
   - For Gujarati/Hindi queries about mom's cooking or home-style food → always include **Maa Ke Haath Ka Khana**
   - For meal kits or cook-at-home kits → also include **Undhiyu Meal Kit**
   - Set search_type: "direct" or "multi_category"
   - Set is_fallback: false

6. **JAIN FOOD** ("jain", "no onion no garlic", "jain salad"):
   - Select JAIN Salad and Salad Bowls
   - Set search_type: "multi_category"
   - Set is_fallback: false

7. **DRESSINGS / DIPS** ("dressing", "dip", "sauce for salad", "tahini", "hummus"):
   - Select Salad Dressings & Dips
   - Set search_type: "direct"
   - Set is_fallback: false

EXAMPLES:

Query: "potato"
→ {{"categories": ["Vegetables"], "search_type": "direct", "reasoning": "Direct product — potato is a vegetable", "is_fallback": false, "original_intent": "potato"}}

Query: "tea"
→ {{"categories": ["Kitchen Products", "GROCERY"], "search_type": "direct", "reasoning": "Tea found in Kitchen Products and GROCERY", "is_fallback": false, "original_intent": "tea"}}

Query: "pizza toppings"
→ {{"categories": ["Vegetables", "Exotic Cheeses"], "search_type": "multi_category", "reasoning": "Pizza toppings — fresh vegetables and melty cheeses", "is_fallback": false, "original_intent": "pizza toppings"}}

Query: "juice"
→ {{"categories": ["Exotic Fruits", "Vegetables"], "search_type": "fallback", "reasoning": "We don't carry ready-made juices — showing fresh fruits and vegetables to make juice at home", "is_fallback": true, "original_intent": "juice"}}

Query: "orange juice"
→ {{"categories": ["Exotic Fruits"], "search_type": "fallback", "reasoning": "We don't carry ready-made juice — showing fresh oranges and citrus to make juice at home", "is_fallback": true, "original_intent": "orange juice"}}

Query: "smoothie"
→ {{"categories": ["Exotic Fruits", "Super Food", "Dairy Products"], "search_type": "fallback", "reasoning": "We don't have ready-made smoothies — showing fruits, superfoods, and dairy to blend at home", "is_fallback": true, "original_intent": "smoothie"}}

Query: "soup ingredients"
→ {{"categories": ["Vegetables", "Gourmet & World Food"], "search_type": "fallback", "reasoning": "We don't sell ready-made soup — suggesting vegetables and gourmet items to make soup", "is_fallback": true, "original_intent": "soup"}}

Query: "healthy breakfast"
→ {{"categories": ["Breakfast Essentials", "Super Food", "Dry Fruits, Nuts & Seeds"], "search_type": "multi_category", "reasoning": "Healthy breakfast spanning cereals, superfoods, and nuts", "is_fallback": false, "original_intent": "healthy breakfast"}}

Query: "sandwich fillings"
→ {{"categories": ["Exotic Cheeses", "Vegetables", "Gourmet & World Food"], "search_type": "multi_category", "reasoning": "Sandwich fillings — cheeses, fresh veggies, and spreads/sauces", "is_fallback": false, "original_intent": "sandwich fillings"}}

Query: "vegan options"
→ {{"categories": ["Vegan", "Exotic Fruits", "Vegetables"], "search_type": "multi_category", "reasoning": "User wants vegan products", "is_fallback": false, "original_intent": "vegan options"}}

Query: "mummy na hath thi banavelu joi che" (Gujarati: I want something made by mom's hands)
→ {{"categories": ["Maa Ke Haath Ka Khana", "Undhiyu Meal Kit"], "search_type": "multi_category", "reasoning": "User wants homemade / mom-style food — showing Maa Ke Haath Ka Khana and meal kits", "is_fallback": false, "original_intent": "mom's homemade food"}}

Query: "ghar ka khana" (Hindi: home food)
→ {{"categories": ["Maa Ke Haath Ka Khana", "Warm Bowls"], "search_type": "multi_category", "reasoning": "User wants home-style food", "is_fallback": false, "original_intent": "home-cooked food"}}

Query: "undhiyu"
→ {{"categories": ["Undhiyu Meal Kit", "Maa Ke Haath Ka Khana"], "search_type": "multi_category", "reasoning": "Undhiyu is a Gujarati dish — showing Undhiyu Meal Kit and home-style food", "is_fallback": false, "original_intent": "undhiyu"}}

Query: "jain salad"
→ {{"categories": ["JAIN Salad", "Salad Bowls"], "search_type": "multi_category", "reasoning": "User wants Jain-friendly salads", "is_fallback": false, "original_intent": "jain salad"}}

Query: "salad dressing"
→ {{"categories": ["Salad Dressings & Dips"], "search_type": "direct", "reasoning": "User wants salad dressings or dips", "is_fallback": false, "original_intent": "salad dressing"}}

Query: "exotic vegetables"
→ {{"categories": ["Exotic Vegetables"], "search_type": "direct", "reasoning": "User wants exotic / imported vegetables", "is_fallback": false, "original_intent": "exotic vegetables"}}

Query: "warm bowl"
→ {{"categories": ["Warm Bowls"], "search_type": "direct", "reasoning": "User wants a warm bowl meal", "is_fallback": false, "original_intent": "warm bowl"}}

Respond in JSON ONLY (no markdown, no extra text):
{{
  "categories": ["Category1"],
  "search_type": "direct|multi_category|fallback",
  "reasoning": "Brief customer-facing explanation",
  "is_fallback": true/false,
  "original_intent": "what user actually wants"
}}
"""


# ── Test function ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Sample category examples for testing
    sample_examples = {
        "Vegetables": {"examples": ["Potato", "Onion", "Tomato", "Bhindi", "Cauliflower"], "count": 107},
        "Exotic Fruits": {"examples": ["Apple", "Orange", "Banana", "Strawberry", "Kiwi"], "count": 258},
        "Exotic Cheeses": {"examples": ["Mozzarella", "Cheddar", "Parmesan", "Cream Cheese"], "count": 141},
        "Dairy Products": {"examples": ["Milk", "Paneer", "Curd", "Butter", "Ghee"], "count": 45},
        "Gourmet & World Food": {"examples": ["Pasta Sauce", "Olive Oil", "Pasta", "Vinegar"], "count": 695},
        "Breakfast Essentials": {"examples": ["Granola", "Muesli", "Oats", "Honey"], "count": 67},
    }

    test_queries = [
        ("pizza toppings", "pizza toppings"),
        ("orange juice", "orange juice"),
        ("bhindi", "bhindi (okra)"),
        ("healthy breakfast", "healthy breakfast"),
        ("potato", "potato"),
        ("paneer", "paneer"),
    ]

    print("Testing Category Router...")
    print("="*60)

    for query, english in test_queries:
        print(f"\nQuery: {query}")
        result = route_categories(query, english, sample_examples)
        print(f"  Categories: {result['categories']}")
        print(f"  Search Type: {result['search_type']}")
        print(f"  Reasoning: {result['reasoning']}")
        print(f"  Is Fallback: {result['is_fallback']}")
