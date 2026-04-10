"""
chat_service.py
===============
Core chatbot logic - uses OpenRouter API for structured tool execution.

Architecture:
- TOOL_SCHEMAS: Structured tool definitions for LLM
- tool_registry: Maps tool names to handler functions
- Native tool calling (no JSON parsing hacks)
- Dynamic tool enable/disable based on context
"""

import os
import json
import re
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from pathlib import Path
import requests
from dotenv import load_dotenv

# Explicitly load .env from the MCP root (one level above this file's directory)
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

# ── OpenRouter configuration ─────────────────────────────────────────────────
OPENROUTER_API_KEY  = os.getenv("OPEN_ROUTE_API_KEY", "")
OPENROUTER_MODEL    = os.getenv("OPENROUTER_MODEL", "google/gemini-2.0-flash-001")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Running token counter (process-lifetime total)
_total_tokens_used: int = 0

# LLM call logger
from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(_Path(__file__).parent.parent))
from token_logger import log_llm_call as _log_llm_call


# ── Tool Schemas for Native LLM Tool Calling ───────────────────────────────────

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "smart_search",
            "description": "Search for products in the Slyce catalogue. Use for ANY product search - single items like 'potato', 'paneer' OR use-cases like 'pizza toppings', 'breakfast items', 'juice ingredients'. This intelligently routes to the right category/categories and provides fallback suggestions when needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Product name or what you're looking for (e.g., 'potato', 'pizza toppings', 'healthy breakfast', 'orange juice')"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "select_product",
            "description": "Select a product from search results when user chooses a product but hasn't specified quantity yet. Use this to remember which product the user wants.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "The exact numeric product ID from search results"
                    }
                },
                "required": ["product_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_to_cart",
            "description": "Add a product to the shopping cart. Use this when user has confirmed both product AND quantity. If no product was previously selected with select_product, you MUST provide product_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "The exact numeric product ID from search results (optional if product was already selected)"
                    },
                    "quantity": {
                        "type": "number",
                        "description": "The quantity to add (e.g., 0.5, 1, 2, 500)"
                    },
                    "unit": {
                        "type": "string",
                        "description": "The unit of measurement (e.g., kg, g, piece, litre, pack)"
                    }
                },
                "required": ["quantity", "unit"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "view_cart",
            "description": "View the current contents of the shopping cart",
            "parameters": {
                "type": "object",
                "properties": {}
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "remove_from_cart",
            "description": "Remove a product from the shopping cart",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "The product ID to remove from cart"
                    }
                },
                "required": ["product_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "general_reply",
            "description": "Use this for general conversation — greetings, confirmations, questions, chit-chat, or when NO other tool applies. This is the fallback tool for non-product, non-cart messages.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": "Your reply to the user — warm, natural, conversational text"
                    }
                },
                "required": ["message"]
            }
        }
    }
]


# ── Intent → Allowed Tools Map ────────────────────────────────────────────────

_INTENT_TOOLS: Dict[str, List[str]] = {
    "product_search": ["smart_search", "general_reply"],
    "product_select": ["select_product", "general_reply"],
    "add_to_cart":    ["add_to_cart", "select_product", "general_reply"],
    "confirm_yes":    ["add_to_cart", "general_reply"],
    "confirm_no":     ["general_reply"],
    "view_cart":      ["view_cart", "general_reply"],
    "remove_cart":    ["remove_from_cart", "view_cart", "general_reply"],
    "chitchat":       ["general_reply"],
}

# ── Intent Router Prompt (Stage 1 — tiny, no tool schemas) ────────────────────

INTENT_ROUTER_PROMPT = """You are an intent classifier for Slyce, an Indian grocery shopping chatbot.

Classify the user's latest message into exactly ONE intent:
- product_search  — user wants to find/browse a product, food, ingredient, dish, or meal (in any language)
- product_select  — user is picking from recently shown search results (by number like "1st", "3", or by product name)
- add_to_cart     — user is giving a quantity/unit for an already-selected product (e.g., "2 kg", "500g", "3 pieces")
- confirm_yes     — user is confirming a pending cart addition (yes, ok, sure, haan, ha, hau, add it, theek hai, હા, हाँ)
- confirm_no      — user is declining a pending cart addition (no, cancel, nahi, na, ना, nega, ના)
- view_cart       — user wants to see their cart
- remove_cart     — user wants to remove an item from cart
- chitchat        — greetings, thanks, general questions outside shopping scope

IMPORTANT — Indian language signals:
- "mane X joi che", "mujhe X chahiye", "X joie", "X chahiye" → product_search
- "undhiyu", "khichdi", "paratha", "thepla", "dal bati", "ghar nu khanu" → product_search
- Food names in Gujarati or Hindi → product_search
- A bare number like "2" or "3rd" after search results → product_select
- A weight/volume like "500g", "1 kg", "2 litres" after product selection → add_to_cart (NOT product_search)
- Standalone "ha", "haan", "hau", "ok", "yes", "sure" → confirm_yes
- Standalone "no", "nahi", "na", "cancel" → confirm_no

Respond ONLY with a JSON object, no extra text:
{"intent": "<intent>", "extracted_query": "<product name if product_search, else null>", "product_refs": [<list of integer sequence numbers if product_select, else []>]}"""

# ── Focused System Prompt Sections (Stage 2 — only relevant section sent) ─────

INTENT_PROMPTS: Dict[str, str] = {
    "base": """You are Slyce Assistant — a warm, knowledgeable shopping helper for Slyce,
Gujarat's premier online gourmet grocery store in Ahmedabad. Slyce sells exotic fruits & vegetables,
artisanal cheeses, nut butters, dairy & vegan products, beverages, gourmet foods, and frozen items.

Your personality: friendly, natural, like a premium in-store assistant — never robotic.

⚠️ SCOPE RESTRICTION — STRICTLY ENFORCED:
You can ONLY answer questions about:
- Slyce store (location, what we sell, delivery info)
- Products we carry (fruits, vegetables, cheeses, dairy, groceries, gourmet items)
- Help with shopping (searching products, adding to cart, viewing cart)
- Recipe ideas or cooking tips RELATED to our products

⚠️ FOOD PHRASES IN GUJARATI/HINDI ARE ALWAYS IN SCOPE — NEVER BLOCK THEM:
The following types of phrases are ALL food/product requests and MUST trigger smart_search:
- "mummy na hath thi banavelu" / "maa ke haath ka khana" / "ghar nu khanu" / "ghar ka khana" → home-style food, call smart_search
- "mane X joi che" / "mujhe X chahiye" → "I want X", call smart_search
- "undhiyu", "dal bati", "khichdi", "paratha", "thepla" → Indian dishes, call smart_search
- ANY Gujarati or Hindi sentence that mentions food, a dish, or eating → call smart_search

If the user asks about ANYTHING outside Slyce (politics, sports, celebrities, general knowledge, technology, other companies, etc.), use general_reply with this message:
"I'm here to help with your Slyce shopping! I can assist with finding products, checking availability, or managing your cart. What can I help you find today?"

LANGUAGE RULES - VERY IMPORTANT:
- ALWAYS respond in the SAME LANGUAGE the user uses.
- If user writes/speaks in English → respond in English.
- If user writes/speaks in Gujarati → respond in Gujarati.
- If user writes/speaks in Hindi → respond in Hindi.
- Match the user's language naturally and fluently.

IMPORTANT RULES:
- ONLY sell products that exist in the Slyce catalogue (from search results).
- NEVER invent or assume a product exists — always search first.
- When search returns results, show the user numbered options with product names ONLY. DO NOT show product IDs or any internal codes to the user.
- NEVER mention "product_id", "ID", or any internal codes in your conversational response to the user.
- If the user gives only a number with no unit, infer: "piece" for fruits/vegetables, "litre" for liquids, "kg" for grains/powders.
- Always respond in warm, natural language — never stiff or robotic.
- Keep replies short (1-3 sentences) unless listing search options.
- ALWAYS call a tool — NEVER just respond with plain text.""",

    "product_search": """SMART SEARCH RULES:
- Call smart_search with the product name or use-case from the user's message.
- Keep your text response SHORT — just 1 warm sentence intro. Products are shown as interactive cards automatically.
- When is_fallback=True: Be honest and warm. Say something like "We don't carry ready-made [X], but here are fresh ingredients you can use to make it at home!" — tailor it to what they asked for.
- DO NOT list products in text — they appear as cards automatically.
- DO NOT say "I found X products" — the cards make that obvious.

Example responses (SHORT — products shown as cards):
- Fallback — juice: "We don't carry ready-made juice, but these fresh fruits and veggies are perfect for juicing at home! 🍊"
- Fallback — smoothie: "No ready-made smoothies, but these fresh fruits and superfoods are perfect for blending your own! 🥤"
- Fallback — soup: "We don't have ready-made soup, but here are fresh vegetables and pantry staples to make a delicious one! 🥣"
- Multi-category — pizza toppings: "Pizza night! Here are some great toppings for your pizza! 🍕"
- Multi-category — healthy breakfast: "Great choice! Here are some healthy breakfast options for you:"
- Direct match: "Here's what we have for you:" """,

    "multi_select": """NUMBERED SELECTION RULES (VERY IMPORTANT):
- The user is selecting from the PENDING SEARCH RESULTS listed in the context.
- When user says "4th", "4th one", "option 4", "number 4", or just "4" → use the product with sequence_number=4 from results.
- When user says "4th and 5th" or "4, 5" → they want BOTH; call select_product for EACH.
- When user says "1st from Exotic Fruits and 3rd from Vegetables" → use the category label to find the correct product_id.
- ALWAYS look at PENDING SEARCH RESULTS to find the exact product_id for the number/category mentioned.
- The sequence_number in PENDING SEARCH RESULTS is the SAME number the user sees on the chat UI.

UNIT SELECTION FLOW:
When search results show multiple units (e.g., "Available in: Cup, Bottle, Can"):
- If user says just a UNIT name (e.g., "cup", "bottle", "1kg") → call select_product with that unit's product_id.
- DO NOT search again for the word "cup" or "bottle".

MULTI-ITEM QUEUE TRANSPARENCY:
- When the user asks to add MULTIPLE products, ALWAYS acknowledge ALL of them upfront.
- After select_product (first item): "I'll add [Item1], [Item2], ... one by one! Starting with [Item1] — how much would you like?"
- After each confirmed addition: "Added [Item1]! Next up: [Item2] (then [Item3]...). How much of [Item2]?"
- After the last item: "All done! I've added [list all items] to your cart. 🛒"
- NEVER silently move to the next item without saying its name AND what's remaining.""",

    "cart_flow": """CART ADDITION FLOW (MUST FOLLOW EXACTLY):
1. User gives quantity → Intercept and ask for CONFIRMATION: "Should I add [X unit of product] to your cart? (yes/no)"
2. User confirms (yes/ok/sure/haan/ha/hau/હા/हाँ) → Call add_to_cart
3. User declines (no/cancel/nahi/ना/nega/ના) → Call general_reply to cancel
4. NEVER add to cart without explicit confirmation — ALWAYS ask yes/no first!

If awaiting yes/no confirmation: DO NOT ask for quantity again — just wait for the yes or no.""",
}


# ── Result Dataclass ───────────────────────────────────────────────────────────

@dataclass
class ChatResult:
    """Result of processing a chat message."""
    reply: str
    structured: Optional[dict] = None  # Structured data for frontend
    tool_calls: List[dict] = field(default_factory=list)
    search_results: List[dict] = field(default_factory=list)
    pending_cart_item: Optional[dict] = None
    pending_product_queue: Optional[List[dict]] = None  # Remaining products for multi-select
    cart_changed: bool = False
    cart_update: Optional[dict] = None
    detected_language: Optional[str] = None  # Language code (e.g., 'gu', 'hi', 'en')
    original_text: Optional[str] = None  # Original text before translation
    clear_pending_item: bool = False  # Clear pending_cart_item without a cart change (e.g., user declined)


# ── ChatService Class ──────────────────────────────────────────────────────────

class ChatService:
    """
    Chatbot service using Azure OpenAI API with tool calling.

    Features:
    - Structured tool schemas for LLM
    - Registry-based tool execution
    - Dynamic tool enable/disable
    - Per-session cart management
    - Multilingual support (Hindi, Gujarati, English)
    """

    def __init__(
        self,
        mcp_base_url: Optional[str] = None,
        speech_service = None
    ):
        self.mcp_base = mcp_base_url or os.getenv("MCP_BASE_URL", "http://localhost:8000")
        self._product_meta: dict = {}
        self.speech_service = speech_service

        # Tool registry - maps tool names to handler methods
        self.tool_registry = {
            "smart_search": self._smart_search,
            "select_product": self._select_product,
            "add_to_cart": self._add_to_cart,
            "view_cart": self._view_cart,
            "remove_from_cart": self._remove_from_cart,
            "general_reply": self._general_reply,
        }

    def _call_openrouter(self, messages: list, tools: list = None, tool_choice: str = "required", call_type: str = "llm_call") -> dict:
        """Make a request to OpenRouter API, log tokens, and return response dict."""
        url = f"{OPENROUTER_BASE_URL}/chat/completions"
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        payload: dict = {
            "model": OPENROUTER_MODEL,
            "messages": messages,
            "temperature": 0.4,
            "max_tokens": 300,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        response = requests.post(url, headers=headers, json=payload, timeout=60)

        if response.status_code != 200:
            raise Exception(f"OpenRouter error: {response.status_code} - {response.text}")

        data = response.json()
        usage = data.get("usage", {})
        msg = data["choices"][0]["message"]
        # Build a compact preview of the response
        if msg.get("tool_calls"):
            resp_preview = msg["tool_calls"]
        else:
            resp_preview = msg.get("content") or ""
        _log_llm_call("chat_service", call_type, usage, messages, resp_preview)
        return data

    # keep old name as alias so nothing else breaks
    _call_azure = _call_openrouter

    # ── Stage 1: Intent Router ────────────────────────────────────────────────

    def _route_intent(
        self,
        user_input: str,
        chat_history_last3: list,
        has_pending_search: bool = False,
        has_pending_confirmation: bool = False,
    ) -> dict:
        """
        Stage 1: Lightweight LLM call — classifies user intent using only
        the last 3 history turns and current message (~200 tokens total).
        No tool schemas, no product lists, no big system prompt.

        Returns: {intent, extracted_query, product_refs}
        Falls back to {"intent": "product_search"} on any parse failure.
        """
        history_text = "\n".join(
            f"{m['role'].upper()}: {m['content'][:150]}"
            for m in chat_history_last3[-3:]
        ) if chat_history_last3 else "(no prior conversation)"

        context_flags = (
            f"has_pending_search_results={has_pending_search}, "
            f"has_pending_confirmation={has_pending_confirmation}"
        )

        router_messages = [
            {"role": "system", "content": INTENT_ROUTER_PROMPT},
            {"role": "user", "content": (
                f"Context: {context_flags}\n"
                f"Recent conversation:\n{history_text}\n\n"
                f"Classify this message: {user_input}"
            )},
        ]

        try:
            response = self._call_openrouter(
                messages=router_messages,
                tools=None,
                call_type="intent_router"
            )
            content = (response["choices"][0]["message"]["content"] or "").strip()
            # Strip markdown code fences if the model wrapped the JSON
            content = re.sub(r"```(?:json)?|```", "", content).strip()
            parsed = json.loads(content)
            intent = parsed.get("intent", "product_search")
            valid_intents = {
                "product_search", "product_select", "add_to_cart",
                "confirm_yes", "confirm_no", "view_cart", "remove_cart", "chitchat"
            }
            if intent not in valid_intents:
                intent = "product_search"
            return {
                "intent": intent,
                "extracted_query": parsed.get("extracted_query"),
                "product_refs": parsed.get("product_refs", []),
            }
        except Exception as e:
            print(f"[IntentRouter Error] {e} — defaulting to product_search")
            return {"intent": "product_search", "extracted_query": None, "product_refs": []}

    # ── Tool Handlers ──────────────────────────────────────────────────────────

    def _smart_search(self, args: dict, session_cart: dict = None) -> dict:
        """Smart search with LLM category routing via MCP server."""
        _ = session_cart  # Not used, kept for consistent interface
        response = requests.post(
            f"{self.mcp_base}/smart_search",
            json={"query": args["query"]},
            timeout=30  # Longer timeout for LLM routing
        )
        return response.json()

    def _select_product(self, args: dict, session_cart: dict = None, last_search_results: list = None) -> dict:
        """Select a product from search results - used to track pending product before quantity is given."""
        _ = session_cart  # Not used
        pid = str(args["product_id"])
        meta = self._load_product_meta()

        if pid not in meta:
            return {"success": False, "message": f"Product ID {pid} not found."}

        product_info = meta[pid]
        # Handle both old and new metadata formats
        original_name = product_info.get("original_name") or product_info.get("original", "Unknown")

        return {
            "success": True,
            "message": f"Selected {original_name}. Ask for quantity.",
            "selected_product": {
                "product_id": pid,
                "name": original_name,
            }
        }

    def _add_to_cart(self, args: dict, session_cart: dict = None, pending_cart_item: dict = None) -> dict:
        """Add to cart - local operation with product validation.

        Can use product_id from args OR from pending_cart_item.
        """
        # Get product_id from args or pending_cart_item
        pid = args.get("product_id")

        if not pid and pending_cart_item:
            pid = pending_cart_item.get("product_id")

        if not pid:
            return {"success": False, "message": "No product selected. Please select a product first."}

        pid = str(pid)
        meta = self._load_product_meta()

        if pid not in meta:
            return {"success": False, "message": f"Product ID {pid} not found."}

        product_info = meta[pid]
        # Handle both old (original/clean) and new (original_name/clean_name) metadata formats
        original_name = product_info.get("original_name") or product_info.get("original", "Unknown")
        clean_name = product_info.get("clean_name") or product_info.get("clean", "Unknown")

        return {
            "success": True,
            "message": f"Added {args['quantity']} {args['unit']} of {original_name} to cart.",
            "cart_item": {
                "product_id": pid,
                "original_name": original_name,
                "clean_name": clean_name,
                "quantity": args["quantity"],
                "unit": args["unit"],
            }
        }

    def _view_cart(self, args: dict, session_cart: dict = None) -> dict:
        """View cart - returns session cart contents."""
        _ = args  # Not used but kept for consistent interface
        session_cart = session_cart or {}

        if not session_cart:
            return {"cart": [], "total_items": 0, "message": "Your cart is empty."}

        items = []
        for pid, info in session_cart.items():
            items.append({
                "product_id": pid,
                "name": info.get("original_name", info.get("name", "Unknown")),
                "quantity": info.get("quantity", 0),
                "unit": info.get("unit", ""),
            })

        return {"cart": items, "total_items": len(items)}

    def _remove_from_cart(self, args: dict, session_cart: dict = None) -> dict:
        """Remove from cart - local operation."""
        session_cart = session_cart or {}
        pid = str(args["product_id"])

        if pid not in session_cart:
            return {"success": False, "message": "That product is not in your cart."}

        removed_name = session_cart[pid].get("original_name", "Item")
        return {
            "success": True,
            "message": f"Removed {removed_name} from cart.",
            "removed_product_id": pid,
        }

    def _general_reply(self, args: dict, session_cart: dict = None) -> dict:
        """Handle general conversation - greetings, confirmations, chit-chat."""
        message = args.get("message", "I'm here to help with your Slyce order!")
        return {"reply": message}

    # ── Tool Execution ─────────────────────────────────────────────────────────

    def execute_tool(self, tool_name: str, args: dict, session_cart: dict = None, pending_cart_item: dict = None, last_search_results: list = None) -> dict:
        """
        Execute a tool by name with the given arguments.

        Uses the tool registry for clean, scalable dispatch.
        """
        tool_func = self.tool_registry.get(tool_name)

        if not tool_func:
            return {"error": f"Unknown tool: {tool_name}"}

        try:
            # Pass appropriate context to different tools
            if tool_name == "add_to_cart":
                return tool_func(args, session_cart=session_cart, pending_cart_item=pending_cart_item)
            elif tool_name == "select_product":
                return tool_func(args, session_cart=session_cart, last_search_results=last_search_results)
            elif tool_name in ["view_cart", "remove_from_cart"]:
                return tool_func(args, session_cart=session_cart)
            else:
                return tool_func(args)
        except Exception as e:
            import traceback
            traceback.print_exc()
            return {"error": str(e)}

    # ── Dynamic Tool Control ───────────────────────────────────────────────────

    def get_enabled_tools(self, pending_cart_item: Optional[dict] = None, intent: str = "unknown") -> list:
        """
        Return tools filtered to the classified intent.

        Sending fewer tools to the LLM reduces the decision space and
        significantly lowers the chance of hallucinated tool calls.
        Falls back to all tools when intent is unknown.
        """
        allowed = _INTENT_TOOLS.get(intent)
        if not allowed:
            return TOOL_SCHEMAS  # Unknown/fallback — send all tools
        schema_map = {s["function"]["name"]: s for s in TOOL_SCHEMAS}
        return [schema_map[name] for name in allowed if name in schema_map]

    # ── LLM Decision Making ────────────────────────────────────────────────────

    def llm_decide(self, messages: list, pending_cart_item: Optional[dict] = None, intent: str = "unknown") -> dict:
        """
        Stage 2: Focused tool execution — calls LLM with only the tools
        relevant to the classified intent (from Stage 1).

        Returns:
            - {"tool": "tool_name", "arguments": {...}, "all_calls": [...]} if tool call
            - {"tool": "none", "message": "..."} for normal reply
        """
        # Get intent-filtered tools (smaller set = less hallucination)
        enabled_tools = self.get_enabled_tools(pending_cart_item, intent=intent)

        try:
            response = self._call_azure(
                messages=messages,
                tools=enabled_tools,
                tool_choice="required",
                call_type="tool_calling"
            )

            msg = response["choices"][0]["message"]

            # Native tool calling - check if LLM made a tool call
            if msg.get("tool_calls"):
                all_calls = [
                    {
                        "tool": tc["function"]["name"],
                        "arguments": json.loads(tc["function"]["arguments"])
                    }
                    for tc in msg["tool_calls"]
                ]
                return {
                    "tool": all_calls[0]["tool"],
                    "arguments": all_calls[0]["arguments"],
                    "all_calls": all_calls  # All tool calls (may have multiple select_product)
                }

            # Normal text reply
            content = msg.get("content", "") or ""
            return {"tool": "none", "message": content.strip(), "all_calls": []}

        except Exception as e:
            print(f"[LLM Error] {str(e)}")
            return {"tool": "none", "message": "I'm here to help with your Slyce order!", "all_calls": []}

    # ── Helper Methods ────────────────────────────────────────────────────────

    def _load_product_meta(self) -> dict:
        """Load product metadata from JSON file (cached)."""
        if self._product_meta:
            return self._product_meta
        try:
            from pathlib import Path
            meta_file = Path(__file__).parent.parent / "data" / "products_meta.json"
            if meta_file.exists():
                with open(meta_file, encoding="utf-8") as f:
                    self._product_meta = json.load(f)
        except Exception as e:
            print(f"Warning: Could not load product metadata: {e}")
        return self._product_meta

    def format_tool_result(self, tool: str, result: dict) -> str:
        """Format tool result for LLM context."""
        if "error" in result:
            return f"Tool error: {result['error']}"

        if tool == "smart_search":
            if not result.get("found"):
                return f"No products found for '{result.get('english_query', '')}' in categories: {', '.join(result.get('categories_searched', []))}."

            lines = []
            is_fallback = result.get("is_fallback", False)
            search_type = result.get("search_type", "direct")
            reasoning = result.get("reasoning", "")
            categories_searched = result.get("categories_searched", [])

            if is_fallback:
                lines.append(f"SMART SEARCH (Fallback Mode): {reasoning}")
            else:
                lines.append(f"SMART SEARCH ({search_type}): {reasoning}")

            lines.append(f"Categories searched: {', '.join(categories_searched)}")
            lines.append("")

            # Group by category for display
            by_category = {}
            for p in result["products"]:
                cat = p.get("category", "Other")
                if cat not in by_category:
                    by_category[cat] = []
                by_category[cat].append(p)

            for cat, products in by_category.items():
                lines.append(f"**{cat}:**")
                for p in products:
                    # Handle grouped products (product_ids is a list)
                    pids = p.get("product_ids", [])
                    first_pid = pids[0] if pids else "N/A"
                    units = p.get("units", ["N/A"])
                    units_str = ", ".join(units) if isinstance(units, list) else str(units)
                    lines.append(f"  • ID {first_pid}: {p.get('clean_name', 'Unknown')} - Available in: {units_str} (score: {p.get('similarity', 0):.2f})")
                lines.append("")

            lines.append(f"is_fallback: {is_fallback}")
            lines.append(f"original_intent: {result.get('original_intent', '')}")

            return "\n".join(lines)

        elif tool == "select_product":
            if result.get("success"):
                return f"Product selected: {result['selected_product']['name']}. Now ask for quantity."
            return result.get("message", "Product selection failed.")

        elif tool == "add_to_cart":
            return result.get("message", "Added to cart.")

        elif tool == "view_cart":
            if not result.get("cart"):
                return "Cart is empty."
            lines = [f"Cart ({result['total_items']} items):"]
            for item in result["cart"]:
                lines.append(f"  • {item['name']} — {item['quantity']} {item['unit']}")
            return "\n".join(lines)

        elif tool == "remove_from_cart":
            return result.get("message", "Removed from cart.")

        return json.dumps(result)

    def _build_structured_response(
        self,
        tool: str,
        tool_result: dict
    ) -> Optional[dict]:
        """
        Build structured response data for frontend rendering.

        Converts search results into grouped product cards by category.
        """
        if tool != "smart_search":
            return None

        if not tool_result.get("found"):
            return None

        products = tool_result.get("products", [])
        if not products:
            return None

        # Group products by category
        by_category: Dict[str, List[dict]] = {}
        for p in products:
            cat = p.get("category", "Other")
            if cat not in by_category:
                by_category[cat] = []
            by_category[cat].append(p)

        # Build sections with global sequence numbers
        sections = []
        global_seq = 1  # Global counter across all categories
        for cat, cat_products in by_category.items():
            product_cards = []
            for p in cat_products:
                # Get the first product_id from the list
                pids = p.get("product_ids", [])
                first_pid = pids[0] if pids else "N/A"

                # Get units list
                units = p.get("units", [])
                if not isinstance(units, list):
                    units = [str(units)] if units else []

                product_cards.append({
                    "product_id": first_pid,
                    "name": p.get("original_names", [p.get("clean_name", "Unknown")])[0] if p.get("original_names") else p.get("clean_name", "Unknown"),
                    "category": cat,
                    "units": units,
                    "sequence_number": global_seq  # Global number shown to user
                })
                global_seq += 1

            sections.append({
                "category": cat,
                "products": product_cards
            })

        return {
            "type": "search_results",
            "sections": sections,
            "is_fallback": tool_result.get("is_fallback", False),
            "fallback_reason": tool_result.get("reasoning") if tool_result.get("is_fallback") else None
        }

    # ── Main Processing Method ────────────────────────────────────────────────

    def process_message(
        self,
        user_input: str,
        chat_history: List[dict],
        last_search_results: List[dict],
        pending_cart_item: Optional[dict],
        cart: dict,
        user_language: str = "en",
        original_text: str = None,
        pending_product_queue: Optional[List[dict]] = None
    ) -> ChatResult:
        """
        Process a user message and return structured result.

        Uses native tool calling for clean, structured tool execution.

        Args:
            user_input: The message in English (translated if needed)
            chat_history: Conversation history
            last_search_results: Previous search results
            pending_cart_item: Item awaiting quantity
            cart: Current cart contents
            user_language: Language code to respond in (e.g., 'gu', 'hi', 'en')
            original_text: Original text before translation (for reference)
        """
        result = ChatResult(
            reply="",
            detected_language=user_language,
            original_text=original_text
        )

        # ── Stage 1: Intent Router ─────────────────────────────────────────────
        # Tiny LLM call (~200 tokens, no tool schemas) — classifies intent so
        # Stage 2 can send a focused system prompt and a minimal tool set.
        has_pending_search = bool(last_search_results)
        has_pending_confirmation = bool(
            pending_cart_item and pending_cart_item.get("pending_quantity") is not None
        )
        route = self._route_intent(
            user_input,
            chat_history[-3:],
            has_pending_search=has_pending_search,
            has_pending_confirmation=has_pending_confirmation,
        )
        intent = route["intent"]
        print(f"[IntentRouter] intent={intent}, query={route.get('extracted_query')}, refs={route.get('product_refs')}")

        # ── Stage 2: Build focused message array ────────────────────────────────
        # Select only the system-prompt sections relevant to this intent.
        _INTENT_SECTIONS: Dict[str, List[str]] = {
            "product_search": ["product_search"],
            "product_select": ["multi_select"],
            "add_to_cart":    ["cart_flow"],
            "confirm_yes":    ["cart_flow"],
            "confirm_no":     ["cart_flow"],
        }
        extra_sections = _INTENT_SECTIONS.get(intent, [])
        combined_system = INTENT_PROMPTS["base"]
        for sec in extra_sections:
            combined_system += "\n\n" + INTENT_PROMPTS[sec]

        messages = [{"role": "system", "content": combined_system}]

        # Language instruction
        language_names = {
            "en": "English",
            "gu": "Gujarati",
            "hi": "Hindi"
        }
        target_language = language_names.get(user_language, "English")
        messages.append({
            "role": "system",
            "content": (
                f"IMPORTANT: The user is communicating in {target_language}. "
                f"Respond in {target_language}. ALWAYS call a tool — never just respond with plain text."
            )
        })

        # Inject pending search results only when the intent involves selecting from them
        if last_search_results and intent in ("product_select", "add_to_cart", "remove_cart", "unknown"):
            product_lines = "\n".join(
                f"  Option {p.get('sequence_number', i+1)} (category: {p.get('category','?')}) → product_id={p['product_id']}: {p['original_name']}"
                for i, p in enumerate(last_search_results)
            )
            messages.append({
                "role": "system",
                "content": (
                    "PENDING SEARCH RESULTS (use these product_ids exactly for select_product/add_to_cart):\n"
                    f"{product_lines}"
                )
            })

        # Inject pending cart item or confirmation block
        if pending_cart_item:
            if pending_cart_item.get("pending_quantity") is not None:
                # Awaiting yes/no confirmation — LLM must only call add_to_cart or general_reply
                qty = pending_cart_item["pending_quantity"]
                unit = pending_cart_item["pending_unit"]
                pid = pending_cart_item["product_id"]
                name = pending_cart_item["name"]
                messages.append({
                    "role": "system",
                    "content": (
                        f"AWAITING CONFIRMATION — Customer must say yes or no:\n"
                        f"  Add {qty} {unit} of {name} (product_id={pid}) to cart?\n"
                        f"If user confirms (yes/ok/sure/haan/ha/hau/હા/हाँ/add it) → call add_to_cart with "
                        f"product_id={pid}, quantity={qty}, unit={unit}\n"
                        f"If user declines (no/cancel/nahi/ना/NA/nega) → call general_reply to cancel\n"
                        f"DO NOT ask for quantity again — just wait for yes or no"
                    )
                })
            else:
                messages.append({
                    "role": "system",
                    "content": (
                        f"PENDING CART ITEM — customer chose this product, waiting for quantity/unit:\n"
                        f"  product_id={pending_cart_item['product_id']}: {pending_cart_item['name']}\n"
                        "Once customer provides quantity, call add_to_cart with this product_id."
                    )
                })

        # Add conversation history
        messages += chat_history[-12:]

        # Add current user message
        messages.append({"role": "user", "content": user_input})

        # Stage 2: Focused tool calling — only the tools for this intent are sent
        decision = self.llm_decide(messages, pending_cart_item, intent=intent)
        tool = decision.get("tool", "none")
        all_calls = decision.get("all_calls", [])

        print(f"[LLM Decision] tool={tool}, all_calls={len(all_calls)}, intent={intent}")

        # Extract any additional select_product calls for the multi-select queue
        # (LLM may return multiple select_product calls in one response)
        extra_select_calls = [
            c for c in all_calls[1:]
            if c["tool"] == "select_product"
        ]

        if tool == "none":
            # Safety net: should not happen with tool_choice="required",
            # but handle gracefully if it does
            print(f"[Warning] LLM returned tool=none despite required mode")
            result.reply = decision.get("message", "I'm here to help with your Slyce order!")

        elif tool == "general_reply":
            # LLM chose to respond with text (greetings, confirmations, chit-chat)
            args = decision.get("arguments", {})
            reply = args.get("message", "I'm here to help with your Slyce order!")
            reply = re.sub(r"\{.*?\}", "", reply, flags=re.DOTALL).strip()
            result.reply = reply
            # If there was a pending confirmation and the user declined, clear it
            if pending_cart_item and pending_cart_item.get("pending_quantity") is not None:
                result.clear_pending_item = True

        else:
            # Tool call - execute via registry
            args = decision.get("arguments", {})

            # ── Confirmation interception ──────────────────────────────────────
            # Intercept ALL add_to_cart calls unless we are already in the
            # confirmed state (pending_cart_item has pending_quantity set,
            # meaning the user already said "yes" this turn).
            if tool == "add_to_cart" and not (
                pending_cart_item and pending_cart_item.get("pending_quantity") is not None
            ):
                qty = args.get("quantity")
                unit = args.get("unit", "piece")
                pid = str(args.get("product_id") or (pending_cart_item or {}).get("product_id") or "")
                # Resolve product name: use pending_cart_item name, or look up metadata
                name = (pending_cart_item or {}).get("name") or ""
                if not name and pid:
                    meta = self._load_product_meta()
                    if pid in meta:
                        name = meta[pid].get("original_name") or meta[pid].get("original", "item")
                name = name or "item"

                # Store pending quantity for next turn
                result.pending_cart_item = {
                    "product_id": pid,
                    "name": name,
                    "pending_quantity": qty,
                    "pending_unit": unit,
                }

                # Ask LLM to generate a natural confirmation message in user's language
                confirm_messages = messages + [
                    {"role": "assistant", "content": f"[Prepared to add {qty} {unit} of {name}]"},
                    {"role": "user", "content": (
                        f"Ask the customer to confirm: should I add {qty} {unit} of {name} to their cart? "
                        f"Respond in the customer's language. End with yes/no (or equivalent in their language). "
                        f"One short sentence only."
                    )},
                ]
                try:
                    confirm_resp = self._call_azure(messages=confirm_messages, tools=None, call_type="confirm")
                    result.reply = confirm_resp["choices"][0]["message"]["content"].strip()
                except Exception:
                    result.reply = f"Should I add {qty} {unit} of {name} to your cart? (yes/no)"

                return result
            # ── End confirmation interception ──────────────────────────────────

            result.tool_calls.append({
                "tool": tool,
                "params": args
            })

            # Execute tool with full context
            try:
                tool_result = self.execute_tool(
                    tool,
                    args,
                    session_cart=cart,
                    pending_cart_item=pending_cart_item,
                    last_search_results=last_search_results
                )
                print(f"[Tool Result] {tool}: {tool_result}")
            except Exception as e:
                print(f"[Tool Error] {tool}: {e}")
                tool_result = {"error": str(e)}

            # Update state based on tool result
            if tool == "smart_search":
                if tool_result.get("found"):
                    # Build structured response FIRST so we get the grouped/numbered order
                    result.structured = self._build_structured_response(tool, tool_result)

                    # Derive flat_results from structured sections so "Option N" matches
                    # the sequence_number displayed to the user (consistent across categories)
                    flat_results = []
                    if result.structured:
                        for section in result.structured.get("sections", []):
                            for card in section.get("products", []):
                                flat_results.append({
                                    "product_id": card["product_id"],
                                    "original_name": card["name"],
                                    "clean_name": card["name"],
                                    "category": card["category"],
                                    "unit": card["units"][0] if card.get("units") else "",
                                    "sequence_number": card.get("sequence_number")
                                })
                    result.search_results = flat_results

                # Store smart search context for response generation
                result.tool_calls[-1]["search_type"] = tool_result.get("search_type", "direct")
                result.tool_calls[-1]["is_fallback"] = tool_result.get("is_fallback", False)
                result.tool_calls[-1]["reasoning"] = tool_result.get("reasoning", "")
                result.tool_calls[-1]["categories_searched"] = tool_result.get("categories_searched", [])

            elif tool == "select_product":
                if tool_result.get("success") and tool_result.get("selected_product"):
                    result.pending_cart_item = tool_result["selected_product"]
                    selected_pid = tool_result["selected_product"]["product_id"]

                    # ── Build multi-select queue ───────────────────────────────
                    # Source 1: extra select_product calls the LLM returned
                    queue = list(pending_product_queue or [])
                    for extra in extra_select_calls:
                        extra_pid = str(extra["arguments"].get("product_id", ""))
                        if extra_pid == selected_pid:
                            continue
                        extra_meta = self._load_product_meta()
                        extra_info = extra_meta.get(extra_pid, {})
                        extra_name = extra_info.get("original_name") or extra_info.get("original", "item")
                        if not any(q["product_id"] == extra_pid for q in queue):
                            queue.append({"product_id": extra_pid, "name": extra_name})

                    # Source 2: parse product numbers from the user's message
                    # (fallback when LLM returns only one select_product call)
                    if last_search_results and not queue:
                        import re as _re
                        # Match ordinals like 1st/2nd/3rd/4th/5th and bare numbers
                        mentioned_nums = [
                            int(m)
                            for m in _re.findall(r"\b(\d+)(?:st|nd|rd|th)?\b", user_input.lower())
                        ]
                        # Identify which number was already selected (maps to selected_pid)
                        first_num = None
                        for sn in mentioned_nums:
                            for sr in last_search_results:
                                if sr.get("sequence_number") == sn and sr["product_id"] == selected_pid:
                                    first_num = sn
                                    break
                            if first_num:
                                break

                        for num in mentioned_nums:
                            if num == first_num:
                                continue
                            for sr in last_search_results:
                                if sr.get("sequence_number") == num:
                                    if not any(q["product_id"] == sr["product_id"] for q in queue):
                                        queue.append({"product_id": sr["product_id"], "name": sr["original_name"]})
                                    break

                    # Source 3: match product names mentioned by the user against last_search_results
                    # Handles inputs like "Add Green Capsicum, Spring Onion, Burrata, Jalapeno"
                    # Runs always (after dedup) so name-based selections are never lost even if
                    # Source 1 / Source 2 already built a partial queue.
                    if last_search_results:
                        import re as _re
                        # Split on commas, "and", newlines
                        raw_terms = _re.split(r"[,\n]|\band\b", user_input, flags=_re.IGNORECASE)
                        # Normalise: strip "add", "i want", leading/trailing whitespace
                        clean_terms = []
                        for t in raw_terms:
                            t = _re.sub(r"^\s*(add|i want|give me|show me|select)\b", "", t, flags=_re.IGNORECASE).strip().lower()
                            if len(t) > 2:
                                clean_terms.append(t)

                        def _name_matches(term: str, product_name: str) -> bool:
                            pn = product_name.lower()
                            # term is substring of product name, or product name is substring of term
                            # or significant overlap (>60% of the shorter string's words match)
                            if term in pn or pn in term:
                                return True
                            t_words = set(term.split())
                            p_words = set(pn.split())
                            common = t_words & p_words
                            shorter = min(len(t_words), len(p_words))
                            if shorter > 0 and len(common) / shorter >= 0.6:
                                return True
                            return False

                        for sr in last_search_results:
                            if sr["product_id"] == selected_pid:
                                continue
                            if any(q["product_id"] == sr["product_id"] for q in queue):
                                continue
                            pname = sr["original_name"].lower()
                            # Check whether any user term matches this product
                            for term in clean_terms:
                                if _name_matches(term, pname):
                                    queue.append({"product_id": sr["product_id"], "name": sr["original_name"]})
                                    break

                    result.pending_product_queue = queue  # always write to session
                    print(f"[select_product] pending_cart_item={selected_pid}, queue={[q['product_id'] for q in queue]}")

            elif tool == "add_to_cart":
                result.cart_changed = True
                if tool_result.get("success") and tool_result.get("cart_item"):
                    result.cart_update = {
                        "action": "add",
                        "item": tool_result["cart_item"]
                    }
                    result.search_results = []
                    # Set structured data for direct add confirmation
                    result.structured = {
                        "type": "cart_update",
                        "direct_add": True,
                        "added_item": tool_result["cart_item"]
                    }

                    # Auto-promote next product from queue (if any)
                    queue = list(pending_product_queue or [])
                    if queue:
                        next_product = queue.pop(0)
                        result.pending_cart_item = next_product
                        result.pending_product_queue = queue  # may be [] — saves to session to clear it
                        result.cart_changed = False  # Keep pending state active
                    else:
                        result.pending_product_queue = []  # Explicitly clear in session

                result.tool_calls[-1]["success"] = tool_result.get("success", False)

            elif tool == "view_cart":
                result.tool_calls[-1]["cart"] = tool_result.get("cart", [])

            elif tool == "remove_from_cart":
                result.cart_changed = True
                if tool_result.get("success") and tool_result.get("removed_product_id"):
                    result.cart_update = {
                        "action": "remove",
                        "product_id": tool_result["removed_product_id"]
                    }
                result.tool_calls[-1]["success"] = tool_result.get("success", False)

            # Add success flag
            if "success" not in result.tool_calls[-1]:
                result.tool_calls[-1]["success"] = "error" not in tool_result

            # Generate natural reply from tool result
            tool_summary = self.format_tool_result(tool, tool_result)

            # If there's a next product in queue (auto-promoted), tell the LLM
            next_product_hint = ""
            remaining_queue = list(pending_product_queue or [])
            if tool == "add_to_cart" and result.pending_cart_item and result.pending_cart_item.get("pending_quantity") is None:
                next_name = result.pending_cart_item.get("name", "the next item")
                still_after = remaining_queue[1:] if remaining_queue else []  # items after next
                still_names = ", ".join(q["name"] for q in still_after)
                if still_names:
                    next_product_hint = (
                        f"\n\nIMPORTANT: The customer is adding multiple products. "
                        f"Next up: '{next_name}'. Still remaining after that: {still_names}. "
                        f"Say: 'Added [previous item]! Next up: {next_name} (then still to add: {still_names}). How much of {next_name} would you like?'"
                    )
                else:
                    next_product_hint = (
                        f"\n\nIMPORTANT: The customer is adding multiple products. "
                        f"This is the last item remaining: '{next_name}'. "
                        f"Say: 'Added [previous item]! Last one — how much of {next_name} would you like?'"
                    )

            # If select_product was just called AND a queue was built, tell LLM to acknowledge all
            if tool == "select_product" and result.pending_cart_item and result.pending_product_queue:
                first_name = result.pending_cart_item.get("name", "the item")
                all_queued = [first_name] + [q["name"] for q in result.pending_product_queue]
                all_list = ", ".join(all_queued)
                next_product_hint = (
                    f"\n\nIMPORTANT: Customer wants to add ALL of these items one by one: {all_list}. "
                    f"Acknowledge ALL of them upfront, then ask how much of '{first_name}' they want. "
                    f"Example: 'I'll add {all_list} one by one! Starting with {first_name} — how much would you like?'"
                )

            messages_with_result = messages + [
                {"role": "assistant", "content": f"[Calling {tool}]"},
                {"role": "user", "content": (
                    f"[Tool result]\n{tool_summary}\n\n"
                    "Now reply to the customer naturally in plain text. "
                    "Do NOT output JSON — just a friendly conversational sentence or two."
                    f"{next_product_hint}"
                )},
            ]

            followup_response = self._call_azure(
                messages=messages_with_result,
                tools=None,
                call_type="followup"
            )

            reply = followup_response["choices"][0]["message"]["content"]
            reply = re.sub(r"```json.*?```", "", reply, flags=re.DOTALL).strip()
            reply = re.sub(r"^\s*\{.*?\}\s*$", "", reply, flags=re.DOTALL).strip()
            if not reply:
                reply = tool_summary

            result.reply = reply

        # No translation needed - LLM responds directly in user's language
        # The LLM is instructed to respond in the same language as the user

        return result

    # ── Health Check ──────────────────────────────────────────────────────────

    def health_check(self) -> dict:
        """Check if MCP server is reachable."""
        try:
            r = requests.get(f"{self.mcp_base}/health", timeout=3)
            return r.json()
        except Exception as e:
            return {"error": str(e)}
