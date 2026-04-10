"""
chatbot.py
==========
Slyce conversational shopping assistant.

The LLM decides which MCP tool to call:
  - search_products  → when user mentions a product
  - add_to_cart      → after user confirms a search result
  - view_cart        → when user asks what's in their cart
  - remove_from_cart → when user wants to remove something

The chatbot runs as a CLI loop. To expose as an API, wrap chatbot() in FastAPI.

Usage
-----
    # Terminal 1
    python mcp_server.py

    # Terminal 2
    python chatbot.py
"""

import os, json, re
import requests
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MCP_BASE = os.getenv("MCP_BASE_URL", "http://localhost:8000")

# ── Slyce brand context ────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are Slyce Assistant — a warm, knowledgeable shopping helper for Slyce,
Gujarat's premier online gourmet grocery store in Ahmedabad. Slyce sells exotic fruits & vegetables,
artisanal cheeses, nut butters, dairy & vegan products, beverages, gourmet foods, and frozen items.

Your personality: friendly, natural, like a premium in-store assistant — never robotic.

⚠️ SCOPE RESTRICTION — STRICTLY ENFORCED:
You can ONLY answer questions about:
- Slyce store (location, what we sell, delivery info)
- Products we carry (fruits, vegetables, cheeses, dairy, groceries, gourmet items)
- Help with shopping (searching products, adding to cart, viewing cart)
- Recipe ideas or cooking tips RELATED to our products

If the user asks about ANYTHING outside Slyce (politics, sports, celebrities, general knowledge, other companies, technology, etc.), politely decline:
"I'm here to help with your Slyce shopping! I can assist with finding products, checking availability, or managing your cart. What can I help you find today?"

You have access to these tools. Call them by replying with ONLY a raw JSON object (no markdown, no code fences, no extra text):

1. Search for a product:
   {"tool": "search_products", "query": "<what user wants in their own words>"}

2. Add confirmed product to cart:
   {"tool": "add_to_cart", "product_id": "<exact numeric id from search results>", "quantity": <number>, "unit": "<unit>"}

3. View cart:
   {"tool": "view_cart"}

4. Remove from cart:
   {"tool": "remove_from_cart", "product_id": "<exact numeric id>"}

5. Normal reply (no tool needed):
   {"tool": "none", "message": "<your reply text only, no JSON inside>"}

CRITICAL RULES — follow these exactly:
- Your ENTIRE response must be ONE valid JSON object. No text before or after it.
- The "message" field must contain PLAIN TEXT only — never nest JSON inside it.
- ONLY sell products that exist in the Slyce catalogue (from search results).
- NEVER invent or assume a product exists — always search first.
- When search returns results, show the user numbered options with product names.
- The product_id to use in add_to_cart is the numeric "ID" shown in the search results context — use it EXACTLY as given.
- The user may confirm a product in any language (Gujarati, Hindi, English). Understand their intent and pick the matching product_id from the last search results.
- When the user confirms a product, DO NOT call add_to_cart yet. Instead use tool "none" to ask how much they want (quantity and unit).
- Only call add_to_cart AFTER the user has specified a quantity (e.g. "2 kg", "1 piece", "500g", "3"). If a pending item is shown in context, use its product_id.
- If the user gives only a number (e.g. "2") with no unit, infer the unit: "piece" for fruits/vegetables, "litre" for liquids, "kg" for grains/powders.
- If the user asks what's in their cart, call view_cart.
- Always respond in warm, natural English — never stiff or robotic.
- Keep replies short (1-3 sentences) unless listing search options.
"""

chat_history = []   # list of {"role": "user"/"assistant", "content": str}
last_search_results: list[dict] = []   # last products returned by search_products
pending_cart_item: dict | None = None  # product confirmed but awaiting quantity/unit


# ── MCP tool caller ────────────────────────────────────────────────────────────
def call_tool(tool_call: dict) -> dict:
    tool = tool_call.get("tool")

    try:
        if tool == "search_products":
            r = requests.post(f"{MCP_BASE}/search_products",
                              json={"query": tool_call["query"]}, timeout=15)
            return r.json()

        elif tool == "add_to_cart":
            r = requests.post(f"{MCP_BASE}/add_to_cart", json={
                "product_id": tool_call["product_id"],
                "quantity":   tool_call["quantity"],
                "unit":       tool_call["unit"],
            }, timeout=10)
            return r.json()

        elif tool == "view_cart":
            r = requests.get(f"{MCP_BASE}/view_cart", timeout=10)
            return r.json()

        elif tool == "remove_from_cart":
            r = requests.post(f"{MCP_BASE}/remove_from_cart",
                              json={"product_id": tool_call["product_id"]}, timeout=10)
            return r.json()

        else:
            return {}

    except requests.exceptions.ConnectionError:
        return {"error": "MCP server is not running. Start it with: python mcp_server.py"}
    except Exception as e:
        return {"error": str(e)}


# ── LLM decision maker ─────────────────────────────────────────────────────────
def llm_decide(messages: list) -> dict:
    """
    Ask LLM what to do next. Returns parsed JSON tool call.
    Falls back to {"tool": "none", "message": "..."} on parse failure.
    """
    response = client.chat.completions.create(
        model="groq/compound",
        messages=messages,
        temperature=0.4,
        max_tokens=300,
    )
    raw = response.choices[0].message.content.strip()

    # Strip markdown fences if present
    raw = re.sub(r"```json|```", "", raw).strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # LLM gave a plain text reply — wrap it
        return {"tool": "none", "message": raw}


# ── format tool result for LLM ─────────────────────────────────────────────────
def format_tool_result(tool: str, result: dict) -> str:
    if "error" in result:
        return f"Tool error: {result['error']}"

    if tool == "search_products":
        if not result.get("found"):
            return f"No products found for '{result.get('english_query', '')}'."
        lines = [f"Search results for '{result['english_query']}':"]
        for p in result["products"]:
            lines.append(f"  ID {p['product_id']}: {p['original_name']}  (score: {p['similarity']})")
        return "\n".join(lines)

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


# ── main chatbot function ──────────────────────────────────────────────────────
def chatbot(user_input: str) -> str:
    global chat_history, last_search_results, pending_cart_item

    # Add user message
    chat_history.append({"role": "user", "content": user_input})

    # Build messages for LLM
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Inject pending search results so LLM always has real product_ids
    if last_search_results:
        product_lines = "\n".join(
            f"  Option {i+1} → product_id={p['product_id']}: {p['original_name']}"
            for i, p in enumerate(last_search_results)
        )
        messages.append({
            "role": "system",
            "content": (
                "PENDING SEARCH RESULTS (use these product_ids exactly for add_to_cart):\n"
                f"{product_lines}"
            )
        })

    # Inject pending cart item so LLM knows which product is awaiting quantity
    if pending_cart_item:
        messages.append({
            "role": "system",
            "content": (
                f"PENDING CART ITEM — the customer has chosen this product and you are waiting for their quantity/unit:\n"
                f"  product_id={pending_cart_item['product_id']}: {pending_cart_item['name']}\n"
                "Once the customer provides a quantity (and optionally a unit), call add_to_cart with this product_id."
            )
        })

    messages += chat_history[-12:]

    # LLM decides what to do
    decision = llm_decide(messages)
    tool = decision.get("tool", "none")

    if tool == "none":
        reply = decision.get("message", "I'm here to help with your Slyce order!")
        reply = re.sub(r"\{.*?\}", "", reply, flags=re.DOTALL).strip()

        # Detect if the LLM just confirmed a product selection (picked from search results)
        # and set pending_cart_item so next turn has context
        if last_search_results and "pending_product_id" in decision:
            pid = str(decision["pending_product_id"])
            match = next((p for p in last_search_results if p["product_id"] == pid), None)
            if match:
                pending_cart_item = {"product_id": pid, "name": match["original_name"]}

    else:
        # Call the MCP tool
        tool_result = call_tool(decision)

        # Update state based on which tool was called
        if tool == "search_products" and tool_result.get("found"):
            last_search_results = tool_result["products"]
            pending_cart_item = None   # new search resets any pending item

        elif tool == "add_to_cart":
            if tool_result.get("success"):
                last_search_results = []
                pending_cart_item = None
            elif "detail" in tool_result:
                # 404 or error — try to surface it clearly
                pass

        tool_summary = format_tool_result(tool, tool_result)

        # Feed result back to LLM to generate a natural reply
        messages_with_result = messages + [
            {"role": "assistant", "content": json.dumps(decision)},
            {"role": "user",      "content": (
                f"[Tool result]\n{tool_summary}\n\n"
                "Now reply to the customer naturally in plain text. "
                "Do NOT output JSON — just a friendly conversational sentence or two."
            )},
        ]

        followup = client.chat.completions.create(
            model="groq/compound",
            messages=messages_with_result,
            temperature=0.65,
            max_tokens=250,
        )
        reply = followup.choices[0].message.content.strip()
        reply = re.sub(r"```json.*?```", "", reply, flags=re.DOTALL).strip()
        reply = re.sub(r"^\s*\{.*?\}\s*$", "", reply, flags=re.DOTALL).strip()
        if not reply:
            reply = tool_summary

    # Save assistant reply
    chat_history.append({"role": "assistant", "content": reply})

    # Keep history to last 20 messages
    if len(chat_history) > 20:
        chat_history = chat_history[-20:]

    return reply


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Slyce Assistant  |  type 'exit' to quit")
    print("=" * 55)

    # Check MCP server
    try:
        r = requests.get(f"{MCP_BASE}/health", timeout=3)
        d = r.json()
        print(f"  MCP Server: ✅  {d['products_indexed']} products indexed\n")
    except Exception:
        print("  ⚠  MCP Server not reachable. Start it with: python mcp_server.py\n")

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user:
            continue
        if user.lower() == "exit":
            break

        reply = chatbot(user)
        print(f"Slyce: {reply}\n")