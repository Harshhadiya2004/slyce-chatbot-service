# Slyce Chatbot — Complete System Flow

This document covers the full architecture, 3-stage LLM pipeline, session lifecycle, cart flow, and file map for the Slyce conversational shopping assistant.
---

## Table of Contents
1. [Architecture Overview](#architecture-overview)
2. [Tech Stack](#tech-stack)
3. [Request Lifecycle (end-to-end)](#request-lifecycle-end-to-end)
4. [Stage 1 — Intent Router](#stage-1--intent-router)
5. [Stage 2 — Focused Tool Executor](#stage-2--focused-tool-executor)
6. [Stage 3 — Reply Generator](#stage-3--reply-generator)
7. [Tool Reference](#tool-reference)
8. [Session State](#session-state)
9. [Cart Flow (Full Detail)](#cart-flow-full-detail)
10. [Multi-Product Selection Flow](#multi-product-selection-flow)
11. [Speech Input Flow](#speech-input-flow)
12. [LLM Calls Per Turn Summary](#llm-calls-per-turn-summary)
13. [File Map](#file-map)

---

## Architecture Overview

```
Browser (Next.js)
      |  POST /chat
      v
API Server  (FastAPI — api_server.py :8001)
      |
      +-- SpeechService  <--  Sarvam AI  (speech-to-text, language detect, translate)
      |
      +-- ChatService  (chat_service.py)
            |
            +-- Stage 1: _route_intent()      -->  OpenRouter LLM  (tiny intent call)
            +-- Stage 2: llm_decide()         -->  OpenRouter LLM  (focused tool call)
            +-- Stage 3: followup reply       -->  OpenRouter LLM  (plain text reply)
            |
            +-- Tool execution
                  +-- smart_search  -->  MCP Server (mcp_server.py :8000)
                  |                        +-- CategoryRouter (LLM-based) + FAISS
                  +-- select_product  -->  local (products_meta.json lookup)
                  +-- add_to_cart     -->  local
                  +-- view_cart       -->  local (session cart)
                  +-- remove_from_cart -->  local
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 14, React, Tailwind CSS |
| API Server | FastAPI (Python), Uvicorn — port 8001 |
| MCP Tool Server | FastAPI (Python), Uvicorn — port 8000 |
| LLM Model | google/gemini-2.0-flash-001 via OpenRouter (env: OPENROUTER_MODEL) |
| Vector Search | FAISS — 1 global + 22 per-category .faiss index files |
| Speech | Sarvam AI (STT + language detection + translation) |
| Session Store | In-memory Python dict — 60-min TTL, UUID-keyed |

---

## Request Lifecycle (end-to-end)

```
User types or speaks
        |
        v
[Frontend — ChatWidget.js]
POST /chat  { session_id, message, input_type }
        |
        v
[api_server.py — POST /chat]
1. get_or_create session  (UUID)
2. If speech  -->  SpeechService.process_base64_audio()
                     transcribed_text, detected_language, english_text
3. If text    -->  SpeechService.detect_text_language()
4. If non-English text  -->  SpeechService.translate_text()  -->  english_input
        |
        v
[chat_service.py — process_message()]
5. Stage 1: _route_intent()               <-- LLM call #1 (~200 tokens)
6. Build focused messages array (base + 1 prompt section)
7. Stage 2: llm_decide(intent=...)        <-- LLM call #2 (1-3 tools, trimmed context)
8. Execute tool via tool_registry
   -- if add_to_cart and not yet confirmed: CONFIRMATION INTERCEPTION
      --> LLM call #2b (confirm message)  and return early
9. Stage 3: followup reply generator      <-- LLM call #3 (tools=None, text only)
        |
        v
[api_server.py]
10. Update session (history, cart, pending_cart_item, search_results, queue)
11. Build ChatResponse
        |
        v
[Frontend]
12. Render reply text + product cards (structured) + cart badge update
```

---

## Stage 1 — Intent Router

**Method:** ChatService._route_intent()
**Goal:** Classify what the user wants *before* building the big message array.

### What it sends to the LLM

```
System:  INTENT_ROUTER_PROMPT  (~150 tokens — no tool schemas, no product lists)
User:    "Context: has_pending_search=True, has_pending_confirmation=False
          Recent conversation: (last 3 turns, max 150 chars each)
          Classify this message: <user_input>"
```

Only 2 messages. No tool schemas. No history beyond 3 turns.

### Intent Classes

| Intent | Meaning | Example inputs |
|---|---|---|
| product_search | Find/browse any product, dish, or ingredient | "potatoes", "undhiyu joie", "pizza toppings", "mane cheese joi che" |
| product_select | Pick from recently shown results by number or name | "3rd one", "the Burrata", "4 and 5" |
| dd_to_cart | Give quantity for an already-selected product | "500g", "2 kg", "3 pieces" |
| confirm_yes | Confirm a pending cart addition | "yes", "haan", "ha", "ok", "theek hai", "હા" |
| confirm_no | Decline a pending cart addition | "no", "nahi", "cancel", "na", "nega", "ના" |
| iew_cart | See current cart | "show my cart", "what's in cart" |
| 
emove_cart | Remove an item | "remove the avocado" |
| chitchat | Greetings, off-topic questions | "hi", "thanks", "what's the weather" |

### Output
```json
{
  "intent": "product_search",
  "extracted_query": "potato",
  "product_refs": []
}
```

Falls back to {"intent": "product_search"} on any parse failure — safe over-trigger.

---

## Stage 2 — Focused Tool Executor

**Method:** ChatService.llm_decide(intent=...)
**Goal:** Execute the right tool using a minimal, intent-specific system prompt and a reduced tool set.

### Token Reduction vs Old Single-Call Design

| | Before (one overloaded call) | After Stage 2 |
|---|---|---|
| System prompt | ~4 KB (all rules, all examples) | ~1.5–2 KB (base + 1 relevant section) |
| Tool schemas sent | All 6 tools | 1–3 tools |
| Pending search results | Always injected | Only for product_select, 
emove_cart |
| Token saving | — | ~40–60% fewer tokens |

### Intent → Tools Sent

| Intent | Tools available to LLM |
|---|---|
| product_search | smart_search, general_reply |
| product_select | select_product, general_reply |
| dd_to_cart | dd_to_cart, select_product, general_reply |
| confirm_yes | dd_to_cart, general_reply |
| confirm_no | general_reply |
| iew_cart | iew_cart, general_reply |
| 
emove_cart | 
emove_from_cart, iew_cart, general_reply |
| chitchat | general_reply |

### Intent → System Prompt Sections

INTENT_PROMPTS has 4 keys; Stage 2 always includes "base" plus at most one extra:

| Key | Always? | Added when intent is |
|---|---|---|
| "base" | Yes | — (persona, scope, language rules, core tool rules) |
| "product_search" | No | product_search |
| "multi_select" | No | product_select |
| "cart_flow" | No | dd_to_cart, confirm_yes, confirm_no |

### Context Injection Rules

| System block | Injected when |
|---|---|
| PENDING SEARCH RESULTS | Intent is product_select, dd_to_cart, 
emove_cart, or unknown |
| AWAITING CONFIRMATION | pending_cart_item.pending_quantity is set |
| PENDING CART ITEM | pending_cart_item exists but no pending_quantity yet |

---

## Stage 3 — Reply Generator

**Location:** inside process_message() after tool execution
**Goal:** Turn the structured tool result into a warm, natural language response.

### What it sends

```
[Full Stage 2 message array]
+ [assistant]  "[Calling <tool>]"
+ [user]       "[Tool result]\n<formatted output>\n\nNow reply naturally..."
               + optional next_product_hint (for multi-item queue)
```

	ools=None — zero tool schemas. Pure text generation.

### When Stage 3 fires

| Tool called | Stage 3 fires? |
|---|---|
| smart_search | Yes — generates 1-sentence intro before product cards |
| select_product | Yes — "Got it! How much would you like?" |
| dd_to_cart (confirmed) | Yes — "Added! Next up..." |
| iew_cart | Yes — natural cart summary |
| 
emove_from_cart | Yes — removal confirmation |
| general_reply | **No** — LLM already wrote the message in tool args |
| dd_to_cart intercepted | **No** — a dedicated confirm LLM call replaces it |

---

## Tool Reference

### smart_search
- **Transport:** HTTP POST {MCP_BASE_URL}/smart_search
- **Flow:** query → LLM category router → FAISS similarity search (up to 3 passes per category) → group by product name → filter → return
- **is_fallback=True:** Product not in catalogue; returns related ingredients/alternatives
- **Returns:** { found, products[], categories_searched[], search_type, is_fallback, reasoning }

### select_product
- **Transport:** Local — products_meta.json lookup
- **Purpose:** Records which product the user picked; stored in session.pending_cart_item
- **Returns:** { success, selected_product: { product_id, name } }

### dd_to_cart
- **Transport:** Local
- **Confirmation gate:** Always intercepted on the first call. Actually executes only when pending_cart_item.pending_quantity was set (user said "yes" on the previous turn)
- **Returns:** { success, cart_item: { product_id, original_name, quantity, unit } }

### iew_cart
- **Transport:** Local — reads session.cart
- **Returns:** { cart: [{name, quantity, unit}...], total_items }

### 
emove_from_cart
- **Transport:** Local
- **Returns:** { success, removed_product_id }

### general_reply
- **No execution** — LLM writes the reply text directly inside rgs.message
- **Used for:** Greetings, scope-blocked replies, confirmed declinations, chit-chat, off-topic blocks

---

## Session State

All state is stored in SessionState (in-memory, UUID key, 60-min TTL via SessionManager):

| Field | Type | Purpose |
|---|---|---|
| chat_history | list[dict] | Last 20 turns (
ole/content) |
| last_search_results | list[dict] | Flat product list from last search, with sequence_number |
| pending_cart_item | dict | None | Product selected but not yet confirmed for cart |
| pending_product_queue | list[dict] | Remaining products in a multi-item add sequence |
| cart | dict[pid → item] | Current cart contents, keyed by product ID |

### pending_cart_item shape

```json
{
  "product_id": "123",
  "name": "Organic Avocado",
  "pending_quantity": 2,
  "pending_unit": "piece"
}
```

pending_quantity is None when a product is selected but no quantity yet.
pending_quantity is set (non-None) when awaiting yes/no confirmation.

---

## Cart Flow (Full Detail)

```
User: "I want avocado"
  --> intent: product_search
  --> Stage 2: smart_search("avocado")
  --> Stage 3: "Here's what we have:" + product cards rendered

User: "2nd one"
  --> intent: product_select
  --> Stage 2: select_product(product_id="456")
  --> session.pending_cart_item = { product_id: "456", name: "Avocado" }
  --> Stage 3: "Great choice! How much would you like?"

User: "3 pieces"
  --> intent: add_to_cart
  --> Stage 2: LLM calls add_to_cart(quantity=3, unit="piece")
  |
  +-- CONFIRMATION INTERCEPTION ------------------------------------------
  |   pending_quantity not yet set --> intercept
  |   result.pending_cart_item = { ..., pending_quantity: 3, pending_unit: "piece" }
  |   Confirm LLM call (#2b): "Should I add 3 pieces of Avocado? (yes/no)"
  +------------------------------------------------------------------------
  --> return early, session saved with pending_quantity=3

User: "yes"
  --> intent: confirm_yes
  --> Stage 2: tools=[add_to_cart, general_reply]
               AWAITING CONFIRMATION block injected
               LLM calls add_to_cart(product_id="456", quantity=3, unit="piece")
  --> Interception guard bypassed (pending_quantity is set)
  --> _add_to_cart() executes --> cart updated
  --> session.pending_cart_item cleared
  --> Stage 3: "Added 3 pieces of Avocado to your cart! 🛒"
```

---

## Multi-Product Selection Flow

```
User: "add 3rd and 5th"
  --> intent: product_select
  --> Stage 2: LLM may return 2 select_product calls in one response

[Queue building — 3 sources tried in order]
  Source 1: extra select_product calls returned by LLM
  Source 2: regex-extract ordinal numbers from user_input --> match sequence_numbers
  Source 3: fuzzy name match for comma-separated product names

Result:
  session.pending_cart_item  = { product_id: "3rd-id", name: "Item3" }
  session.pending_product_queue = [{ product_id: "5th-id", name: "Item5" }]

Stage 3: "I'll add Item3 and Item5 one by one! How much of Item3?"

User: "1 kg"
  --> add_to_cart intercepted --> "Should I add 1 kg of Item3? (yes/no)"

User: "yes"
  --> add_to_cart executes
  --> queue.pop(0) --> pending_cart_item promoted to Item5
  --> pending_product_queue = []
  --> Stage 3: "Added Item3! Last one — how much of Item5?"

User: "500g" --> confirm --> User: "yes"
  --> add_to_cart executes
  --> queue empty --> pending_product_queue cleared
  --> Stage 3: "All done! Both items added to your cart. 🛒"
```

---

## Speech Input Flow

```
User holds mic button --> browser records audio --> base64-encodes it

POST /chat { input_type: "speech", audio_base64: "...", audio_format: "webm" }
        |
        v
SpeechService.process_base64_audio()
        |
        +-- Sarvam STT API  --> transcribed_text  (original language, e.g. Gujarati)
        +-- detected_language  (e.g. "gu")
        +-- english_text  (translated to English)
        |
        v
ChatService.process_message(
    user_input   = english_text,        <-- LLM processes English
    user_language= "gu",                <-- Stage 2 prompt instructs: respond in Gujarati
    original_text= transcribed_text     <-- stored in session history for reference
)
        |
        v
LLM reply is written in Gujarati (language instruction in "base" prompt section)
```

---

## LLM Calls Per Turn Summary

| User action | Stage 1 (router) | Stage 2 (tool) | Stage 3 (reply) | Total |
|---|---|---|---|---|
| Greeting / chit-chat | router | general_reply | ❌ | **2** |
| Product search | router | smart_search | followup | **3** (+MCP calls) |
| Select product | router | select_product | followup | **3** |
| Quantity given (first time) | router | add_to_cart (intercepted) | confirm | **3** |
| "Yes" confirmation | router | add_to_cart (executes) | followup | **3** |
| "No" / cancel | router | general_reply | ❌ | **2** |
| View cart | router | view_cart | followup | **3** |
| Remove from cart | router | remove_from_cart | followup | **3** |

> All calls use the same OPENROUTER_MODEL env var.
> MCP server (mcp_server.py) makes additional LLM calls internally for category routing — not counted here.

---

## File Map

```
slyce-chatbot/
|
+-- frontend/                        Next.js app (port 3000)
|   +-- src/
|       +-- app/
|       |   +-- page.js              Landing page
|       |   +-- layout.js            Root layout with ChatProvider
|       |   +-- globals.css
|       +-- components/
|       |   +-- ChatWidget.js        Chat UI, mic button, sends API calls
|       |   +-- ChatMessage.js       Renders message + product cards
|       |   +-- CartSummary.js       Cart badge / drawer
|       +-- context/
|       |   +-- ChatContext.js       Global state (React context + useReducer)
|       +-- hooks/
|           +-- useSpeechRecognition.js
|
+-- MCP/
    +-- api_server.py                FastAPI — :8001 — frontend-facing gateway
    +-- mcp_server.py                FastAPI — :8000 — internal tool server
    +-- chatbot.py                   Legacy CLI entry point
    +-- category_router.py           LLM-based query-to-category routing
    +-- build_enhanced_index.py      Builds per-category FAISS indices
    +-- build_embeddings.py          Embedding helper
    +-- token_logger.py              Logs every LLM call with token counts
    |
    +-- data/
    |   +-- products_meta.json       product_id --> { original_name, clean_name, category, units }
    |   +-- products_index.faiss     Global FAISS index (all products)
    |   +-- category_indices/        22 per-category FAISS files
    |       +-- Vegetables.faiss
    |       +-- Exotic_Fruits.faiss
    |       +-- Dairy_Products.faiss
    |       +-- ... (19 more)
    |
    +-- models/
    |   +-- schemas.py               Pydantic request/response models
    |
    +-- services/
        +-- chat_service.py          CORE: 3-stage LLM pipeline, tool registry, cart flow
        +-- session_manager.py       In-memory session + cart storage (UUID, 60-min TTL)
        +-- speech_service.py        Sarvam AI wrapper (STT + translate + lang detect)
```
