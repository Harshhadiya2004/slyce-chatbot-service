"""
api_server.py
=============
Slyce Unified API Server - Frontend-facing backend

Accepts text and speech input, orchestrates MCP tools,
manages sessions, returns structured responses.

Endpoints:
  POST /chat           - Main chat endpoint (text or speech)
  POST /chat/stream    - Streaming variant (SSE)
  POST /sessions       - Create new session
  GET  /sessions/{id}  - Get session details
  GET  /health         - Health check

Usage:
    # Terminal 1: MCP Tool Server
    python mcp_server.py

    # Terminal 2: API Server
    uvicorn api_server:app --port 8001 --reload
"""

import os
import time
import json
import asyncio
from datetime import datetime
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import uvicorn

from services.session_manager import SessionManager
from services.chat_service import ChatService
from services.speech_service import SpeechService
from models.schemas import (
    ChatRequest,
    ChatResponse,
    ChatMetadata,
    ToolCallResult,
    CartItem,
    CartSummary,
    StructuredData,
    SessionResponse,
    SessionDetailResponse,
    HealthResponse,
    CartAddRequest,
    CartAddResponse,
)

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# ── Configuration ──────────────────────────────────────────────────────────────
MCP_BASE_URL = os.getenv("MCP_BASE_URL", "http://localhost:8000")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SESSION_TIMEOUT_MINUTES = int(os.getenv("SESSION_TIMEOUT_MINUTES", "60"))

# ── Initialize Services ────────────────────────────────────────────────────────
session_manager = SessionManager(session_timeout_minutes=SESSION_TIMEOUT_MINUTES)
speech_service = SpeechService(api_key=SARVAM_API_KEY)
chat_service = ChatService(
    mcp_base_url=MCP_BASE_URL,
    speech_service=speech_service
)

# ── FastAPI App ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Slyce Chatbot API",
    description="Unified API for Slyce conversational shopping assistant",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Helper Functions ────────────────────────────────────────────────────────────
def build_cart_summary(session_id: str) -> CartSummary:
    """Build CartSummary from session cart."""
    cart = session_manager.get_cart(session_id)
    print(f"[API] Building cart summary for session {session_id}: {cart}")
    items = [
        CartItem(
            product_id=pid,
            name=info.get("original_name", info.get("name", "Unknown")),
            quantity=info.get("quantity", 0),
            unit=info.get("unit", "")
        )
        for pid, info in cart.items()
    ]
    result = CartSummary(total_items=len(items), items=items)
    print(f"[API] Cart summary result: {result}")
    return result


def build_tool_call_results(tool_calls: list) -> list:
    """Convert tool calls to response format."""
    return [
        ToolCallResult(
            tool=tc.get("tool", "unknown"),
            success=tc.get("success", True),
            details=tc.get("params")
        )
        for tc in tool_calls
    ]


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Slyce Chatbot API",
        "version": "1.0.0",
        "endpoints": {
            "chat": "POST /chat",
            "chat_stream": "POST /chat/stream",
            "sessions": "POST /sessions",
            "health": "GET /health"
        }
    }


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    """
    Main chatbot endpoint - accepts text or speech input.

    For text input:
    ```json
    {
        "session_id": "optional-uuid",
        "message": "I want bhindi",
        "input_type": "text"
    }
    ```

    For speech input (base64-encoded audio):
    ```json
    {
        "session_id": "optional-uuid",
        "audio_base64": "<base64-audio-data>",
        "audio_format": "ogg",
        "input_type": "speech"
    }
    ```
    """
    start_time = time.time()

    # Get or create session
    session = session_manager.get_or_create(request.session_id)

    # Process speech input if provided
    transcribed_text = None
    detected_lang = None
    user_message = request.message

    if request.input_type == "speech" and request.audio_base64:
        if not speech_service.is_available():
            raise HTTPException(
                status_code=503,
                detail="Speech service not configured. Set SARVAM_API_KEY."
            )

        try:
            print(f"[API] Processing speech input, format: {request.audio_format}, base64 length: {len(request.audio_base64)}")
            speech_result = speech_service.process_base64_audio(
                request.audio_base64,
                request.audio_format or "webm"
            )
            transcribed_text = speech_result["original_text"]
            detected_lang = speech_result["detected_language"]
            user_message = speech_result["english_text"]
            print(f"[API] Speech result: lang={detected_lang}, text={transcribed_text}, english={user_message}")
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=400, detail=f"Speech processing failed: {str(e)}")

    if not user_message:
        # If speech returned empty, provide a helpful message
        if request.input_type == "speech":
            user_message = "Hello"  # Default message for empty speech
        else:
            raise HTTPException(status_code=400, detail="Message is required for text input")

    # Detect language for text input
    if request.input_type == "text" and speech_service.is_available():
        try:
            detected_lang = speech_service.detect_text_language(user_message)
            print(f"[API] Text language detected: {detected_lang}")
        except Exception as e:
            print(f"[API] Language detection failed: {e}")
            detected_lang = "en"

    # Determine user's language (default to English)
    user_language = detected_lang or "en"

    # Translate non-English text to English for LLM processing
    english_input = user_message
    if user_language != "en" and transcribed_text is None:
        transcribed_text = user_message  # Save original for reference
        try:
            english_input = speech_service.translate_text(user_message, user_language, "en")
            print(f"[API] Translated: '{user_message}' → '{english_input}'")
        except Exception as e:
            print(f"[API] Translation failed: {e}, using original text")
            english_input = user_message

    # Process through chat service (use translated text for LLM, original language for response)
    try:
        result = chat_service.process_message(
            user_input=english_input,
            chat_history=session.chat_history,
            last_search_results=session.last_search_results,
            pending_cart_item=session.pending_cart_item,
            cart=session.cart,
            user_language=user_language,
            original_text=transcribed_text,
            pending_product_queue=session.pending_product_queue
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Chat processing failed: {str(e)}")

    # Update session state
    session_manager.add_message(session.session_id, "user", user_message)
    session_manager.add_message(session.session_id, "assistant", result.reply)

    if result.search_results:
        session_manager.update_search_results(session.session_id, result.search_results)

    if result.pending_cart_item:
        session_manager.set_pending_cart_item(session.session_id, result.pending_cart_item)
    elif result.cart_changed or result.clear_pending_item:
        session_manager.clear_pending_cart_item(session.session_id)

    # Save / update the multi-select product queue
    if result.pending_product_queue is not None:
        session_manager.set_pending_queue(session.session_id, result.pending_product_queue)
    elif result.cart_changed and not result.pending_cart_item:
        # Cart was updated and nothing queued → clear queue too
        session_manager.set_pending_queue(session.session_id, [])

    # Handle cart updates (add/remove)
    if result.cart_update:
        if result.cart_update["action"] == "add":
            item = result.cart_update["item"]
            session_manager.add_to_cart(
                session.session_id,
                item["product_id"],
                {
                    "original_name": item["original_name"],
                    "clean_name": item.get("clean_name", ""),
                    "quantity": item["quantity"],
                    "unit": item["unit"]
                }
            )
        elif result.cart_update["action"] == "remove":
            session_manager.remove_from_cart(
                session.session_id,
                result.cart_update["product_id"]
            )

    # Build response
    processing_time = int((time.time() - start_time) * 1000)

    # Convert structured dict to StructuredData model if present
    structured_data = None
    if result.structured:
        try:
            structured_data = StructuredData(**result.structured)
        except Exception as e:
            print(f"[API] Warning: Failed to build StructuredData: {e}")

    return ChatResponse(
        session_id=session.session_id,
        reply=result.reply,
        structured=structured_data,
        tool_calls=build_tool_call_results(result.tool_calls),
        cart_summary=build_cart_summary(session.session_id),
        metadata=ChatMetadata(
            input_type=request.input_type,
            detected_language=detected_lang,
            response_language=user_language,
            original_text=transcribed_text,
            processing_time_ms=processing_time
        )
    )


@app.post("/chat/stream", tags=["Chat"])
async def chat_stream(request: ChatRequest):
    """
    Streaming chat endpoint using Server-Sent Events (SSE).

    Returns tokens as they're generated for better UX with LLM latency.

    Event types:
    - `thinking`: Processing started
    - `tool_call`: Tool is being called
    - `token`: Text token generated
    - `done`: Complete response
    """
    start_time = time.time()

    # Get or create session
    session = session_manager.get_or_create(request.session_id)

    # Process speech input if provided
    transcribed_text = None
    detected_lang = None
    user_message = request.message

    if request.input_type == "speech" and request.audio_base64:
        if not speech_service.is_available():
            raise HTTPException(
                status_code=503,
                detail="Speech service not configured"
            )
        try:
            speech_result = speech_service.process_base64_audio(
                request.audio_base64,
                request.audio_format or "ogg"
            )
            transcribed_text = speech_result["original_text"]
            detected_lang = speech_result["detected_language"]
            user_message = speech_result["english_text"]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Speech processing failed: {str(e)}")

    if not user_message:
        raise HTTPException(status_code=400, detail="Message is required")

    async def generate():
        # Send thinking event
        yield f"event: thinking\ndata: {json.dumps({'status': 'Processing your request...'})}\n\n"

        # Process message
        try:
            result = chat_service.process_message(
                user_input=user_message,
                chat_history=session.chat_history,
                last_search_results=session.last_search_results,
                pending_cart_item=session.pending_cart_item,
                cart=session.cart
            )
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"
            return

        # Send tool call events
        for tc in result.tool_calls:
            yield f"event: tool_call\ndata: {json.dumps({'tool': tc['tool']})}\n\n"

        # Stream reply tokens
        words = result.reply.split()
        for i, word in enumerate(words):
            token = word if i == 0 else f" {word}"
            yield f"event: token\ndata: {json.dumps({'token': token})}\n\n"
            await asyncio.sleep(0.02)  # Small delay for effect

        # Update session state
        session_manager.add_message(session.session_id, "user", user_message)
        session_manager.add_message(session.session_id, "assistant", result.reply)

        if result.search_results:
            session_manager.update_search_results(session.session_id, result.search_results)

        if result.pending_cart_item:
            session_manager.set_pending_cart_item(session.session_id, result.pending_cart_item)
        elif result.cart_changed:
            session_manager.clear_pending_cart_item(session.session_id)

        # Handle cart updates (add/remove)
        if result.cart_update:
            if result.cart_update["action"] == "add":
                item = result.cart_update["item"]
                session_manager.add_to_cart(
                    session.session_id,
                    item["product_id"],
                    {
                        "original_name": item["original_name"],
                        "clean_name": item.get("clean_name", ""),
                        "quantity": item["quantity"],
                        "unit": item["unit"]
                    }
                )
            elif result.cart_update["action"] == "remove":
                session_manager.remove_from_cart(
                    session.session_id,
                    result.cart_update["product_id"]
                )

        # Send done event
        processing_time = int((time.time() - start_time) * 1000)
        done_data = {
            "session_id": session.session_id,
            "cart_summary": {
                "total_items": len(session.cart),
                "items": [
                    {"product_id": pid, "name": info.get("original_name", "")}
                    for pid, info in session.cart.items()
                ]
            },
            "metadata": {
                "input_type": request.input_type,
                "detected_language": detected_lang,
                "processing_time_ms": processing_time
            }
        }
        yield f"event: done\ndata: {json.dumps(done_data)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


@app.post("/cart/add", response_model=CartAddResponse, tags=["Cart"])
async def direct_add_to_cart(request: CartAddRequest):
    """
    Direct cart add endpoint — bypasses LLM entirely.

    Called when user clicks a '+unit' button on a product card.
    Validates product_id against products_meta.json and adds directly
    to the session cart without going through the LLM.

    Example:
    ```json
    {
        "session_id": "<uuid>",
        "product_id": "42",
        "unit": "500g",
        "quantity": 1
    }
    ```
    """
    # Validate product_id against metadata
    meta = chat_service._chat_service_instance().get_product_meta() if hasattr(chat_service, '_chat_service_instance') else None

    # Load product meta directly from file
    import json
    from pathlib import Path
    meta_file = Path(__file__).parent / "data" / "products_meta.json"
    if not meta_file.exists():
        raise HTTPException(status_code=503, detail="Product metadata not available")

    with open(meta_file, encoding="utf-8") as f:
        product_meta = json.load(f)

    pid = str(request.product_id).strip()
    if pid not in product_meta:
        raise HTTPException(status_code=404, detail=f"Product ID '{pid}' not found")

    product_info = product_meta[pid]
    original_name = product_info.get("original_name") or product_info.get("original", "Unknown")

    # Get or create session
    session = session_manager.get_or_create(request.session_id)

    # Add directly to cart
    session_manager.add_to_cart(
        session.session_id,
        pid,
        {
            "original_name": original_name,
            "quantity": request.quantity,
            "unit": request.unit,
        }
    )

    print(f"[DirectCart] Added: {request.quantity} {request.unit} of {original_name} (pid={pid}) to session {session.session_id}")

    cart_summary = build_cart_summary(session.session_id)

    return CartAddResponse(
        success=True,
        message=f"Added {request.quantity} {request.unit} of {original_name} to your cart!",
        product_id=pid,
        original_name=original_name,
        quantity=request.quantity,
        unit=request.unit,
        cart_summary=cart_summary,
    )


@app.post("/sessions", response_model=SessionResponse, tags=["Sessions"])
async def create_session():
    """Create a new chat session."""
    session = session_manager.create_session()
    return SessionResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        message_count=0
    )


@app.get("/sessions/{session_id}", response_model=SessionDetailResponse, tags=["Sessions"])
async def get_session(session_id: str):
    """Get session details including conversation history."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found or expired")

    return SessionDetailResponse(
        session_id=session.session_id,
        created_at=session.created_at,
        message_count=len(session.chat_history),
        history=session.chat_history
    )


@app.delete("/sessions/{session_id}", tags=["Sessions"])
async def delete_session(session_id: str):
    """Delete a session."""
    if session_manager.delete_session(session_id):
        return {"success": True, "message": "Session deleted"}
    raise HTTPException(status_code=404, detail="Session not found")


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """
    Health check endpoint.

    Returns status of API server and MCP server connectivity.
    """
    mcp_health = chat_service.health_check()

    if "error" in mcp_health:
        mcp_status = f"disconnected: {mcp_health['error']}"
        products_indexed = 0
    else:
        mcp_status = "connected"
        products_indexed = mcp_health.get("products_indexed", 0)

    return HealthResponse(
        status="ok",
        mcp_server=mcp_status,
        products_indexed=products_indexed,
        active_sessions=session_manager.active_session_count()
    )


# ── Main Entry Point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Slyce Chatbot API Server  |  port 8001")
    print("=" * 55)
    print(f"  MCP Server: {MCP_BASE_URL}")
    print(f"  Speech Service: {'enabled' if speech_service.is_available() else 'disabled'}")
    print()

    uvicorn.run(app, host="0.0.0.0", port=8001)
