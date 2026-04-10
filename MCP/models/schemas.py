"""
schemas.py
==========
Pydantic models for API request/response validation.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Literal, TYPE_CHECKING
from datetime import datetime


# ── Request Models ─────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Request for /chat endpoint - supports text or speech input."""
    session_id: Optional[str] = Field(None, description="Session ID for conversation continuity")
    message: Optional[str] = Field(None, description="Text message (required if input_type is 'text')")
    input_type: Literal["text", "speech"] = Field("text", description="Input type: text or speech")
    audio_base64: Optional[str] = Field(None, description="Base64-encoded audio (required if input_type is 'speech')")
    audio_format: Optional[str] = Field("ogg", description="Audio format: ogg, wav, mp3, etc.")


class CartAddRequest(BaseModel):
    """Request for direct /cart/add endpoint (from product card button click)."""
    session_id: str = Field(..., description="Active session ID")
    product_id: str = Field(..., description="Exact product_id from search results")
    unit: str = Field(..., description="Unit string exactly as shown on card, e.g. '500g', '1Kg', 'Piece'")
    quantity: float = Field(1.0, description="Quantity to add (default 1)")


# ── Response Models ────────────────────────────────────────────────────────────

class ToolCallResult(BaseModel):
    """Result of a tool call (search_products, add_to_cart, etc.)."""
    tool: str = Field(..., description="Tool name that was called")
    success: bool = Field(True, description="Whether the tool call succeeded")
    details: Optional[dict] = Field(None, description="Additional details about the tool call")


class CartItem(BaseModel):
    """Single item in the cart."""
    product_id: str
    name: str
    quantity: float
    unit: str


class CartSummary(BaseModel):
    """Summary of cart contents."""
    total_items: int = 0
    items: List[CartItem] = []


class CartAddResponse(BaseModel):
    """Response from direct /cart/add endpoint."""
    success: bool
    message: str
    product_id: str = ""
    original_name: str = ""
    quantity: float = 1.0
    unit: str = ""
    cart_summary: Optional["CartSummary"] = None


# ── Structured Response Models for Frontend ─────────────────────────────────────

class ProductCard(BaseModel):
    """Single product for display in frontend cards."""
    product_id: str = Field(..., description="Unique product identifier")
    name: str = Field(..., description="Clean product name")
    category: str = Field(..., description="Product category")
    units: List[str] = Field(default_factory=list, description="Available units ['200g', '400g', '1Kg']")


class ProductSection(BaseModel):
    """Grouped products by category."""
    category: str = Field(..., description="Category name")
    products: List[ProductCard] = Field(default_factory=list, description="Products in this category")


class StructuredData(BaseModel):
    """Structured response data for frontend rendering."""
    type: Literal["search_results", "cart_update", "confirmation", "greeting"] = Field(
        ..., description="Response type for frontend routing"
    )
    sections: List[ProductSection] = Field(
        default_factory=list,
        description="Grouped products by category"
    )
    is_fallback: bool = Field(
        default=False,
        description="True if showing alternatives (e.g., fruits for juice request)"
    )
    fallback_reason: Optional[str] = Field(
        None,
        description="Why alternatives are shown"
    )
    direct_add: bool = Field(
        default=False,
        description="True when user clicked direct add button (+ 250g)"
    )
    added_item: Optional[dict] = Field(
        None,
        description="The item that was added to cart (when direct_add=True)"
    )


class ChatMetadata(BaseModel):
    """Metadata about the chat processing."""
    input_type: str = "text"
    detected_language: Optional[str] = None
    response_language: Optional[str] = None  # Language of the response
    original_text: Optional[str] = None
    processing_time_ms: int = 0


class ChatResponse(BaseModel):
    """Response from /chat endpoint."""
    session_id: str
    reply: str
    structured: Optional[StructuredData] = Field(
        None,
        description="Structured data for frontend product cards"
    )
    tool_calls: List[ToolCallResult] = []
    cart_summary: CartSummary = CartSummary()
    metadata: ChatMetadata = ChatMetadata()


class SessionResponse(BaseModel):
    """Response from /sessions endpoint."""
    session_id: str
    created_at: datetime
    expires_at: Optional[datetime] = None
    message_count: int = 0


class SessionDetailResponse(BaseModel):
    """Detailed session info including history."""
    session_id: str
    created_at: datetime
    message_count: int
    history: List[dict] = []


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    mcp_server: str
    products_indexed: int = 0
    active_sessions: int = 0


# ── Internal Data Models ───────────────────────────────────────────────────────

class ChatResult(BaseModel):
    """Internal result from ChatService.process_message()."""
    reply: str
    structured: Optional[StructuredData] = None
    tool_calls: List[dict] = []
    search_results: List[dict] = []
    pending_cart_item: Optional[dict] = None
    cart_changed: bool = False
    cart_update: Optional[dict] = None
    detected_language: Optional[str] = None
    original_text: Optional[str] = None
