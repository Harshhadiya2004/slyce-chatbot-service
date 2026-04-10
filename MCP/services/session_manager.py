"""
session_manager.py
==================
Session state management for multi-user chatbot sessions.
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
import uuid


@dataclass
class SessionState:
    """Holds all state for a single chat session."""
    session_id: str
    created_at: datetime
    last_activity: datetime
    chat_history: List[Dict[str, str]] = field(default_factory=list)
    last_search_results: List[dict] = field(default_factory=list)
    pending_cart_item: Optional[dict] = None
    pending_product_queue: List[dict] = field(default_factory=list)  # Queue for multi-select
    cart: Dict[str, dict] = field(default_factory=dict)

    def is_expired(self, timeout: timedelta) -> bool:
        """Check if session has expired."""
        return datetime.utcnow() - self.last_activity > timeout


class SessionManager:
    """
    Manages session lifecycle and state.

    Features:
    - UUID-based session IDs
    - In-memory storage with timeout cleanup
    - Per-session cart storage
    - Chat history management (last 20 messages)
    """

    def __init__(self, session_timeout_minutes: int = 60):
        self._sessions: Dict[str, SessionState] = {}
        self._timeout = timedelta(minutes=session_timeout_minutes)

    def create_session(self) -> SessionState:
        """Create a new session with a UUID."""
        session_id = str(uuid.uuid4())
        now = datetime.utcnow()
        session = SessionState(
            session_id=session_id,
            created_at=now,
            last_activity=now
        )
        self._sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> Optional[SessionState]:
        """Get a session by ID, returns None if not found or expired."""
        session = self._sessions.get(session_id)
        if session is None:
            return None
        if session.is_expired(self._timeout):
            del self._sessions[session_id]
            return None
        return session

    def get_or_create(self, session_id: Optional[str] = None) -> SessionState:
        """Get existing session or create new one."""
        if session_id:
            session = self.get_session(session_id)
            if session:
                session.last_activity = datetime.utcnow()
                return session
        return self.create_session()

    def delete_session(self, session_id: str) -> bool:
        """Delete a session. Returns True if existed, False otherwise."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            return True
        return False

    def cleanup_expired(self) -> int:
        """Remove all expired sessions. Returns count of removed sessions."""
        now = datetime.utcnow()
        expired_ids = [
            sid for sid, sess in self._sessions.items()
            if sess.is_expired(self._timeout)
        ]
        for sid in expired_ids:
            del self._sessions[sid]
        return len(expired_ids)

    def active_session_count(self) -> int:
        """Return number of active sessions."""
        return len(self._sessions)

    def add_to_cart(self, session_id: str, product_id: str, product_info: dict) -> bool:
        """Add item to session's cart."""
        session = self.get_session(session_id)
        if not session:
            return False
        session.cart[product_id] = product_info
        return True

    def remove_from_cart(self, session_id: str, product_id: str) -> bool:
        """Remove item from session's cart."""
        session = self.get_session(session_id)
        if not session or product_id not in session.cart:
            return False
        del session.cart[product_id]
        return True

    def get_cart(self, session_id: str) -> Dict[str, dict]:
        """Get cart contents for a session."""
        session = self.get_session(session_id)
        if not session:
            return {}
        return session.cart.copy()

    def add_message(self, session_id: str, role: str, content: str) -> bool:
        """Add a message to session history."""
        session = self.get_session(session_id)
        if not session:
            return False
        session.chat_history.append({"role": role, "content": content})
        # Keep only last 20 messages
        if len(session.chat_history) > 20:
            session.chat_history = session.chat_history[-20:]
        return True

    def update_search_results(self, session_id: str, results: List[dict]) -> bool:
        """Update last search results for a session."""
        session = self.get_session(session_id)
        if not session:
            return False
        session.last_search_results = results
        session.pending_cart_item = None  # New search resets pending item
        return True

    def set_pending_cart_item(self, session_id: str, item: Optional[dict]) -> bool:
        """Set pending cart item (product awaiting quantity)."""
        session = self.get_session(session_id)
        if not session:
            return False
        session.pending_cart_item = item
        return True

    def clear_pending_cart_item(self, session_id: str) -> bool:
        """Clear pending cart item."""
        return self.set_pending_cart_item(session_id, None)

    def set_pending_queue(self, session_id: str, queue: List[dict]) -> bool:
        """Set the multi-select product queue."""
        session = self.get_session(session_id)
        if not session:
            return False
        session.pending_product_queue = queue
        return True

    def pop_pending_queue(self, session_id: str) -> Optional[dict]:
        """Pop the next product from the queue. Returns None if empty."""
        session = self.get_session(session_id)
        if not session or not session.pending_product_queue:
            return None
        return session.pending_product_queue.pop(0)
