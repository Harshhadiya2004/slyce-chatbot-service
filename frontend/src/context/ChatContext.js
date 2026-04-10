'use client';

import { createContext, useContext, useReducer, useCallback, useRef } from 'react';

const ChatContext = createContext(null);

const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8001';

const initialState = {
  isOpen: false,
  sessionId: null,
  messages: [],
  cart: { total_items: 0, items: [] },
  isLoading: false,
  error: null,
};

function chatReducer(state, action) {
  switch (action.type) {
    case 'TOGGLE_CHAT':
      return { ...state, isOpen: !state.isOpen };

    case 'OPEN_CHAT':
      return { ...state, isOpen: true };

    case 'CLOSE_CHAT':
      return { ...state, isOpen: false };

    case 'SET_SESSION':
      return { ...state, sessionId: action.payload };

    case 'ADD_MESSAGE':
      return {
        ...state,
        messages: [...state.messages, action.payload],
      };

    case 'SET_LOADING':
      return { ...state, isLoading: action.payload };

    case 'SET_ERROR':
      return { ...state, error: action.payload, isLoading: false };

    case 'UPDATE_CART':
      return { ...state, cart: action.payload };

    case 'CLEAR_CHAT':
      return {
        ...state,
        messages: [],
        sessionId: null,
        cart: { total_items: 0, items: [] },
      };

    default:
      return state;
  }
}

export function ChatProvider({ children }) {
  const [state, dispatch] = useReducer(chatReducer, initialState);

  // Use ref to avoid stale closure issues with sessionId
  const sessionIdRef = useRef(null);

  const sendMessage = useCallback(async (message, inputType = 'text') => {
    // Add user message immediately
    const userMessage = {
      id: Date.now(),
      type: 'user',
      content: message,
      timestamp: new Date().toISOString(),
    };
    dispatch({ type: 'ADD_MESSAGE', payload: userMessage });
    dispatch({ type: 'SET_LOADING', payload: true });

    try {
      // Use ref to get the current sessionId (avoids stale closure)
      const currentSessionId = sessionIdRef.current;

      console.log('[ChatContext] Sending message with sessionId:', currentSessionId);

      const response = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: currentSessionId,
          message,
          input_type: inputType,
        }),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();

      console.log('[ChatContext] Response received:', {
        sessionId: data.session_id,
        cartSummary: data.cart_summary
      });

      // Update session ID if new (and update ref)
      if (!currentSessionId) {
        sessionIdRef.current = data.session_id;
        dispatch({ type: 'SET_SESSION', payload: data.session_id });
      }

      // Add bot message
      const botMessage = {
        id: Date.now() + 1,
        type: 'bot',
        content: data.reply,
        timestamp: new Date().toISOString(),
        toolCalls: data.tool_calls,
        structured: data.structured, // Structured product data for cards
      };
      dispatch({ type: 'ADD_MESSAGE', payload: botMessage });

      // Update cart
      if (data.cart_summary) {
        console.log('[ChatContext] Updating cart:', data.cart_summary);
        dispatch({ type: 'UPDATE_CART', payload: data.cart_summary });
      }

      dispatch({ type: 'SET_LOADING', payload: false });
    } catch (error) {
      console.error('Chat error:', error);
      dispatch({ type: 'SET_ERROR', payload: error.message });

      // Add error message
      const errorMessage = {
        id: Date.now() + 1,
        type: 'bot',
        content: 'Sorry, I had trouble connecting. Please try again.',
        timestamp: new Date().toISOString(),
        isError: true,
      };
      dispatch({ type: 'ADD_MESSAGE', payload: errorMessage });
    }
  }, []);

  const sendSpeechMessage = useCallback(async (audioBase64, format = 'audio/webm') => {
    dispatch({ type: 'SET_LOADING', payload: true });

    try {
      // Use ref to get the current sessionId (avoids stale closure)
      const currentSessionId = sessionIdRef.current;

      console.log('[ChatContext] Sending speech with sessionId:', currentSessionId);

      const response = await fetch(`${API_BASE}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: currentSessionId,
          audio_base64: audioBase64,
          audio_format: format,
          input_type: 'speech',
        }),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();

      console.log('[ChatContext] Speech response received:', {
        sessionId: data.session_id,
        cartSummary: data.cart_summary
      });

      // Update session ID if new (and update ref)
      if (!currentSessionId) {
        sessionIdRef.current = data.session_id;
        dispatch({ type: 'SET_SESSION', payload: data.session_id });
      }

      // Add user message (transcribed)
      const userMessage = {
        id: Date.now(),
        type: 'user',
        content: data.metadata?.original_text || '🎤 Voice message',
        timestamp: new Date().toISOString(),
        isVoice: true,
      };
      dispatch({ type: 'ADD_MESSAGE', payload: userMessage });

      // Add bot message
      const botMessage = {
        id: Date.now() + 1,
        type: 'bot',
        content: data.reply,
        timestamp: new Date().toISOString(),
        toolCalls: data.tool_calls,
        structured: data.structured, // Structured product data for cards
      };
      dispatch({ type: 'ADD_MESSAGE', payload: botMessage });

      // Update cart
      if (data.cart_summary) {
        console.log('[ChatContext] Updating cart from speech:', data.cart_summary);
        dispatch({ type: 'UPDATE_CART', payload: data.cart_summary });
      }

      dispatch({ type: 'SET_LOADING', payload: false });
    } catch (error) {
      console.error('Speech chat error:', error);
      dispatch({ type: 'SET_ERROR', payload: error.message });
    }
  }, []);

  const toggleChat = useCallback(() => {
    dispatch({ type: 'TOGGLE_CHAT' });
  }, []);

  const openChat = useCallback(() => {
    dispatch({ type: 'OPEN_CHAT' });
  }, []);

  const closeChat = useCallback(() => {
    dispatch({ type: 'CLOSE_CHAT' });
  }, []);

  const clearChat = useCallback(() => {
    // Clear the session ref as well
    sessionIdRef.current = null;
    dispatch({ type: 'CLEAR_CHAT' });
  }, []);

  // Direct add to cart from product card — calls dedicated endpoint, bypasses LLM
  // Guarantees the correct product is added (no LLM misidentification)
  const addToCart = useCallback(async (productId, unit, productName) => {
    const currentSessionId = sessionIdRef.current;

    if (!currentSessionId) {
      // No session yet — fall back to chat message
      const message = `Add ${unit} of ${productName} to cart`;
      await sendMessage(message);
      return;
    }

    dispatch({ type: 'SET_LOADING', payload: true });
    try {
      const response = await fetch(`${API_BASE}/cart/add`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_id: currentSessionId,
          product_id: String(productId),
          unit,
          quantity: 1,
        }),
      });

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
      }

      const data = await response.json();
      console.log('[CartDirect] Add response:', data);

      if (data.success) {
        // Add a confirmation bot message
        const confirmMsg = {
          id: Date.now(),
          type: 'bot',
          content: data.message,
          timestamp: new Date().toISOString(),
          structured: {
            type: 'cart_update',
            direct_add: true,
            added_item: {
              original_name: data.original_name,
              quantity: data.quantity,
              unit: data.unit,
            },
          },
        };
        dispatch({ type: 'ADD_MESSAGE', payload: confirmMsg });

        // Update cart display
        if (data.cart_summary) {
          dispatch({ type: 'UPDATE_CART', payload: data.cart_summary });
        }
      }
    } catch (error) {
      console.error('Direct cart add error:', error);
      // Graceful fallback to chat message
      const message = `Add ${unit} of ${productName} to cart`;
      await sendMessage(message);
    } finally {
      dispatch({ type: 'SET_LOADING', payload: false });
    }
  }, [sendMessage]);

  const value = {
    ...state,
    sendMessage,
    sendSpeechMessage,
    toggleChat,
    openChat,
    closeChat,
    clearChat,
    addToCart,
  };

  return <ChatContext.Provider value={value}>{children}</ChatContext.Provider>;
}

export function useChat() {
  const context = useContext(ChatContext);
  if (!context) {
    throw new Error('useChat must be used within a ChatProvider');
  }
  return context;
}
