'use client';

import { useChat } from '../context/ChatContext';

export default function ChatMessage({ message }) {
  const isUser = message.type === 'user';
  const isBot = message.type === 'bot';
  const isError = message.isError;
  const { addToCart } = useChat();

  // Format timestamp
  const time = new Date(message.timestamp).toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  });

  // Handle Add to Cart click — pass product_id for direct endpoint call
  const handleAddToCart = (productId, productName, unit) => {
    addToCart(productId, unit, productName);
  };

  // Keep sections grouped by category
  const sections = message.structured?.sections || [];

  // Check if we have structured products to show
  const hasStructuredProducts = message.structured?.type === 'search_results' && sections.length > 0;

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div
        className={`
          max-w-[85%] px-4 py-2.5 rounded-2xl
          ${isUser
            ? 'bg-gradient-to-r from-green-500 to-emerald-600 text-white rounded-br-md'
            : isError
              ? 'bg-red-50 text-red-700 border border-red-200 rounded-bl-md'
              : 'bg-white text-gray-800 shadow-sm rounded-bl-md'
          }
        `}
      >
        {/* Voice indicator */}
        {message.isVoice && (
          <div className="flex items-center gap-1.5 text-xs opacity-80 mb-1">
            <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor">
              <path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"></path>
              <path d="M19 10v2a7 7 0 0 1-14 0v-2"></path>
            </svg>
            <span>Voice</span>
          </div>
        )}

        {/* Message content */}
        <p className="text-sm leading-relaxed whitespace-pre-wrap text-gray-900">{message.content}</p>

        {/* Direct Add Confirmation - when user clicked + button */}
        {message.structured?.direct_add && message.structured?.added_item && (
          <div className="mt-3 bg-green-50 border border-green-200 rounded-lg p-3 flex items-center gap-2">
            <span className="text-green-600 text-sm">✅</span>
            <div>
              <p className="font-medium text-green-800">
                Added {message.structured.added_item.quantity} {message.structured.added_item.unit} of {message.structured.added_item.original_name || message.structured.added_item.name}
              </p>
              <p className="text-xs text-green-600">to your cart!</p>
            </div>
          </div>
        )}

        {/* Structured Product Cards — grouped by category */}
        {hasStructuredProducts && (
          <div className="mt-3 space-y-3">
            {sections.map((section, sIdx) => (
              <div key={sIdx}>
                {/* Category header */}
                <div className="flex items-center gap-2 mb-1.5">
                  <span className="text-[11px] font-semibold text-green-700 uppercase tracking-wide">
                    {section.category}
                  </span>
                  <div className="flex-1 h-px bg-green-100" />
                </div>

                {/* Products under this category */}
                <div className="space-y-1.5">
                  {section.products.map((product, idx) => (
                    <div
                      key={idx}
                      className="bg-gray-50 rounded-xl p-3 border border-gray-100"
                    >
                      <div className="flex items-start gap-2">
                        {product.sequence_number != null && (
                          <span className="flex-shrink-0 w-5 h-5 rounded-full bg-green-100 text-green-700 text-[10px] font-bold flex items-center justify-center mt-0.5">
                            {product.sequence_number}
                          </span>
                        )}
                        <p className="font-medium text-sm text-gray-800">{product.name}</p>
                      </div>

                      {/* Unit buttons */}
                      {product.units?.length > 0 && (
                        <div className="mt-2 flex flex-wrap gap-1.5 pl-7">
                          {product.units.map((unit, unitIdx) => (
                            <button
                              key={unitIdx}
                              onClick={() => handleAddToCart(product.product_id, product.name, unit)}
                              className="px-3 py-1.5 text-xs font-medium bg-green-500 text-white rounded-full hover:bg-green-600 active:scale-95 transition-all"
                            >
                              + {unit}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Tool calls indicator */}
        {message.toolCalls && message.toolCalls.length > 0 && (
          <div className="mt-2 pt-2 border-t border-gray-100 space-y-1">
            {message.toolCalls.map((tc, i) => (
              <div key={i} className="flex items-center gap-1.5 text-xs text-gray-500">
                <span className={`w-2 h-2 rounded-full ${tc.success ? 'bg-green-400' : 'bg-red-400'}`}></span>
                <span className="font-mono">{tc.tool.replace(/_/g, ' ')}</span>
              </div>
            ))}
          </div>
        )}

        {/* Timestamp */}
        <p className={`text-[10px] mt-1.5 ${isUser ? 'text-white/60' : 'text-gray-400'} text-right`}>
          {time}
        </p>
      </div>
    </div>
  );
}
