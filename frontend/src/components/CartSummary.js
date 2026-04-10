'use client';

export default function CartSummary({ cart, onClose }) {
  if (!cart || cart.items.length === 0) {
    return (
      <div className="bg-green-50 p-4 border-b border-green-100">
        <div className="flex items-center justify-between">
          <span className="text-green-700 font-medium">Your cart is empty</span>
          <button
            onClick={onClose}
            className="text-green-600 hover:text-green-800 text-sm"
          >
            Close
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="bg-green-50 p-3 border-b border-green-100 max-h-48 overflow-y-auto">
      <div className="flex items-center justify-between mb-2">
        <span className="text-green-700 font-medium text-sm">
          Cart ({cart.total_items} {cart.total_items === 1 ? 'item' : 'items'})
        </span>
        <button
          onClick={onClose}
          className="text-green-600 hover:text-green-800 text-xs"
        >
          Hide
        </button>
      </div>

      <div className="space-y-2">
        {cart.items.map((item) => (
          <div
            key={item.product_id}
            className="flex items-center justify-between bg-white p-2 rounded-lg"
          >
            <div className="flex-1 min-w-0">
              <p className="text-sm text-gray-800 truncate">{item.name}</p>
            </div>
            <div className="flex items-center gap-2 ml-2">
              <span className="text-sm font-medium text-green-700 whitespace-nowrap">
                {item.quantity} {item.unit}
              </span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
