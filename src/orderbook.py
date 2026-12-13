import heapq
import itertools
from dataclasses import dataclass

@dataclass
class Order:
    order_id: int
    side: str        # "buy" or "sell"
    price: float
    quantity: int
    timestamp: int

@dataclass
class Trade:
    buy_id: int
    sell_id: int
    price: float
    quantity: int

class OrderBook:
    def __init__(self):
        self.bids = []                 # max-heap via (-price, seq, order)
        self.asks = []                 # min-heap via (price, seq, order)
        self.seq = itertools.count()   # arrival counter for time priority
        self.trades = []

    def add_order(self, order: Order):
        if order.side == "buy":
            # match against the cheapest sellers first
            while order.quantity > 0 and self.asks:
                best_price, _, resting = self.asks[0]
                if best_price > order.price:
                    break              # seller too expensive, stop
                qty = min(order.quantity, resting.quantity)
                self.trades.append(
                    Trade(order.order_id, resting.order_id, best_price, qty)
                )
                order.quantity -= qty
                resting.quantity -= qty
                if resting.quantity == 0:
                    heapq.heappop(self.asks)
            # leftover waits in the book
            if order.quantity > 0:
                heapq.heappush(self.bids, (-order.price, next(self.seq), order))

        else:  # sell
            # match against the highest buyers first
            while order.quantity > 0 and self.bids:
                neg_price, _, resting = self.bids[0]
                best_price = -neg_price
                if best_price < order.price:
                    break              # buyer offers too little, stop
                qty = min(order.quantity, resting.quantity)
                self.trades.append(
                    Trade(resting.order_id, order.order_id, best_price, qty)
                )
                order.quantity -= qty
                resting.quantity -= qty
                if resting.quantity == 0:
                    heapq.heappop(self.bids)
            if order.quantity > 0:
                heapq.heappush(self.asks, (order.price, next(self.seq), order))

    def cancel_order(self, order_id: int):
        for heap in (self.bids, self.asks):
            for i, item in enumerate(heap):
                if item[2].order_id == order_id:
                    heap.pop(i)
                    heapq.heapify(heap)
                    return True
        return False

    def best_bid(self):
        return -self.bids[0][0] if self.bids else None

    def best_ask(self):
        return self.asks[0][0] if self.asks else None