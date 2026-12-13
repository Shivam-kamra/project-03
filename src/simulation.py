import random
import matplotlib.pyplot as plt
from src.orderbook import Order, OrderBook


def run_simulation(steps=3000, start_price=100.0, seed=42):
    random.seed(seed)
    book = OrderBook()
    order_id = 0
    mid = start_price
    mids, spreads = [], []

    # seed the book so it is never empty at the start
    for k in range(1, 11):
        order_id += 1
        book.add_order(Order(order_id, "buy", round(start_price - 0.1 * k, 2), 10, order_id))
        order_id += 1
        book.add_order(Order(order_id, "sell", round(start_price + 0.1 * k, 2), 10, order_id))

    for step in range(steps):
        order_id += 1
        side = random.choice(["buy", "sell"])
        price = round(mid + random.gauss(0, 0.5), 2)   # random price near the market
        qty = random.randint(1, 10)
        book.add_order(Order(order_id, side, price, qty, order_id))

        bid, ask = book.best_bid(), book.best_ask()
        if bid is not None and ask is not None:
            assert bid < ask, "book is crossed - matching bug"
            mid = (bid + ask) / 2
            spreads.append(ask - bid)
        else:
            spreads.append(spreads[-1] if spreads else 0.0)
        mids.append(mid)

    return book, mids, spreads


def plot_results(mids, spreads):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax1.plot(mids)
    ax1.set_title("Mid-price")
    ax1.set_ylabel("Price")
    ax2.plot(spreads, color="orange")
    ax2.set_title("Bid-ask spread")
    ax2.set_ylabel("Spread")
    ax2.set_xlabel("Step")
    plt.tight_layout()
    plt.savefig("data/simulation.png")
    plt.show()


if __name__ == "__main__":
    book, mids, spreads = run_simulation()
    print("Trades executed:", len(book.trades))
    print("Final mid-price:", round(mids[-1], 2))
    print("Average spread:", round(sum(spreads) / len(spreads), 3))
    plot_results(mids, spreads)