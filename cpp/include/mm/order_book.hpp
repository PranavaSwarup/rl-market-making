// Limit order book with price-time priority.
//
//   std::map            sorted price levels        (best price is always begin())
//   std::list           FIFO queue at each level   (first in, first filled)
//   std::unordered_map  order id -> its position   (this makes cancel O(1))
//
// Prices are integers counted in ticks, never floating-point money.
#pragma once
#include <cstdint>
#include <list>
#include <map>
#include <optional>
#include <unordered_map>
#include <vector>

namespace mm {

using Price = std::int64_t;
using Qty = std::int32_t;
using OrderId = std::uint64_t;

enum class Side : std::uint8_t { Buy, Sell };
enum class Owner : std::uint8_t { Background, Agent };

constexpr Side opposite(Side s) { return s == Side::Buy ? Side::Sell : Side::Buy; }

struct Order {
    OrderId id;
    Qty qty;
    Owner owner;
};

// One trade. It always happens at the resting (maker) order's price.
struct Fill {
    OrderId maker_id;
    Price price;
    Qty qty;
    Side taker_side;
    Owner maker_owner;
    Owner taker_owner;
};

class OrderBook {
public:
    // Matches against the other side first; any remainder rests in the book.
    // Returns the resting order's id, or 0 if nothing was left to rest.
    OrderId add_limit(Side side, Price price, Qty qty, Owner owner, std::vector<Fill>& fills);

    // Takes liquidity at any price. The unfilled part is discarded. Returns filled quantity.
    Qty market(Side side, Qty qty, Owner owner, std::vector<Fill>& fills);

    // O(1) on average. Returns false if the order no longer exists.
    bool cancel(OrderId id);

    // Cancels up to `qty` of background quantity at a level, newest orders first.
    // Orders ahead of the agent leave last, so the agent moves up the queue only
    // once everything behind it is gone: the conservative choice.
    Qty cancel_background(Side side, Price price, Qty qty);

    std::optional<Price> best(Side side) const;             // over all orders
    std::optional<Price> best_background(Side side) const;  // ignoring the agent's orders
    Qty depth(Side side, Price price, Owner owner) const;

    // Background price levels on one side, best first.
    std::vector<Price> background_prices(Side side) const;

    std::size_t order_count() const { return index_.size(); }
    std::uint64_t operations() const { return operations_; }
    void clear();

    // Recounts every level from scratch and checks it against the cached totals,
    // the index, and the no-crossed-book rule. For tests.
    bool consistent() const;

private:
    struct Level {
        std::list<Order> queue;
        Qty background = 0;
        Qty agent = 0;
        Qty& total(Owner o) { return o == Owner::Agent ? agent : background; }
    };
    // Bids are stored under key -price, asks under +price, so begin() is the best
    // level on both sides and one piece of code serves both.
    using Levels = std::map<Price, Level>;
    struct Location {
        Side side;
        Levels::iterator level;
        std::list<Order>::iterator order;
    };

    static Price key(Side s, Price p) { return s == Side::Buy ? -p : p; }
    Levels& levels(Side s) { return s == Side::Buy ? bids_ : asks_; }
    const Levels& levels(Side s) const { return s == Side::Buy ? bids_ : asks_; }

    // Shared matching loop. `limit` empty means a market order.
    Qty match(Side side, std::optional<Price> limit, Qty qty, Owner owner, std::vector<Fill>& fills);

    Levels bids_, asks_;
    std::unordered_map<OrderId, Location> index_;
    OrderId next_id_ = 1;
    std::uint64_t operations_ = 0;
};

}  // namespace mm
