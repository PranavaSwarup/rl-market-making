// The world outside the agent: a hidden efficient price, background market
// makers who quote around it, noise traders, and informed ("toxic") traders.
#pragma once
#include <memory>
#include <vector>

#include "mm/config.hpp"
#include "mm/order_book.hpp"
#include "mm/rng.hpp"

namespace mm {

struct MarketOrder {
    Side side;
    Qty qty;
    bool informed;
};

// A recorded market for historical replay. Step i holds the book as it stood at
// the start of the step and the market orders that arrived during it.
struct Tape {
    struct Level {
        Side side;
        Price price;
        Qty qty;
    };
    struct Step {
        std::vector<Level> levels;
        std::vector<MarketOrder> orders;
    };
    std::vector<Step> steps;
};

class Market {
public:
    // With a tape, the recorded book and orders starting at `start` replace the
    // simulated ones; steps start+1 .. start+horizon must exist.
    void reset(const Config& config, std::uint64_t seed,
               std::shared_ptr<const Tape> tape = nullptr, std::size_t start = 0);

    // Moves the hidden price one step and draws this step's market orders. These
    // draws never depend on the agent, so two controllers run with the same seed
    // face exactly the same price path and the same incoming orders.
    void advance();

    // Background market makers cancel stale quotes and refill the book around the
    // new price. A new background quote that crosses the agent's stale quote trades
    // with it: this is how slow quotes get picked off.
    void refresh_book(OrderBook& book, std::vector<Fill>& fills);

    // Fills the book to target depth with no agent orders present.
    void open_book(OrderBook& book, std::vector<Fill>& fills);

    const std::vector<MarketOrder>& orders() const { return orders_; }
    double price() const { return price_; }
    bool in_burst() const { return burst_left_ > 0; }
    bool in_spike() const { return spike_left_ > 0; }
    int burst_direction() const { return in_burst() ? burst_dir_ : 0; }

    // Test hook: changes all randomness after this moment and nothing before it.
    void reseed_future(std::uint64_t seed);

private:
    void show_recorded_book(OrderBook& book, std::vector<Fill>& fills);
    void quote_side(OrderBook& book, Side side, double refill, std::vector<Fill>& fills);
    void cancel_stale(OrderBook& book, Side side);
    Price best_quote(Side side) const;
    int target_depth(Side side) const;

    Config c_;
    std::shared_ptr<const Tape> tape_;
    std::size_t start_ = 0;
    Rng rng_;           // price path and order arrivals
    Rng book_rng_;      // refills; reseeded every step, see refresh_book
    std::uint64_t seed_ = 0;
    long step_ = 0;
    double price_ = 0.0;
    int spike_left_ = 0;
    int burst_left_ = 0;
    int burst_lead_left_ = 0;
    int burst_dir_ = 0;
    std::vector<MarketOrder> orders_;
};

}  // namespace mm
