// One market-making episode: the agent, its delayed messages, and its accounts.
//
// Order of events inside step t (nothing the agent sees depends on later events):
//   1. the action, chosen from the state at the end of step t-1, passes the shield
//   2. resulting messages are queued to arrive at step t + latency
//   3. messages due now reach the exchange
//   4. the hidden price moves; background makers requote; market orders arrive
//   5. accounts, reward and the next observation are computed
#pragma once
#include <array>
#include <deque>
#include <vector>

#include "mm/config.hpp"
#include "mm/market.hpp"
#include "mm/order_book.hpp"
#include "mm/shield.hpp"

namespace mm {

inline constexpr int kObsDim = 20;
using Observation = std::array<float, kObsDim>;

struct EpisodeStats {
    double pnl = 0;            // final wealth after closing the position
    double objective = 0;      // pnl minus the inventory penalties: what RL maximises
    double max_drawdown = 0;
    double mean_abs_inventory = 0;
    int max_abs_inventory = 0;
    double violation_rate = 0; // share of steps with |q| > q_max
    int maker_lots = 0;
    int taker_lots = 0;
    double fees = 0;
    double spread_capture = 0; // mean maker edge versus the mid at the fill step's start
    double markout = 0;        // mean maker edge versus the mid some steps later
    double toxic_share = 0;    // share of maker lots filled during a toxic burst
    int emergencies = 0;
    int latency = 0;
};

class Simulator {
public:
    explicit Simulator(const Config& config, std::uint64_t seed = 0) { reset(config, seed); }

    void reset(const Config& config, std::uint64_t seed,
               std::shared_ptr<const Tape> tape = nullptr, std::size_t start = 0);

    struct Result {
        double reward;
        bool done;
    };
    // Offsets are distances from the mid in ticks. An offset above max_offset
    // means "do not quote this side".
    Result step(double bid_offset, double ask_offset);

    Observation observe() const;
    EpisodeStats stats() const;

    const Config& config() const { return c_; }
    int time() const { return t_; }
    double mid() const { return mid_; }  // from background quotes only
    int inventory() const { return q_; }
    double cash() const { return cash_; }
    double fees() const { return fees_; }
    double wealth() const { return cash_ + q_ * mid_; }
    Exposure exposure() const;
    double hidden_price() const { return market_.price(); }
    int burst_direction() const { return market_.burst_direction(); }
    const std::vector<Fill>& last_fills() const { return fills_; }
    std::array<double, 2> resting_quotes() const;  // {bid, ask}; NaN when absent
    const OrderBook& book() const { return book_; }
    std::uint64_t operations() const { return book_.operations(); }
    void reseed_future(std::uint64_t seed) { market_.reseed_future(seed); }

private:
    enum class Kind : std::uint8_t { Quote, Market };
    // A Quote message replaces whatever the agent has resting on that side.
    // qty 0 means "cancel only".
    struct Message {
        int due;
        Kind kind;
        Side side;
        Price price;
        Qty qty;
    };
    struct Resting {
        OrderId id = 0;
        Price price = 0;
        Qty qty = 0;
    };
    struct PendingMarkout {
        int due;
        int sign;
        Price price;
        Qty qty;
    };

    void decide(double bid_offset, double ask_offset);
    void request_quote(Side side, std::optional<Price> price);
    void send(Kind kind, Side side, Price price, Qty qty);
    void flatten();
    void deliver_messages();
    void settle_fills();
    void update_signals();
    void close_out();
    double compute_mid();
    Resting& resting(Side s) { return s == Side::Buy ? bid_ : ask_; }
    const Resting& resting(Side s) const { return s == Side::Buy ? bid_ : ask_; }

    Config c_;
    Market market_;
    OrderBook book_;
    std::deque<Message> in_flight_;
    std::vector<Fill> fills_;
    std::size_t settled_ = 0;  // fills_ before this index are already in the accounts
    Resting bid_, ask_;

    int t_ = 0;
    int q_ = 0;
    double cash_ = 0, fees_ = 0;
    double mid_ = 0;
    Price last_bid_ = 0, last_ask_ = 0;

    // Signals the agent can compute from public data.
    double flow_fast_ = 0, flow_slow_ = 0, return_fast_ = 0, variance_ = 0;

    RollingDrawdown window_drawdown_;
    double drawdown_ = 0;
    int cooldown_left_ = 0;

    double peak_ = 0, max_drawdown_ = 0, sum_abs_q_ = 0, sum_penalty_ = 0;
    int max_abs_q_ = 0, violations_ = 0, emergencies_ = 0;
    int maker_lots_ = 0, taker_lots_ = 0, toxic_lots_ = 0, markout_lots_ = 0;
    double capture_sum_ = 0, markout_sum_ = 0;
    std::deque<PendingMarkout> markouts_;
};

}  // namespace mm
