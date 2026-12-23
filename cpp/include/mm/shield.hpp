// Safety shield: a deterministic filter between the policy and the exchange.
//
// Exposure accounting. Let
//   q         current inventory
//   buys_out  every buy lot that could still fill: resting in the book, still
//             travelling to the exchange, or being cancelled but not gone yet
//   sells_out the same for sells
// The worst cases are q + buys_out and q - sells_out. The in-flight mode sends a
// new order only if the matching worst case stays inside [-q_max, q_max].
//
// Why that is a hard bound: a fill moves lots from buys_out into q, so
// q + buys_out never rises on a fill, a cancel or an arrival. It rises only when
// a new order is sent, and that is exactly the moment the shield checks. Hence
// q <= q + buys_out <= q_max at all times, for any latency and any order flow.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <deque>

#include "mm/config.hpp"

namespace mm {

struct Exposure {
    int inventory = 0;
    int buys_out = 0;
    int sells_out = 0;
};

// Largest peak-to-now loss over the last `window` steps, O(1) amortised.
class RollingDrawdown {
public:
    double update(double wealth, int window) {
        while (!peaks_.empty() && peaks_.back().second <= wealth) peaks_.pop_back();
        peaks_.emplace_back(step_, wealth);
        while (peaks_.front().first <= step_ - window) peaks_.pop_front();
        ++step_;
        return peaks_.front().second - wealth;
    }
    void reset() {
        peaks_.clear();
        step_ = 0;
    }

private:
    std::deque<std::pair<long, double>> peaks_;
    long step_ = 0;
};

// How many of `wanted` lots may be bought / sold without breaking the bound.
inline int allowed_buy(const Config& c, const Exposure& e, int wanted) {
    if (c.shield == ShieldMode::None) return wanted;
    const int worst = e.inventory + (c.shield == ShieldMode::InFlight ? e.buys_out : 0);
    return std::clamp(c.q_max - worst, 0, wanted);
}

inline int allowed_sell(const Config& c, const Exposure& e, int wanted) {
    if (c.shield == ShieldMode::None) return wanted;
    const int worst = e.inventory - (c.shield == ShieldMode::InFlight ? e.sells_out : 0);
    return std::clamp(c.q_max + worst, 0, wanted);
}

}  // namespace mm
