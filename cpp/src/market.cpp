#include "mm/market.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace mm {

namespace {
constexpr double kStartPrice = 10'000.0;
constexpr std::uint64_t kBookStream = 0xB00C;
}  // namespace

void Market::reset(const Config& config, std::uint64_t seed, std::shared_ptr<const Tape> tape,
                   std::size_t start) {
    c_ = config;
    tape_ = std::move(tape);
    start_ = start;
    seed_ = seed;
    rng_.reseed(seed);
    step_ = 0;
    // A random sub-tick start, so the agent cannot learn the rounding of the grid.
    price_ = kStartPrice + rng_.uniform();
    spike_left_ = burst_left_ = burst_lead_left_ = burst_dir_ = 0;
    orders_.clear();
}

void Market::reseed_future(std::uint64_t seed) {
    seed_ = seed;
    rng_.reseed(seed);
}

void Market::advance() {
    ++step_;
    if (tape_) {
        orders_ = tape_->steps.at(start_ + static_cast<std::size_t>(step_)).orders;
        return;
    }
    orders_.clear();

    if (spike_left_ > 0) --spike_left_;
    else if (rng_.bernoulli(c_.spike_prob)) spike_left_ = rng_.geometric(c_.spike_len);

    if (burst_lead_left_ > 0) --burst_lead_left_;
    else if (burst_left_ > 0) --burst_left_;
    else if (rng_.bernoulli(c_.burst_prob)) {
        burst_left_ = rng_.geometric(c_.burst_len);
        burst_lead_left_ = c_.burst_lead;
        burst_dir_ = rng_.bernoulli(0.5) ? 1 : -1;
    }

    const double shock = c_.tail_df > 2 ? rng_.student_t_unit(c_.tail_df) : rng_.normal();
    price_ += c_.sigma * (in_spike() ? c_.spike_sigma_mult : 1.0) * shock;
    if (in_burst() && burst_lead_left_ == 0) price_ += burst_dir_ * c_.burst_drift;

    const int noise = rng_.poisson(c_.noise_rate);
    for (int i = 0; i < noise; ++i) {
        const Side side = rng_.bernoulli(0.5) ? Side::Buy : Side::Sell;
        orders_.push_back({side, rng_.geometric(c_.noise_size), false});
    }
    if (in_burst()) {
        const int informed = rng_.poisson(c_.burst_rate);
        const Side side = burst_dir_ > 0 ? Side::Buy : Side::Sell;
        for (int i = 0; i < informed; ++i)
            orders_.push_back({side, rng_.geometric(c_.burst_size), true});
    }
    for (std::size_t i = orders_.size(); i > 1; --i)  // random arrival order
        std::swap(orders_[i - 1], orders_[static_cast<std::size_t>(rng_.uniform() * i)]);
}

Price Market::best_quote(Side side) const {
    const double h = c_.half_spread + (in_spike() ? c_.spike_extra_half_spread : 0.0);
    return side == Side::Buy ? static_cast<Price>(std::floor(price_ - h))
                             : static_cast<Price>(std::ceil(price_ + h));
}

int Market::target_depth(Side side) const {
    double d = c_.depth;
    if (in_spike()) d *= c_.spike_depth_mult;
    const Side swept = burst_dir_ > 0 ? Side::Sell : Side::Buy;  // informed buyers sweep asks
    if (in_burst() && side == swept) d *= c_.burst_depth_mult;
    return std::max(1, static_cast<int>(std::lround(d)));
}

void Market::cancel_stale(OrderBook& book, Side side) {
    const Price best = best_quote(side);
    const Price sign = side == Side::Buy ? -1 : 1;  // direction away from the mid
    for (const Price p : book.background_prices(side)) {
        const Price distance = (p - best) * sign;
        if (distance < 0 || distance >= c_.levels)
            book.cancel_background(side, p, book.depth(side, p, Owner::Background));
    }
}

void Market::quote_side(OrderBook& book, Side side, double refill, std::vector<Fill>& fills) {
    const Price best = best_quote(side);
    const Price sign = side == Side::Buy ? -1 : 1;
    const int target = target_depth(side);
    for (int i = 0; i < c_.levels; ++i) {
        const Price p = best + sign * i;
        if (book_rng_.bernoulli(c_.churn))
            book.cancel_background(side, p, 1 + static_cast<int>(book_rng_.uniform() * target / 2));
        const Qty missing = target - book.depth(side, p, Owner::Background);
        if (missing <= 0) continue;
        const double wanted = refill * missing * (0.5 + book_rng_.uniform());
        book.add_limit(side, p, std::clamp(static_cast<Qty>(std::ceil(wanted)), 1, missing),
                       Owner::Background, fills);
    }
}

// Sets the background quantity at every price to the recorded one. The agent's
// orders stay where they are, and a recorded quote that crosses one trades with it.
void Market::show_recorded_book(OrderBook& book, std::vector<Fill>& fills) {
    const auto& levels = tape_->steps.at(start_ + static_cast<std::size_t>(step_)).levels;
    const auto recorded = [&](Side side, Price price) {
        for (const Tape::Level& l : levels)
            if (l.side == side && l.price == price) return l.qty;
        return Qty{0};
    };
    for (const Side side : {Side::Buy, Side::Sell}) {
        for (const Price p : book.background_prices(side)) {
            const Qty excess = book.depth(side, p, Owner::Background) - recorded(side, p);
            if (excess > 0) book.cancel_background(side, p, excess);
        }
    }
    for (const Tape::Level& l : levels) {
        const Qty missing = l.qty - book.depth(l.side, l.price, Owner::Background);
        if (missing > 0) book.add_limit(l.side, l.price, missing, Owner::Background, fills);
    }
}

void Market::refresh_book(OrderBook& book, std::vector<Fill>& fills) {
    if (tape_) return show_recorded_book(book, fills);
    // How many refill draws are used depends on the agent's trades. Reseeding from
    // (seed, step) stops that from shifting the randomness of later steps.
    book_rng_.reseed(mix(seed_ ^ kBookStream, static_cast<std::uint64_t>(step_)));
    // Cancel on both sides before quoting, so background quotes never cross each other.
    cancel_stale(book, Side::Buy);
    cancel_stale(book, Side::Sell);
    quote_side(book, Side::Buy, c_.refill, fills);
    quote_side(book, Side::Sell, c_.refill, fills);
}

void Market::open_book(OrderBook& book, std::vector<Fill>& fills) {
    if (tape_) return show_recorded_book(book, fills);
    book_rng_.reseed(mix(seed_ ^ kBookStream, 0));
    quote_side(book, Side::Buy, 2.0, fills);
    quote_side(book, Side::Sell, 2.0, fills);
}

}  // namespace mm
