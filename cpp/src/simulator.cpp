#include "mm/simulator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace mm {

void Simulator::reset(const Config& config, std::uint64_t seed, std::shared_ptr<const Tape> tape,
                      std::size_t start) {
    c_ = config;
    book_.clear();
    in_flight_.clear();
    fills_.clear();
    markouts_.clear();
    settled_ = 0;
    bid_ = ask_ = {};
    t_ = q_ = 0;
    cash_ = fees_ = 0;
    flow_fast_ = flow_slow_ = return_fast_ = 0;
    variance_ = c_.sigma * c_.sigma;
    window_drawdown_.reset();
    drawdown_ = 0;
    cooldown_left_ = 0;
    peak_ = max_drawdown_ = sum_abs_q_ = sum_penalty_ = 0;
    max_abs_q_ = violations_ = emergencies_ = 0;
    maker_lots_ = taker_lots_ = toxic_lots_ = markout_lots_ = 0;
    capture_sum_ = markout_sum_ = 0;

    market_.reset(c_, seed, std::move(tape), start);
    market_.open_book(book_, fills_);
    fills_.clear();
    mid_ = compute_mid();
}

// The mid ignores the agent's own quotes. Otherwise the agent could move the
// price its inventory is valued at just by quoting inside the spread.
double Simulator::compute_mid() {
    last_bid_ = book_.best_background(Side::Buy).value_or(last_bid_);
    last_ask_ = book_.best_background(Side::Sell).value_or(last_ask_);
    return 0.5 * static_cast<double>(last_bid_ + last_ask_);
}

Exposure Simulator::exposure() const {
    Exposure e{q_, bid_.qty, ask_.qty};
    for (const Message& m : in_flight_)
        (m.side == Side::Buy ? e.buys_out : e.sells_out) += m.qty;
    return e;
}

std::array<double, 2> Simulator::resting_quotes() const {
    const double none = std::numeric_limits<double>::quiet_NaN();
    return {bid_.qty ? static_cast<double>(bid_.price) : none,
            ask_.qty ? static_cast<double>(ask_.price) : none};
}

void Simulator::send(Kind kind, Side side, Price price, Qty qty) {
    in_flight_.push_back({t_ + c_.latency, kind, side, price, qty});
}

// Sends a message only if the side is not already heading to the wanted state,
// so an unchanged quote keeps its place in the queue.
void Simulator::request_quote(Side side, std::optional<Price> price) {
    Price current_price = resting(side).price;
    Qty current_qty = resting(side).qty;
    for (const Message& m : in_flight_) {
        if (m.kind == Kind::Quote && m.side == side) {
            current_price = m.price;
            current_qty = m.qty;
        }
    }
    if (price && current_qty == c_.order_size && current_price == *price) return;

    Qty qty = 0;
    if (price) {
        const Exposure e = exposure();
        qty = side == Side::Buy ? allowed_buy(c_, e, c_.order_size)
                                : allowed_sell(c_, e, c_.order_size);
    }
    if (qty == 0 && current_qty == 0) return;  // nothing there and nothing to add
    send(Kind::Quote, side, price.value_or(0), qty);
}

// Emergency stop: pull both quotes and trade out of the position at market.
void Simulator::flatten() {
    request_quote(Side::Buy, std::nullopt);
    request_quote(Side::Sell, std::nullopt);
    int target = q_;  // inventory once market orders already on their way have filled
    for (const Message& m : in_flight_)
        if (m.kind == Kind::Market) target += m.side == Side::Buy ? m.qty : -m.qty;
    if (target > 0) {
        const int qty = allowed_sell(c_, exposure(), target);
        if (qty > 0) send(Kind::Market, Side::Sell, 0, qty);
    } else if (target < 0) {
        const int qty = allowed_buy(c_, exposure(), -target);
        if (qty > 0) send(Kind::Market, Side::Buy, 0, qty);
    }
}

void Simulator::decide(double bid_offset, double ask_offset) {
    if (c_.shield != ShieldMode::None) {
        if (cooldown_left_ == 0 && drawdown_ > c_.drawdown_limit) {
            cooldown_left_ = c_.cooldown;
            ++emergencies_;
        }
        if (cooldown_left_ > 0) {
            --cooldown_left_;
            flatten();
            if (cooldown_left_ == 0) window_drawdown_.reset();  // start a fresh window
            return;
        }
        const double soft = c_.soft_fraction * c_.q_max;
        if (q_ >= soft) {
            bid_offset = std::numeric_limits<double>::infinity();
            ask_offset = std::min(ask_offset, c_.tight_offset);
        } else if (q_ <= -soft) {
            ask_offset = std::numeric_limits<double>::infinity();
            bid_offset = std::min(bid_offset, c_.tight_offset);
        }
    }
    std::optional<Price> bid, ask;
    if (bid_offset <= c_.max_offset)
        bid = static_cast<Price>(std::floor(mid_ - std::max(bid_offset, c_.min_offset)));
    if (ask_offset <= c_.max_offset)
        ask = static_cast<Price>(std::ceil(mid_ + std::max(ask_offset, c_.min_offset)));
    request_quote(Side::Buy, bid);
    request_quote(Side::Sell, ask);
}

void Simulator::deliver_messages() {
    while (!in_flight_.empty() && in_flight_.front().due <= t_) {
        const Message m = in_flight_.front();
        in_flight_.pop_front();
        if (m.kind == Kind::Market) {
            book_.market(m.side, m.qty, Owner::Agent, fills_);
        } else {
            Resting& mine = resting(m.side);
            if (mine.qty > 0) book_.cancel(mine.id);
            mine = {};
            if (m.qty > 0) {
                const OrderId id = book_.add_limit(m.side, m.price, m.qty, Owner::Agent, fills_);
                if (id != 0) {
                    // Part of a marketable order may have traded on arrival.
                    mine = {id, m.price, book_.depth(m.side, m.price, Owner::Agent)};
                }
            }
        }
        // Matching against our own opposite quote cancels that quote.
        settle_fills();
        for (const Side s : {Side::Buy, Side::Sell}) {
            Resting& r = resting(s);
            if (r.qty > 0 && book_.depth(s, r.price, Owner::Agent) == 0) r = {};
        }
    }
}

void Simulator::settle_fills() {
    for (; settled_ < fills_.size(); ++settled_) {
        const Fill& f = fills_[settled_];
        const bool maker = f.maker_owner == Owner::Agent;
        const bool taker = f.taker_owner == Owner::Agent;
        if (!maker && !taker) continue;

        const Side side = maker ? opposite(f.taker_side) : f.taker_side;
        const int sign = side == Side::Buy ? 1 : -1;
        const double fee = f.qty * ((maker ? c_.maker_fee : c_.taker_fee) +
                                    (side == Side::Sell ? c_.sell_tax : 0.0));
        q_ += sign * f.qty;
        cash_ -= sign * static_cast<double>(f.price) * f.qty + fee;
        fees_ += fee;

        if (maker) {
            Resting& r = resting(side);
            r.qty -= f.qty;
            if (r.qty == 0) r = {};
            maker_lots_ += f.qty;
            if (market_.in_burst()) toxic_lots_ += f.qty;
            capture_sum_ += sign * (mid_ - static_cast<double>(f.price)) * f.qty;
            markouts_.push_back({t_ + c_.markout_horizon, sign, f.price, f.qty});
        } else {
            taker_lots_ += f.qty;
        }
    }
}

void Simulator::update_signals() {
    double signed_volume = 0;
    for (const MarketOrder& o : market_.orders())
        signed_volume += o.side == Side::Buy ? o.qty : -o.qty;
    const double mid = compute_mid();
    const double move = mid - mid_;
    flow_fast_ += 0.2 * (signed_volume - flow_fast_);
    flow_slow_ += 0.05 * (signed_volume - flow_slow_);
    return_fast_ += 0.2 * (move - return_fast_);
    variance_ += 0.05 * (move * move - variance_);
    mid_ = mid;
}

// End of episode: close the position by walking the book, paying taker fees. A
// position larger than all visible depth trades its remainder one tick beyond the
// last level, so an oversized inventory is never closed for free.
void Simulator::close_out() {
    for (Resting* r : {&bid_, &ask_}) {
        if (r->qty > 0) book_.cancel(r->id);
        *r = {};
    }
    in_flight_.clear();
    if (q_ != 0) {
        const Side side = q_ > 0 ? Side::Sell : Side::Buy;
        const Qty left = std::abs(q_) - book_.market(side, std::abs(q_), Owner::Agent, fills_);
        if (left > 0) {
            const Price beyond = side == Side::Sell ? last_bid_ - c_.levels : last_ask_ + c_.levels;
            fills_.push_back({0, beyond, left, side, Owner::Background, Owner::Agent});
        }
    }
    settle_fills();
}

Simulator::Result Simulator::step(double bid_offset, double ask_offset) {
    const double wealth_before = wealth();
    fills_.clear();
    settled_ = 0;
    ++t_;

    decide(bid_offset, ask_offset);
    deliver_messages();

    market_.advance();
    market_.refresh_book(book_, fills_);
    settle_fills();
    for (const MarketOrder& o : market_.orders()) {
        book_.market(o.side, o.qty, Owner::Background, fills_);
        settle_fills();
    }
    update_signals();

    while (!markouts_.empty() && markouts_.front().due <= t_) {
        const PendingMarkout& m = markouts_.front();
        markout_sum_ += m.sign * (mid_ - static_cast<double>(m.price)) * m.qty;
        markout_lots_ += m.qty;
        markouts_.pop_front();
    }

    const int held = std::abs(q_);
    sum_abs_q_ += held;
    max_abs_q_ = std::max(max_abs_q_, held);
    if (held > c_.q_max) ++violations_;
    const double penalty = c_.eta * held * held;
    sum_penalty_ += penalty;

    const bool done = t_ >= c_.horizon;
    if (done) close_out();
    const double w = wealth();
    peak_ = std::max(peak_, w);
    max_drawdown_ = std::max(max_drawdown_, peak_ - w);
    drawdown_ = window_drawdown_.update(w, c_.drawdown_window);
    return {w - wealth_before - penalty, done};
}

Observation Simulator::observe() const {
    const double q_max = c_.q_max;
    const double bid_depth = book_.depth(Side::Buy, last_bid_, Owner::Background);
    const double ask_depth = book_.depth(Side::Sell, last_ask_, Owner::Background);
    const Exposure e = exposure();
    // Distance of a quote from the mid, positive when passive; 0 when there is none.
    const auto distance = [&](Side s, Price p, Qty qty) {
        if (qty == 0) return 0.0;
        return (s == Side::Buy ? mid_ - p : p - mid_) / c_.max_offset;
    };
    double latest[2] = {0, 0};  // most recent in-flight quote per side
    for (const Message& m : in_flight_)
        if (m.kind == Kind::Quote) latest[m.side == Side::Sell] = distance(m.side, m.price, m.qty);

    const double obs[kObsDim] = {
        // market state
        static_cast<double>(last_ask_ - last_bid_) / 5.0,
        (bid_depth - ask_depth) / std::max(1.0, bid_depth + ask_depth),
        std::sqrt(variance_),
        flow_fast_ / 5.0,
        flow_slow_ / 2.0,
        return_fast_ * 2.0,
        // own state
        q_ / q_max,
        1.0 - static_cast<double>(t_) / c_.horizon,
        drawdown_ / c_.drawdown_limit,
        cooldown_left_ > 0 ? 1.0 : 0.0,
        distance(Side::Buy, bid_.price, bid_.qty),
        distance(Side::Sell, ask_.price, ask_.qty),
        bid_.qty > 0 ? 1.0 : 0.0,
        ask_.qty > 0 ? 1.0 : 0.0,
        // latency state (indices 14-19): what is still travelling
        c_.latency / 10.0,
        (e.buys_out - bid_.qty) / q_max,
        (e.sells_out - ask_.qty) / q_max,
        latest[0],
        latest[1],
        static_cast<double>(in_flight_.size()) / 20.0,
    };
    Observation out;
    for (int i = 0; i < kObsDim; ++i)
        out[i] = static_cast<float>(std::clamp(obs[i], -5.0, 5.0));
    return out;
}

EpisodeStats Simulator::stats() const {
    EpisodeStats s;
    s.pnl = wealth();
    s.objective = s.pnl - sum_penalty_;
    s.max_drawdown = max_drawdown_;
    s.mean_abs_inventory = t_ ? sum_abs_q_ / t_ : 0;
    s.max_abs_inventory = max_abs_q_;
    s.violation_rate = t_ ? static_cast<double>(violations_) / t_ : 0;
    s.maker_lots = maker_lots_;
    s.taker_lots = taker_lots_;
    s.fees = fees_;
    s.spread_capture = maker_lots_ ? capture_sum_ / maker_lots_ : 0;
    s.markout = markout_lots_ ? markout_sum_ / markout_lots_ : 0;
    s.toxic_share = maker_lots_ ? static_cast<double>(toxic_lots_) / maker_lots_ : 0;
    s.emergencies = emergencies_;
    s.latency = c_.latency;
    return s;
}

}  // namespace mm
