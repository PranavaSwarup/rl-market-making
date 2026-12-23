#include "mm/order_book.hpp"

#include <algorithm>
#include <iterator>
#include <limits>

namespace mm {

Qty OrderBook::match(Side side, std::optional<Price> limit, Qty qty, Owner owner,
                     std::vector<Fill>& fills) {
    const Side maker_side = opposite(side);
    Levels& book = levels(maker_side);
    const Price worst_key =
        limit ? key(maker_side, *limit) : std::numeric_limits<Price>::max();

    while (qty > 0 && !book.empty()) {
        auto level = book.begin();  // best price first
        if (level->first > worst_key) break;
        const Price price = key(maker_side, level->first);
        auto& queue = level->second.queue;

        while (qty > 0 && !queue.empty()) {
            Order& maker = queue.front();  // oldest order first
            if (maker.owner == Owner::Agent && owner == Owner::Agent) {
                // Self-trade prevention: drop our own resting order, keep matching.
                level->second.agent -= maker.qty;
                index_.erase(maker.id);
                queue.pop_front();
                continue;
            }
            const Qty traded = std::min(qty, maker.qty);
            fills.push_back({maker.id, price, traded, side, maker.owner, owner});
            qty -= traded;
            maker.qty -= traded;
            level->second.total(maker.owner) -= traded;
            if (maker.qty == 0) {
                index_.erase(maker.id);
                queue.pop_front();
            }
        }
        if (queue.empty()) book.erase(level);
    }
    return qty;
}

OrderId OrderBook::add_limit(Side side, Price price, Qty qty, Owner owner,
                             std::vector<Fill>& fills) {
    ++operations_;
    if (qty <= 0) return 0;
    qty = match(side, price, qty, owner, fills);
    if (qty == 0) return 0;

    auto level = levels(side).try_emplace(key(side, price)).first;
    level->second.queue.push_back({next_id_, qty, owner});
    level->second.total(owner) += qty;
    index_[next_id_] = {side, level, std::prev(level->second.queue.end())};
    return next_id_++;
}

Qty OrderBook::market(Side side, Qty qty, Owner owner, std::vector<Fill>& fills) {
    ++operations_;
    if (qty <= 0) return 0;
    return qty - match(side, std::nullopt, qty, owner, fills);
}

bool OrderBook::cancel(OrderId id) {
    ++operations_;
    const auto found = index_.find(id);
    if (found == index_.end()) return false;
    const Location where = found->second;
    where.level->second.total(where.order->owner) -= where.order->qty;
    where.level->second.queue.erase(where.order);
    if (where.level->second.queue.empty()) levels(where.side).erase(where.level);
    index_.erase(found);
    return true;
}

Qty OrderBook::cancel_background(Side side, Price price, Qty qty) {
    ++operations_;
    Levels& book = levels(side);
    const auto level = book.find(key(side, price));
    if (level == book.end()) return 0;

    auto& queue = level->second.queue;
    Qty removed = 0;
    auto it = queue.end();
    while (it != queue.begin() && removed < qty) {
        --it;
        if (it->owner != Owner::Background) continue;
        const Qty cut = std::min(qty - removed, it->qty);
        it->qty -= cut;
        removed += cut;
        if (it->qty == 0) {
            index_.erase(it->id);
            it = queue.erase(it);
        }
    }
    level->second.background -= removed;
    if (queue.empty()) book.erase(level);
    return removed;
}

std::optional<Price> OrderBook::best(Side side) const {
    const Levels& book = levels(side);
    if (book.empty()) return std::nullopt;
    return key(side, book.begin()->first);
}

std::optional<Price> OrderBook::best_background(Side side) const {
    for (const auto& [k, level] : levels(side))
        if (level.background > 0) return key(side, k);
    return std::nullopt;
}

Qty OrderBook::depth(Side side, Price price, Owner owner) const {
    const Levels& book = levels(side);
    const auto level = book.find(key(side, price));
    if (level == book.end()) return 0;
    return owner == Owner::Agent ? level->second.agent : level->second.background;
}

std::vector<Price> OrderBook::background_prices(Side side) const {
    std::vector<Price> out;
    for (const auto& [k, level] : levels(side))
        if (level.background > 0) out.push_back(key(side, k));
    return out;
}

void OrderBook::clear() {
    bids_.clear();
    asks_.clear();
    index_.clear();
}

bool OrderBook::consistent() const {
    std::size_t orders = 0;
    for (const Side side : {Side::Buy, Side::Sell}) {
        for (const auto& [k, level] : levels(side)) {
            if (level.queue.empty()) return false;
            Qty background = 0, agent = 0;
            OrderId previous = 0;
            for (const Order& o : level.queue) {
                if (o.qty <= 0 || o.id <= previous || !index_.contains(o.id)) return false;
                previous = o.id;
                (o.owner == Owner::Agent ? agent : background) += o.qty;
                ++orders;
            }
            if (background != level.background || agent != level.agent) return false;
        }
    }
    if (orders != index_.size()) return false;
    const auto bid = best(Side::Buy), ask = best(Side::Sell);
    return !(bid && ask && *bid >= *ask);
}

}  // namespace mm
