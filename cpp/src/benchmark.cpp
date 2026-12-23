// Throughput of the raw book and of full simulator steps. Prints JSON.
#include <chrono>
#include <cstdio>

#include "mm/simulator.hpp"

using namespace mm;
using Clock = std::chrono::steady_clock;

int main() {
    Rng rng(1);
    OrderBook book;
    std::vector<Fill> fills;
    std::vector<OrderId> ids(4096, 0);
    const long ops = 5'000'000;
    auto start = Clock::now();
    for (long i = 0; i < ops; ++i) {
        const double u = rng.uniform();
        const Side side = rng.bernoulli(0.5) ? Side::Buy : Side::Sell;
        fills.clear();
        if (u < 0.45) {
            const Price offset = 1 + static_cast<Price>(rng.uniform() * 10);
            ids[i & 4095] = book.add_limit(side, side == Side::Buy ? 1000 - offset : 1000 + offset,
                                           1 + static_cast<Qty>(rng.uniform() * 5),
                                           Owner::Background, fills);
        } else if (u < 0.9) {
            book.cancel(ids[rng.next() & 4095]);
        } else {
            book.market(side, 3, Owner::Background, fills);
        }
    }
    const double book_s = std::chrono::duration<double>(Clock::now() - start).count();

    const long steps = 1'000'000;
    Config c;
    c.latency = 3;
    c.burst_prob = 0.004;
    c.shield = ShieldMode::InFlight;
    Simulator sim(c, 0);
    std::uint64_t events = 0;
    float sink = 0;
    start = Clock::now();
    for (long i = 0; i < steps; ++i) {
        const std::uint64_t before = sim.operations();
        const bool done = sim.step(1 + rng.uniform() * 3, 1 + rng.uniform() * 3).done;
        events += sim.operations() - before;
        sink += sim.observe()[0];
        if (done) sim.reset(c, static_cast<std::uint64_t>(i));
    }
    const double sim_s = std::chrono::duration<double>(Clock::now() - start).count();
    std::printf("{\"book_ops_per_second\": %.0f, \"steps_per_second\": %.0f, "
                "\"ns_per_step\": %.0f, \"book_events_per_second_in_simulation\": %.0f}\n",
                ops / book_s, steps / sim_s, 1e9 * sim_s / steps, events / sim_s);
    return sink == -1.0f;
}
