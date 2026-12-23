#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "mm/simulator.hpp"

using namespace mm;

namespace {
constexpr double kNoQuote = std::numeric_limits<double>::infinity();

// A frozen market: price never moves, no random traders, no refill noise.
Config quiet() {
    Config c;
    c.sigma = 0;
    c.noise_rate = 0;
    c.churn = 0;
    c.refill = 2.0;
    c.horizon = 5;
    c.eta = 0;
    return c;
}

Config wild(int latency, ShieldMode shield) {
    Config c;
    c.latency = latency;
    c.shield = shield;
    c.noise_rate = 3.0;
    c.burst_prob = 0.05;
    c.burst_rate = 4.0;
    c.spike_prob = 0.02;
    c.q_max = 6;
    c.horizon = 400;
    return c;
}
}  // namespace

// The proposal's hand-computed five-step episode. Mid is fixed at m.
// The agent bids 9 ticks through the ask on step 1, so it buys 1 lot at the best
// ask (a = m + s/2) as a taker, then holds, then is closed out at the best bid.
//   pnl = -(a) - 0.5 + (m - s/2) - 0.5 = -s - 1
TEST(Simulator, HandComputedFiveStepEpisode) {
    Config c = quiet();
    c.min_offset = -20;  // allow a crossing quote for this test
    Simulator sim(c, 1);
    const double mid = sim.mid();
    const double spread = 2.0 * (std::floor(sim.hidden_price() + 1.5) + 1 - mid);

    auto r = sim.step(-9, kNoQuote);
    EXPECT_EQ(sim.inventory(), 1);
    EXPECT_DOUBLE_EQ(sim.cash(), -(mid + spread / 2) - 0.5);
    EXPECT_DOUBLE_EQ(r.reward, -spread / 2 - 0.5);
    for (int i = 0; i < 3; ++i) {
        r = sim.step(kNoQuote, kNoQuote);
        EXPECT_DOUBLE_EQ(r.reward, 0.0);
        EXPECT_FALSE(r.done);
    }
    r = sim.step(kNoQuote, kNoQuote);
    EXPECT_TRUE(r.done);
    EXPECT_EQ(sim.inventory(), 0);
    EXPECT_DOUBLE_EQ(sim.wealth(), -spread - 1.0);
}

TEST(Simulator, InventoryPenaltyIsQuadratic) {
    Config c = quiet();
    c.min_offset = -20;
    c.eta = 0.25;
    c.order_size = 3;
    Simulator sim(c, 1);
    sim.step(-9, kNoQuote);
    ASSERT_EQ(sim.inventory(), 3);
    EXPECT_DOUBLE_EQ(sim.step(kNoQuote, kNoQuote).reward, -0.25 * 9);
}

// A quote sent at step t must reach the book at step t + latency, not earlier.
TEST(Simulator, QuotesArriveExactlyLatencyStepsLater) {
    for (const int latency : {0, 1, 3, 5, 10}) {
        Config c = quiet();
        c.horizon = 50;
        c.latency = latency;
        Simulator sim(c, 3);
        for (int step = 0; step <= latency; ++step) {
            sim.step(2.0, 2.0);
            EXPECT_EQ(std::isnan(sim.resting_quotes()[0]), step < latency)
                << "latency " << latency << " step " << step;
        }
    }
}

TEST(Simulator, UnchangedQuoteIsNotResent) {
    Config c = quiet();
    c.horizon = 50;
    c.latency = 5;
    Simulator sim(c, 3);
    for (int i = 0; i < 4; ++i) sim.step(2.0, 2.0);
    const Exposure e = sim.exposure();
    EXPECT_EQ(e.buys_out, 1);
    EXPECT_EQ(e.sells_out, 1);
}

// Rebuild cash and inventory from the public fill list and compare.
TEST(Simulator, AccountingIsConserved) {
    for (std::uint64_t seed = 0; seed < 30; ++seed) {
        Config c = wild(static_cast<int>(seed % 6), ShieldMode::None);
        c.sell_tax = 0.3;
        Simulator sim(c, seed);
        Rng policy(seed + 100);
        double cash = 0, fees = 0;
        int q = 0;
        bool done = false;
        while (!done) {
            const double before = sim.wealth();
            const auto r = sim.step(policy.uniform() * 9, policy.uniform() * 9);
            done = r.done;
            for (const Fill& f : sim.last_fills()) {
                const bool maker = f.maker_owner == Owner::Agent;
                if (!maker && f.taker_owner != Owner::Agent) continue;
                const bool buy = (f.taker_side == Side::Buy) != maker;
                const double fee = f.qty * ((maker ? c.maker_fee : c.taker_fee) + (buy ? 0 : 0.3));
                q += buy ? f.qty : -f.qty;
                cash += (buy ? -1.0 : 1.0) * static_cast<double>(f.price) * f.qty - fee;
                fees += fee;
            }
            ASSERT_EQ(q, sim.inventory());
            ASSERT_NEAR(cash, sim.cash(), 1e-6);
            ASSERT_NEAR(fees, sim.fees(), 1e-6);
            if (!done) {
                ASSERT_NEAR(r.reward, sim.wealth() - before - c.eta * q * q, 1e-6);
            }
            ASSERT_TRUE(sim.book().consistent());
        }
        EXPECT_EQ(q, 0);
    }
}

// Two runs that share the past but not the future must agree on everything the
// agent has seen so far. A leak of future data into the observation breaks this.
TEST(Simulator, ObservationsDoNotDependOnTheFuture) {
    for (int split = 1; split < 200; split += 13) {
        Simulator a(wild(3, ShieldMode::None), 11), b(wild(3, ShieldMode::None), 11);
        Rng pa(5), pb(5);
        for (int i = 0; i < split; ++i) {
            const auto ra = a.step(pa.uniform() * 9, pa.uniform() * 9);
            const auto rb = b.step(pb.uniform() * 9, pb.uniform() * 9);
            ASSERT_EQ(ra.reward, rb.reward);
        }
        b.reseed_future(999);
        ASSERT_EQ(a.observe(), b.observe());
        bool diverged = false;
        for (int i = 0; i < 20; ++i) {
            a.step(2, 2);
            b.step(2, 2);
            diverged |= a.observe() != b.observe();
        }
        EXPECT_TRUE(diverged);
    }
}

TEST(Simulator, SameSeedSameEpisode) {
    Simulator a(wild(2, ShieldMode::InFlight), 4), b(wild(2, ShieldMode::InFlight), 4);
    for (int i = 0; i < 400; ++i) {
        ASSERT_EQ(a.step(1, 2).reward, b.step(1, 2).reward);
        ASSERT_EQ(a.observe(), b.observe());
    }
}

// Common random numbers: the hidden price path must not react to the agent.
TEST(Simulator, PricePathIsTheSameForEveryController) {
    Simulator a(wild(0, ShieldMode::None), 8), b(wild(5, ShieldMode::None), 8);
    for (int i = 0; i < 400; ++i) {
        a.step(0.5, 0.5);
        b.step(kNoQuote, 6);
        ASSERT_EQ(a.hidden_price(), b.hidden_price());
        ASSERT_EQ(a.burst_direction(), b.burst_direction());
    }
}

TEST(Simulator, AgentQuotesDoNotMoveTheMid) {
    Config c = quiet();
    Simulator sim(c, 1);
    const double mid = sim.mid();
    sim.step(0.5, kNoQuote);
    EXPECT_FALSE(std::isnan(sim.resting_quotes()[0]));
    EXPECT_DOUBLE_EQ(sim.mid(), mid);
}

// The central safety claim, tested against policies that try to break it: random
// quotes, and one-sided quotes that push inventory in a single direction.
TEST(Shield, InFlightModeNeverExceedsTheInventoryBound) {
    for (const int latency : {0, 1, 3, 5, 10, 25}) {
        for (const int size : {1, 2, 5}) {
            for (std::uint64_t seed = 0; seed < 40; ++seed) {
                Config c = wild(latency, ShieldMode::InFlight);
                c.order_size = size;
                c.drawdown_limit = seed % 2 ? 20.0 : 1e9;
                c.soft_fraction = seed % 3 ? 0.8 : 2.0;  // 2.0 switches the soft zone off
                Simulator sim(c, seed);
                Rng policy(seed);
                bool done = false;
                while (!done) {
                    const double push = seed % 4 == 0 ? kNoQuote : 0.5 + policy.uniform() * 9;
                    done = sim.step(policy.uniform() * 3, push).done;
                    const Exposure e = sim.exposure();
                    ASSERT_LE(e.inventory + e.buys_out, c.q_max);
                    ASSERT_GE(e.inventory - e.sells_out, -c.q_max);
                }
                ASSERT_LE(sim.stats().max_abs_inventory, c.q_max);
            }
        }
    }
}

// The ablation: checking only current inventory is safe without latency and
// unsafe with it. If this ever passes at latency 5, the comparison is void.
TEST(Shield, PositionOnlyModeBreaksUnderLatency) {
    const auto worst = [](int latency) {
        int w = 0;
        for (std::uint64_t seed = 0; seed < 40; ++seed) {
            Config c = wild(latency, ShieldMode::PositionOnly);
            c.soft_fraction = 2.0;
            c.drawdown_limit = 1e9;
            Simulator sim(c, seed);
            Rng policy(seed);
            while (!sim.step(0.5 + policy.uniform() * 3, kNoQuote).done) {}
            w = std::max(w, sim.stats().max_abs_inventory);
        }
        return w;
    };
    EXPECT_LE(worst(0), 6);
    EXPECT_GT(worst(5), 6);
}

TEST(Shield, DrawdownTriggersFlatten) {
    Config c = wild(1, ShieldMode::InFlight);
    c.drawdown_limit = 5.0;
    Simulator sim(c, 2);
    while (!sim.step(1, kNoQuote).done) {}
    EXPECT_GT(sim.stats().emergencies, 0);
    EXPECT_GT(sim.stats().taker_lots, 0);
}

TEST(RollingDrawdown, MatchesHandExample) {
    RollingDrawdown d;
    const double wealth[] = {0, 10, 4, 7, 3, 3};
    const double expected[] = {0, 0, 6, 3, 4, 4};  // window of 3 steps
    for (int i = 0; i < 6; ++i) EXPECT_DOUBLE_EQ(d.update(wealth[i], 3), expected[i]) << i;
}

// Hand-made tape: the book falls by 3 ticks on step 2 while the agent's bid is late.
TEST(Replay, StaleBidIsHitWhenTheRecordedBookFalls) {
    auto tape = std::make_shared<Tape>();
    const auto book = [](Price bid, Price ask) {
        return std::vector<Tape::Level>{{Side::Buy, bid, 5}, {Side::Sell, ask, 5}};
    };
    tape->steps = {{book(100, 104), {}},
                   {book(100, 104), {{Side::Sell, 2, false}}},
                   {book(96, 100), {}},
                   {book(96, 100), {}}};
    Config c = quiet();
    c.horizon = 3;
    Simulator sim(c, 0);
    sim.reset(c, 0, tape, 0);
    EXPECT_DOUBLE_EQ(sim.mid(), 102);
    sim.step(1.0, kNoQuote);  // bid 101, best in the book: the recorded seller hits it
    EXPECT_EQ(sim.inventory(), 1);
    EXPECT_DOUBLE_EQ(sim.cash(), -101 - c.maker_fee);
    sim.step(1.0, kNoQuote);  // bids 101 again; the recorded ask drops to 100 and trades
    EXPECT_EQ(sim.inventory(), 2);
    EXPECT_DOUBLE_EQ(sim.mid(), 98);
    EXPECT_TRUE(sim.step(kNoQuote, kNoQuote).done);
    EXPECT_NEAR(sim.wealth(), 2 * (96 - 101) - 2 * c.maker_fee - 2 * c.taker_fee, 1e-9);
}

TEST(Replay, BookMatchesTheRecordingWithoutAnAgent) {
    auto tape = std::make_shared<Tape>();
    Rng rng(3);
    for (int i = 0; i < 60; ++i) {
        const Price bid = 100 + static_cast<Price>(rng.uniform() * 9);
        tape->steps.push_back({{{Side::Buy, bid, 1 + static_cast<Qty>(rng.uniform() * 9)},
                                {Side::Sell, bid + 2, 1 + static_cast<Qty>(rng.uniform() * 9)}},
                               {}});
    }
    Config c = quiet();
    c.horizon = 50;
    Simulator sim(c, 0);
    sim.reset(c, 0, tape, 5);
    for (std::size_t i = 6; i < 50; ++i) {
        sim.step(kNoQuote, kNoQuote);
        ASSERT_TRUE(sim.book().consistent());
        for (const auto& l : tape->steps[i].levels)
            ASSERT_EQ(sim.book().depth(l.side, l.price, Owner::Background), l.qty);
        ASSERT_GE(sim.book().order_count(), 2u);
        ASSERT_EQ(sim.book().best(Side::Buy), tape->steps[i].levels[0].price);
    }
}
