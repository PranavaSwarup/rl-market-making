#include <gtest/gtest.h>

#include "mm/order_book.hpp"
#include "mm/rng.hpp"

using namespace mm;

namespace {
struct Book : ::testing::Test {
    OrderBook book;
    std::vector<Fill> fills;
    OrderId add(Side s, Price p, Qty q, Owner o = Owner::Background) {
        return book.add_limit(s, p, q, o, fills);
    }
};
}  // namespace

TEST_F(Book, BestPricesAndDepth) {
    add(Side::Buy, 99, 5);
    add(Side::Buy, 98, 7);
    add(Side::Sell, 101, 4);
    add(Side::Sell, 103, 6);
    EXPECT_EQ(book.best(Side::Buy), 99);
    EXPECT_EQ(book.best(Side::Sell), 101);
    EXPECT_EQ(book.depth(Side::Buy, 98, Owner::Background), 7);
    EXPECT_TRUE(fills.empty());
}

// By hand: asks 5@101 and 10@102. A market buy of 8 takes 5@101 then 3@102.
TEST_F(Book, MarketOrderWalksTheBook) {
    add(Side::Sell, 102, 10);
    add(Side::Sell, 101, 5);
    EXPECT_EQ(book.market(Side::Buy, 8, Owner::Background, fills), 8);
    ASSERT_EQ(fills.size(), 2u);
    EXPECT_EQ(fills[0].price, 101);
    EXPECT_EQ(fills[0].qty, 5);
    EXPECT_EQ(fills[1].price, 102);
    EXPECT_EQ(fills[1].qty, 3);
    EXPECT_EQ(book.best(Side::Sell), 102);
    EXPECT_EQ(book.depth(Side::Sell, 102, Owner::Background), 7);
}

TEST_F(Book, SamePriceFillsOldestFirst) {
    const OrderId first = add(Side::Buy, 100, 3);
    const OrderId second = add(Side::Buy, 100, 3);
    book.market(Side::Sell, 4, Owner::Background, fills);
    ASSERT_EQ(fills.size(), 2u);
    EXPECT_EQ(fills[0].maker_id, first);
    EXPECT_EQ(fills[0].qty, 3);
    EXPECT_EQ(fills[1].maker_id, second);
    EXPECT_EQ(fills[1].qty, 1);
}

TEST_F(Book, CrossingLimitTradesAtRestingPriceThenRests) {
    add(Side::Sell, 101, 4);
    const OrderId id = add(Side::Buy, 103, 6);  // willing to pay 103, pays 101
    ASSERT_EQ(fills.size(), 1u);
    EXPECT_EQ(fills[0].price, 101);
    EXPECT_NE(id, 0u);
    EXPECT_EQ(book.best(Side::Buy), 103);
    EXPECT_EQ(book.depth(Side::Buy, 103, Owner::Background), 2);
}

TEST_F(Book, LimitDoesNotTradeBeyondItsPrice) {
    add(Side::Sell, 101, 2);
    add(Side::Sell, 105, 2);
    add(Side::Buy, 103, 5);
    EXPECT_EQ(fills.size(), 1u);
    EXPECT_EQ(book.best(Side::Sell), 105);
}

TEST_F(Book, CancelRemovesOnlyThatOrder) {
    const OrderId a = add(Side::Buy, 100, 3);
    const OrderId b = add(Side::Buy, 100, 4);
    EXPECT_TRUE(book.cancel(a));
    EXPECT_FALSE(book.cancel(a));
    book.market(Side::Sell, 1, Owner::Background, fills);
    EXPECT_EQ(fills.at(0).maker_id, b);
    EXPECT_FALSE(book.cancel(9999));
}

TEST_F(Book, MarketOrderOnEmptyOrThinBook) {
    EXPECT_EQ(book.market(Side::Buy, 5, Owner::Background, fills), 0);
    add(Side::Sell, 101, 2);
    EXPECT_EQ(book.market(Side::Buy, 5, Owner::Background, fills), 2);
    EXPECT_FALSE(book.best(Side::Sell).has_value());
}

TEST_F(Book, AgentNeverTradesWithItself) {
    add(Side::Sell, 101, 1, Owner::Agent);
    add(Side::Sell, 101, 2);
    add(Side::Buy, 101, 1, Owner::Agent);
    ASSERT_EQ(fills.size(), 1u);
    EXPECT_EQ(fills[0].maker_owner, Owner::Background);
    EXPECT_EQ(book.depth(Side::Sell, 101, Owner::Agent), 0);
}

TEST_F(Book, BackgroundCancelsTakeTheNewestAndNeverTheAgent) {
    const OrderId ahead = add(Side::Buy, 100, 5);
    const OrderId agent = add(Side::Buy, 100, 1, Owner::Agent);
    add(Side::Buy, 100, 5);
    EXPECT_EQ(book.cancel_background(Side::Buy, 100, 7), 7);  // 5 behind, then 2 ahead
    book.market(Side::Sell, 4, Owner::Background, fills);
    ASSERT_EQ(fills.size(), 2u);
    EXPECT_EQ(fills[0].maker_id, ahead);
    EXPECT_EQ(fills[0].qty, 3);
    EXPECT_EQ(fills[1].maker_id, agent);
}

TEST_F(Book, BestBackgroundIgnoresTheAgent) {
    add(Side::Buy, 98, 5);
    add(Side::Buy, 99, 1, Owner::Agent);
    EXPECT_EQ(book.best(Side::Buy), 99);
    EXPECT_EQ(book.best_background(Side::Buy), 98);
}

// 200,000 random operations: the book must stay internally consistent, trades must
// add up to the reported quantity, and the agent must never trade with itself.
TEST_F(Book, RandomOperationsKeepInvariants) {
    Rng rng(7);
    std::vector<OrderId> ids;
    for (int i = 0; i < 200'000; ++i) {
        const Side side = rng.bernoulli(0.5) ? Side::Buy : Side::Sell;
        const Owner owner = rng.bernoulli(0.1) ? Owner::Agent : Owner::Background;
        const Price price = 100 + static_cast<Price>(rng.uniform() * 20) - 10;
        const Qty qty = rng.geometric(4.0);
        const double u = rng.uniform();
        fills.clear();
        if (u < 0.5) {
            if (const OrderId id = book.add_limit(side, price, qty, owner, fills)) ids.push_back(id);
        } else if (u < 0.6) {
            const Qty filled = book.market(side, qty, owner, fills);
            Qty sum = 0;
            for (const Fill& f : fills) sum += f.qty;
            ASSERT_EQ(sum, filled);
        } else if (u < 0.7) {
            book.cancel_background(side, price, qty);
        } else if (!ids.empty()) {
            book.cancel(ids[static_cast<std::size_t>(rng.uniform() * ids.size())]);
        }
        for (const Fill& f : fills)
            ASSERT_FALSE(f.maker_owner == Owner::Agent && f.taker_owner == Owner::Agent);
        if (i % 50 == 0) { ASSERT_TRUE(book.consistent()) << "after operation " << i; }
    }
}
