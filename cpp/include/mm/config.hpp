// Every number that defines a market, an agent and a shield.
// Units: prices in ticks, time in steps, quantity in lots, money in tick-lots.
#pragma once
#include <cstdint>

namespace mm {

enum class ShieldMode : int {
    None = 0,          // the policy's quotes go straight to the exchange
    PositionOnly = 1,  // checks current inventory only (ablation)
    InFlight = 2,      // also counts live, in-flight and cancel-pending orders
};

struct Config {
    // --- episode ---
    int horizon = 1000;
    int latency = 0;  // steps between sending a message and it reaching the exchange

    // --- efficient price (hidden from the agent) ---
    double sigma = 0.3;  // standard deviation per step
    int tail_df = 0;     // 0 = Gaussian; otherwise Student-t degrees of freedom

    // --- background liquidity ---
    double half_spread = 1.5;
    int levels = 8;
    int depth = 5;        // target quantity per level
    double refill = 0.5;  // fraction of missing depth restored per step
    double churn = 0.1;   // chance per level per step that some depth is cancelled

    // --- noise traders ---
    double noise_rate = 0.4;  // market orders per step, both sides together
    double noise_size = 4.0;  // mean size

    // --- volatility spikes ---
    double spike_prob = 0.0;  // chance per step of a spike starting
    double spike_len = 60.0;  // mean length
    double spike_sigma_mult = 3.0;
    double spike_depth_mult = 0.6;
    double spike_extra_half_spread = 1.0;

    // --- toxic bursts: informed traders buy or sell just before the price moves ---
    double burst_prob = 0.0;
    double burst_len = 20.0;  // mean length of the drift phase
    int burst_lead = 3;       // steps of informed flow before the drift starts
    double burst_drift = 0.5; // price drift per step
    double burst_rate = 1.0;  // informed market orders per step
    double burst_size = 5.0;
    double burst_depth_mult = 0.6;  // depth on the side being swept

    // --- fees per lot, in ticks ---
    double maker_fee = 0.1;
    double taker_fee = 0.5;
    double sell_tax = 0.0;  // extra charge on every sale (STT in India)

    // --- agent ---
    int order_size = 1;
    int q_max = 20;
    double min_offset = 0.5;
    double max_offset = 8.0;
    double eta = 0.03;  // weight of the squared-inventory penalty

    // --- shield ---
    ShieldMode shield = ShieldMode::None;
    double soft_fraction = 0.8;    // of q_max: stop quoting the risk-increasing side
    double tight_offset = 1.0;     // offset used on the risk-reducing side
    int drawdown_window = 50;
    double drawdown_limit = 150.0; // tick-lots lost from the window's peak
    int cooldown = 20;             // steps without quoting after an emergency flatten

    int markout_horizon = 10;
};

}  // namespace mm
