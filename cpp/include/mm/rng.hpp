// Small deterministic random generator.
//
// Why not <random>? The standard fixes the engines but not the distributions,
// so std::normal_distribution gives different numbers on GCC and MSVC. Writing
// the few distributions we need keeps results identical on every machine.
#pragma once
#include <cmath>
#include <cstdint>

namespace mm {

// Mixes a 64-bit value; used for seeding and for deriving per-step seeds.
inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline std::uint64_t mix(std::uint64_t a, std::uint64_t b) {
    return splitmix64(a ^ splitmix64(b));
}

class Rng {  // xoshiro256++
public:
    explicit Rng(std::uint64_t seed = 0) { reseed(seed); }

    void reseed(std::uint64_t seed) {
        for (auto& s : s_) s = seed = splitmix64(seed);
    }

    std::uint64_t next() {
        const std::uint64_t result = rotl(s_[0] + s_[3], 23) + s_[0];
        const std::uint64_t t = s_[1] << 17;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    // Uniform in [0, 1).
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }

    bool bernoulli(double p) { return uniform() < p; }

    // Standard normal (Box-Muller, one value per call so the draw count is fixed).
    double normal() {
        const double u1 = 1.0 - uniform();
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }

    // Student-t with integer degrees of freedom, rescaled to unit variance (df > 2).
    double student_t_unit(int df) {
        const double z = normal();
        double chi2 = 0.0;
        for (int i = 0; i < df; ++i) {
            const double g = normal();
            chi2 += g * g;
        }
        const double t = z / std::sqrt(chi2 / df);
        return t * std::sqrt((df - 2.0) / df);
    }

    // Poisson count (Knuth's method; fine for the small rates used here).
    int poisson(double rate) {
        if (rate <= 0.0) return 0;
        const double limit = std::exp(-rate);
        int k = 0;
        double p = uniform();
        while (p > limit) {
            ++k;
            p *= uniform();
        }
        return k;
    }

    // Geometric on {1, 2, ...} with the given mean (mean >= 1).
    int geometric(double mean) {
        if (mean <= 1.0) return 1;
        const double u = 1.0 - uniform();
        return 1 + static_cast<int>(std::log(u) / std::log(1.0 - 1.0 / mean));
    }

private:
    static std::uint64_t rotl(std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    std::uint64_t s_[4]{};
};

}  // namespace mm
