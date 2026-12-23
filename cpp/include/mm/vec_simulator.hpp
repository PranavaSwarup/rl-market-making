// Many independent episodes stepped together, so Python makes one call per batch.
#pragma once
#include <cstdint>
#include <vector>

#include "mm/simulator.hpp"

namespace mm {

class VecSimulator {
public:
    // Each episode draws its config at random from `configs` (domain randomisation).
    // With auto_reset off, env i uses configs[i % size] and its own seed, and a
    // finished env simply stays finished: that mode is for evaluation.
    VecSimulator(std::vector<Config> configs, int n, std::uint64_t seed, bool auto_reset)
        : configs_(std::move(configs)), auto_reset_(auto_reset) {
        for (int i = 0; i < n; ++i) {
            const std::uint64_t s = mix(seed, static_cast<std::uint64_t>(i));
            pickers_.emplace_back(s);
            const Config& c = auto_reset_ ? draw(i) : configs_[i % configs_.size()];
            sims_.emplace_back(c, pickers_[i].next());
            finished_.push_back(false);
            last_stats_.push_back({});
        }
    }

    // Replay: one episode per start position on a recorded tape. Evaluation only.
    VecSimulator(const Config& config, std::shared_ptr<const Tape> tape,
                 const std::vector<std::size_t>& starts)
        : configs_{config}, auto_reset_(false) {
        for (const std::size_t start : starts) {
            pickers_.emplace_back(0);
            sims_.emplace_back(config, 0);
            sims_.back().reset(config, 0, tape, start);
            finished_.push_back(false);
            last_stats_.push_back({});
        }
    }

    int size() const { return static_cast<int>(sims_.size()); }

    // actions: n x 2 offsets. obs, final_obs: n x kObsDim. final_obs holds the last
    // observation of an episode that ended this step (obs then holds the new one).
    void step(const float* actions, float* obs, float* rewards, std::uint8_t* dones,
              float* final_obs) {
        for (int i = 0; i < size(); ++i) {
            rewards[i] = 0.0f;
            dones[i] = 0;
            if (!finished_[i]) {
                const auto r = sims_[i].step(actions[2 * i], actions[2 * i + 1]);
                rewards[i] = static_cast<float>(r.reward);
                dones[i] = r.done;
                if (r.done) {
                    last_stats_[i] = sims_[i].stats();
                    write(sims_[i].observe(), final_obs, i);
                    if (auto_reset_) sims_[i].reset(draw(i), pickers_[i].next());
                    else finished_[i] = true;
                }
            }
            write(sims_[i].observe(), obs, i);
        }
    }

    void observe(float* obs) const {
        for (int i = 0; i < size(); ++i) write(sims_[i].observe(), obs, i);
    }

    const Simulator& at(int i) const { return sims_.at(i); }
    const EpisodeStats& last_stats(int i) const { return last_stats_.at(i); }

private:
    const Config& draw(int i) {
        return configs_[static_cast<std::size_t>(pickers_[i].uniform() * configs_.size())];
    }
    static void write(const Observation& o, float* out, int i) {
        std::copy(o.begin(), o.end(), out + static_cast<std::size_t>(i) * kObsDim);
    }

    std::vector<Config> configs_;
    std::vector<Rng> pickers_;
    std::vector<Simulator> sims_;
    std::vector<bool> finished_;
    std::vector<EpisodeStats> last_stats_;
    bool auto_reset_;
};

}  // namespace mm
