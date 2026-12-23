#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "mm/order_book.hpp"
#include "mm/simulator.hpp"
#include "mm/vec_simulator.hpp"

namespace py = pybind11;
using namespace mm;

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++20 limit order book and market-making simulator";
    m.attr("OBS_DIM") = kObsDim;

    py::enum_<Side>(m, "Side").value("Buy", Side::Buy).value("Sell", Side::Sell);
    py::enum_<Owner>(m, "Owner").value("Background", Owner::Background).value("Agent", Owner::Agent);
    py::enum_<ShieldMode>(m, "ShieldMode")
        .value("Off", ShieldMode::None)
        .value("PositionOnly", ShieldMode::PositionOnly)
        .value("InFlight", ShieldMode::InFlight);

    py::class_<Fill>(m, "Fill")
        .def_readonly("maker_id", &Fill::maker_id)
        .def_readonly("price", &Fill::price)
        .def_readonly("qty", &Fill::qty)
        .def_readonly("taker_side", &Fill::taker_side)
        .def_readonly("maker_owner", &Fill::maker_owner)
        .def_readonly("taker_owner", &Fill::taker_owner);

    py::class_<OrderBook>(m, "OrderBook")
        .def(py::init<>())
        .def("add_limit",
             [](OrderBook& b, Side s, Price p, Qty q, Owner o) {
                 std::vector<Fill> fills;
                 const OrderId id = b.add_limit(s, p, q, o, fills);
                 return std::make_pair(id, fills);
             },
             py::arg("side"), py::arg("price"), py::arg("qty"), py::arg("owner") = Owner::Background)
        .def("market",
             [](OrderBook& b, Side s, Qty q, Owner o) {
                 std::vector<Fill> fills;
                 b.market(s, q, o, fills);
                 return fills;
             },
             py::arg("side"), py::arg("qty"), py::arg("owner") = Owner::Background)
        .def("cancel", &OrderBook::cancel)
        .def("best", &OrderBook::best)
        .def("depth", &OrderBook::depth)
        .def("consistent", &OrderBook::consistent)
        .def_property_readonly("operations", &OrderBook::operations);

    auto config = py::class_<Config>(m, "Config").def(py::init<>());
    py::list names;
#define FIELD(name) config.def_readwrite(#name, &Config::name); names.append(#name)
    FIELD(horizon); FIELD(latency); FIELD(sigma); FIELD(tail_df); FIELD(half_spread);
    FIELD(levels); FIELD(depth); FIELD(refill); FIELD(churn); FIELD(noise_rate);
    FIELD(noise_size); FIELD(spike_prob); FIELD(spike_len); FIELD(spike_sigma_mult);
    FIELD(spike_depth_mult); FIELD(spike_extra_half_spread); FIELD(burst_prob);
    FIELD(burst_len); FIELD(burst_lead); FIELD(burst_drift); FIELD(burst_rate);
    FIELD(burst_size); FIELD(burst_depth_mult); FIELD(maker_fee); FIELD(taker_fee);
    FIELD(sell_tax); FIELD(order_size); FIELD(q_max); FIELD(min_offset); FIELD(max_offset);
    FIELD(eta); FIELD(shield); FIELD(soft_fraction); FIELD(tight_offset);
    FIELD(drawdown_window); FIELD(drawdown_limit); FIELD(cooldown); FIELD(markout_horizon);
#undef FIELD
    m.attr("CONFIG_FIELDS") = names;

    const auto stats_dict = [](const EpisodeStats& s) {
        py::dict d;
        d["pnl"] = s.pnl;
        d["objective"] = s.objective;
        d["max_drawdown"] = s.max_drawdown;
        d["mean_abs_inventory"] = s.mean_abs_inventory;
        d["max_abs_inventory"] = s.max_abs_inventory;
        d["violation_rate"] = s.violation_rate;
        d["maker_lots"] = s.maker_lots;
        d["taker_lots"] = s.taker_lots;
        d["fees"] = s.fees;
        d["spread_capture"] = s.spread_capture;
        d["markout"] = s.markout;
        d["toxic_share"] = s.toxic_share;
        d["emergencies"] = s.emergencies;
        d["latency"] = s.latency;
        return d;
    };
    const auto obs_array = [](const Simulator& s) {
        const Observation o = s.observe();
        return py::array_t<float>(kObsDim, o.data());
    };

    py::class_<Simulator>(m, "Simulator")
        .def(py::init<const Config&, std::uint64_t>(), py::arg("config"), py::arg("seed") = 0)
        .def("reset", [](Simulator& s, const Config& c, std::uint64_t seed) { s.reset(c, seed); })
        .def("replay",
             [](Simulator& s, const Config& c, std::shared_ptr<Tape> tape, std::size_t start) {
                 s.reset(c, 0, std::move(tape), start);
             },
             py::arg("config"), py::arg("tape"), py::arg("start") = 0)
        .def("step",
             [](Simulator& s, double bid, double ask) {
                 const auto r = s.step(bid, ask);
                 return std::make_pair(r.reward, r.done);
             },
             py::arg("bid_offset"), py::arg("ask_offset"))
        .def("observe", obs_array)
        .def("stats", [stats_dict](const Simulator& s) { return stats_dict(s.stats()); })
        .def("reseed_future", &Simulator::reseed_future)
        .def("exposure",
             [](const Simulator& s) {
                 const Exposure e = s.exposure();
                 return py::make_tuple(e.inventory, e.buys_out, e.sells_out);
             })
        .def_property_readonly("time", &Simulator::time)
        .def_property_readonly("mid", &Simulator::mid)
        .def_property_readonly("inventory", &Simulator::inventory)
        .def_property_readonly("cash", &Simulator::cash)
        .def_property_readonly("fees", &Simulator::fees)
        .def_property_readonly("wealth", &Simulator::wealth)
        .def_property_readonly("hidden_price", &Simulator::hidden_price)
        .def_property_readonly("burst_direction", &Simulator::burst_direction)
        .def_property_readonly("last_fills", &Simulator::last_fills)
        .def_property_readonly("resting_quotes", &Simulator::resting_quotes)
        .def_property_readonly("operations", &Simulator::operations)
        .def_property_readonly("book_consistent",
                               [](const Simulator& s) { return s.book().consistent(); });

    py::class_<Tape, std::shared_ptr<Tape>>(m, "Tape")
        .def(py::init<>())
        .def("append",
             [](Tape& tape, const std::vector<std::tuple<Side, Price, Qty>>& levels,
                const std::vector<std::pair<Side, Qty>>& orders) {
                 Tape::Step step;
                 for (const auto& [side, price, qty] : levels) step.levels.push_back({side, price, qty});
                 for (const auto& [side, qty] : orders) step.orders.push_back({side, qty, false});
                 tape.steps.push_back(std::move(step));
             },
             py::arg("levels"), py::arg("orders"))
        .def("__len__", [](const Tape& t) { return t.steps.size(); });

    py::class_<VecSimulator>(m, "VecSimulator")
        .def(py::init<std::vector<Config>, int, std::uint64_t, bool>(), py::arg("configs"),
             py::arg("n"), py::arg("seed"), py::arg("auto_reset") = true)
        .def(py::init<const Config&, std::shared_ptr<Tape>, const std::vector<std::size_t>&>(),
             py::arg("config"), py::arg("tape"), py::arg("starts"))
        .def("__len__", &VecSimulator::size)
        .def("step",
             [](VecSimulator& v, const FloatArray& actions) {
                 const py::ssize_t n = v.size();
                 if (actions.ndim() != 2 || actions.shape(0) != n || actions.shape(1) != 2)
                     throw py::value_error("actions must have shape (n, 2)");
                 py::array_t<float> obs({n, py::ssize_t{kObsDim}});
                 py::array_t<float> final_obs({n, py::ssize_t{kObsDim}});
                 py::array_t<float> rewards(n);
                 py::array_t<std::uint8_t> dones(n);
                 const float* a = actions.data();
                 float *o = obs.mutable_data(), *f = final_obs.mutable_data(),
                       *r = rewards.mutable_data();
                 std::uint8_t* d = dones.mutable_data();
                 {
                     py::gil_scoped_release release;
                     v.step(a, o, r, d, f);
                 }
                 return py::make_tuple(obs, rewards, dones, final_obs);
             })
        .def("observe",
             [](const VecSimulator& v) {
                 py::array_t<float> obs({py::ssize_t{v.size()}, py::ssize_t{kObsDim}});
                 v.observe(obs.mutable_data());
                 return obs;
             })
        .def("inventories",
             [](const VecSimulator& v) {
                 py::array_t<double> out(v.size());
                 for (int i = 0; i < v.size(); ++i) out.mutable_at(i) = v.at(i).inventory();
                 return out;
             })
        .def("last_stats",
             [stats_dict](const VecSimulator& v, int i) { return stats_dict(v.last_stats(i)); });
}
