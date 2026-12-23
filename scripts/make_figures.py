"""Draws every figure and LaTeX table in the paper from the CSV files in results/."""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mmrl import Simulator  # noqa: E402
from mmrl.calibrate import load_baselines  # noqa: E402
from mmrl.evaluate import cvar_loss, paired_bootstrap  # noqa: E402
from mmrl.presets import LATENCIES, REGIMES, SEEDS, make_config  # noqa: E402
from mmrl.train import load  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Colour says which controller, line style says whether the shield is on.
STYLE = {
    "AS": (GRAY, "--", "s"),
    "AS-flow": (BLUE, "--", "o"),
    "AS-flow+shield": (BLUE, "-", "o"),
    "PPO": (ORANGE, "--", "^"),
    "PPO+shield": (ORANGE, "-", "^"),
    "SAC": (AQUA, "--", "D"),
    "SAC+shield": (AQUA, "-", "D"),
}
LABELS = ("Fixed", "Fixed+shield", "AS", "AS+shield", "AS-stat", "AS-stat+shield", "AS-flow",
          "AS-flow+shield", "PPO", "PPO+shield", "SAC", "SAC+shield")
TITLES = {"calm": "Calm", "volatile": "Volatility spikes", "toxic": "Toxic bursts",
          "ood": "Out of distribution"}
FIGURES = Path("paper/figures")
TABLES = Path("paper/tables")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
    "axes.labelcolor": MUTED, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "axes.titlesize": 9, "axes.titleweight": "bold", "lines.linewidth": 1.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 200,
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def latency_lines(ax, df, metric, labels, styles=STYLE):
    x = np.arange(len(LATENCIES))  # evenly spaced so 0, 1 and 3 do not crowd together
    for label in labels:
        g = df[df.label == label].groupby("latency")[metric]
        mean, sd = g.mean().loc[list(LATENCIES)], g.std().fillna(0).loc[list(LATENCIES)]
        colour, line, marker = styles[label]
        ax.errorbar(x, mean, yerr=sd, color=colour, linestyle=line, marker=marker, markersize=5,
                    markeredgecolor="white", markeredgewidth=0.7, elinewidth=0.8, label=label)
    ax.set_xticks(x, LATENCIES)
    ax.set_xlabel("Latency (steps)")
    ax.grid(axis="x", visible=False)


def figure_latency(grid):
    for metric, ylabel, name in (("cvar95", "CVaR95 loss (tick-lots)", "cvar_latency"),
                                 ("pnl", "Mean P&L (tick-lots)", "pnl_latency")):
        fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.5))
        for ax, regime in zip(axes, REGIMES):
            latency_lines(ax, grid[grid.regime == regime], metric, STYLE)
            ax.set_title(TITLES[regime], loc="left")
            ax.axhline(0, color=MUTED, linewidth=0.8)
        axes[0].set_ylabel(ylabel)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=7,
                   bbox_to_anchor=(0.5, -0.13))
        fig.tight_layout()
        save(fig, name)


def figure_shield(df):
    styles = {"No shield": (GRAY, "--", "s"), "Position-only": (ORANGE, "-", "^"),
              "In-flight (ours)": (BLUE, "-", "o")}
    names = {"none/full": "No shield", "position/hard": "Position-only",
             "inflight/hard": "In-flight (ours)"}
    df = df[(df.regime == "ood") & df.label.isin(names)]
    df = df.assign(label=df.label.map(names))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, metric, title in zip(axes, ("worst_inventory", "pnl", "cvar95"),
                                 ("Worst |inventory| (lots)", "Mean P&L", "CVaR95 loss")):
        latency_lines(ax, df, metric, styles, styles)
        ax.set_title(title, loc="left")
    axes[0].axhline(20, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)))
    axes[0].set_yscale("log")
    axes[0].set_yticks([20, 50, 100, 200], ["20 (cap)", "50", "100", "200"])
    axes[0].minorticks_off()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.11))
    fig.tight_layout()
    save(fig, "shield_ablation")


def figure_frontier(frontier, grid):
    """Unshielded controllers only: P&L against tail loss at every analytical setting."""
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.3))
    kinds = {"gamma": ("AS textbook, all $\\gamma$", GRAY), "skew": ("AS stationary, all skews", BLUE)}
    for row, tau in enumerate((0, 5)):
        for ax, regime in zip(axes[row], ("calm", "toxic", "ood")):
            points = frontier[(frontier.regime == regime) & (frontier.latency == tau)]
            for kind, (name, colour) in kinds.items():
                d = points[points.label.str.startswith(kind)]
                ax.plot(d.cvar95, d.pnl, color=colour, marker="o", markersize=3.5, linewidth=1.2,
                        label=name)
            for label, colour, marker in (("AS-flow", BLUE, "*"), ("PPO", ORANGE, "^"),
                                          ("SAC", AQUA, "D")):
                d = grid[(grid.label == label) & (grid.regime == regime) & (grid.latency == tau)]
                ax.errorbar(d.cvar95.mean(), d.pnl.mean(), xerr=d.cvar95.std(ddof=0),
                            yerr=d.pnl.std(ddof=0), color=colour, marker=marker,
                            markersize=10 if marker == "*" else 6.5, markeredgecolor="white",
                            elinewidth=0.9, linestyle="none", zorder=5, label=label)
            # Very small risk aversion loses far more than anything else shown.
            shown = pd.concat([points[points.label.str.startswith("skew")],
                               grid[grid.label.isin(["PPO", "SAC", "AS-flow"])
                                    & (grid.regime == regime) & (grid.latency == tau)]])
            for get, setter in (("cvar95", ax.set_xlim), ("pnl", ax.set_ylim)):
                low, high = shown[get].min(), shown[get].max()
                setter(low - 0.12 * (high - low), high + 0.12 * (high - low))
            ax.set_title(f"{TITLES[regime]}, latency {tau}", loc="left", fontsize=8)
            if row:
                ax.set_xlabel("CVaR95 loss (lower is better)")
        axes[row][0].set_ylabel("Mean P&L")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.05), columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout()
    save(fig, "frontier")


def trace(policy, shield, regime, tau, seed):
    sim = Simulator(make_config(regime, tau, shield), seed)
    rows, done = [], False
    while not done:
        bid, ask = policy(sim.observe()[None])[0]
        _, done = sim.step(float(bid), float(ask))
        rows.append((sim.mid, sim.inventory, sim.wealth, sim.burst_direction))
    return np.array(rows, dtype=float)


def figure_episode():
    """One out-of-distribution episode, chosen to show the shield at work."""
    seed, tau = 1_000_003, 5
    policy = load("ppo", 0)
    runs = [("No shield", "none", GRAY, "--"), ("In-flight shield", "inflight", BLUE, "-")]
    traces = [(n, trace(policy, s, "ood", tau, seed), c, ls) for n, s, c, ls in runs]
    fig, axes = plt.subplots(3, 1, figsize=(3.5, 3.7), sharex=True)
    mid = traces[0][1][:, 0]
    axes[0].plot(mid - mid[0], color=INK, linewidth=1)
    for name, t, colour, line in traces:
        axes[1].plot(t[:-1, 1], color=colour, linestyle=line, linewidth=1.2, label=name)
        axes[2].plot(t[:, 2], color=colour, linestyle=line, linewidth=1.2)
    for ax in axes:
        burst = traces[0][1][:, 3] != 0
        ax.fill_between(np.arange(len(burst)), 0, 1, where=burst, color=ORANGE, alpha=0.18,
                        linewidth=0, transform=ax.get_xaxis_transform())
    for cap in (20, -20):
        axes[1].axhline(cap, color=MUTED, linewidth=1, linestyle=(0, (5, 3)))
    for ax, title in zip(axes, ("Mid-price move (ticks); toxic bursts shaded",
                                "Inventory (lots); dashed lines mark the cap",
                                "Wealth (tick-lots)")):
        ax.set_title(title, loc="left", fontsize=8)
    axes[1].set_yscale("symlog", linthresh=20)
    axes[1].set_yticks([-100, -20, 0, 20, 100], ["-100", "-20", "0", "20", "100"])
    axes[2].legend(*axes[1].get_legend_handles_labels(), loc="best", fontsize=7)
    axes[2].set_xlabel("Step")
    fig.tight_layout()
    save(fig, "episode")


def figure_policy():
    """Quotes as a function of inventory: the closed form against the learned policy."""
    q = np.arange(-15, 16)
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.1), sharey=True)
    for ax, tau in zip(axes, (0, 5)):
        base = Simulator(make_config("calm", tau), 0).observe()
        base[7], base[14] = 0.5, tau / 10  # half the episode left
        obs = np.repeat(base[None], len(q), 0)
        obs[:, 6] = q / 20
        stoikov = np.clip(load_baselines()["as_stationary"](obs), 0.5, None)
        learned = np.clip(np.stack([load("ppo", s)(obs) for s in SEEDS]), 0.5, None)
        ax.plot(q, stoikov[:, 1], color=BLUE, label="AS-stat")
        ax.plot(q, -stoikov[:, 0], color=BLUE)
        ax.plot(q, learned[..., 1].mean(0), color=ORANGE, label="PPO")
        ax.plot(q, -learned[..., 0].mean(0), color=ORANGE)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(f"Latency {tau}", loc="left", fontsize=8)
        ax.set_xlabel("Inventory (lots)")
        ax.set_ylim(-8, 8)
    axes[0].set_ylabel("Quote minus mid (ticks)")
    axes[1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    save(fig, "policy")


def figure_learning():
    curves = pd.concat(pd.read_csv(p) for p in Path("results/models").glob("*_curve.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for ax, algorithm in zip(axes, ("ppo", "sac")):
        for name, line in ((algorithm, "--"), (f"{algorithm}_shield", "-")):
            d = curves[curves.variant == name].copy()
            d["bin"] = (d.steps / 1e5).round() / 10
            g = d.groupby("bin").pnl
            colour = ORANGE if algorithm == "ppo" else AQUA
            ax.plot(g.mean(), color=colour, linestyle=line,
                    label="with shield" if line == "-" else "no shield")
            if line == "-":
                ax.fill_between(g.mean().index, g.mean() - g.std(), g.mean() + g.std(),
                                color=colour, alpha=0.12, linewidth=0)
        ax.set_title(algorithm.upper(), loc="left")
        ax.set_xlabel("Training steps (millions)")
        ax.set_ylim(-60, 220)
        ax.legend()
    axes[0].set_ylabel("Training P&L per episode")
    fig.tight_layout()
    save(fig, "learning")


def write_table(name, header, rows, columns):
    TABLES.mkdir(parents=True, exist_ok=True)
    # A hyphen before a digit is a minus sign.
    rows = [r if r.startswith("\\") else re.sub(r"(?<=[ \[{])-(?=\d)", "$-$", r) + r" \\"
            for r in rows]
    body = "\n".join(rows)
    (TABLES / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n"
        "\\bottomrule\n\\end{tabular}\n")


def table_main(grid):
    cells = [(r, tau) for r in REGIMES for tau in (0, 5)]
    rows = []
    for label in LABELS:
        line = [label]
        for regime, tau in cells:
            d = grid[(grid.label == label) & (grid.regime == regime) & (grid.latency == tau)]
            line += [f"{d.pnl.mean():.0f}", f"{d.cvar95.mean():.0f}"]
        rows.append(" & ".join(line))
        if label.endswith("+shield") and label != LABELS[-1]:
            rows.append("\\addlinespace[2pt]")
    regimes = " & ".join(f"\\multicolumn{{4}}{{c}}{{{TITLES[r]}}}" for r in REGIMES)
    lat = " & ".join(f"\\multicolumn{{2}}{{c}}{{$\\tau={tau}$}}" for _, tau in cells)
    rules = "".join(f"\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(4))
    header = (f" & {regimes} \\\\\n{rules}\n & {lat} \\\\\nController"
              + r" & P\&L & CVaR" * len(cells))
    write_table("main", header, rows, "l" + "rr" * len(cells))


def table_comparisons(grid):
    """Paired differences averaged over the five latencies, with bootstrap intervals."""
    pnl = np.load("results/grid_pnl.npz")["pnl"]

    def block(label, regime):  # (training seeds, latencies, episodes)
        d = grid[(grid.label == label) & (grid.regime == regime)]
        return np.stack([pnl[d[d.seed == s].sort_values("latency").index]
                         for s in sorted(d.seed.unique())])

    pairs = [("AS-stat", "AS"), ("PPO", "AS-flow"), ("SAC", "AS-flow"),
             ("PPO+shield", "AS-flow+shield"), ("SAC+shield", "AS-flow+shield"),
             ("AS-flow+shield", "AS-flow"), ("PPO+shield", "PPO"), ("SAC+shield", "SAC")]
    rows, records = [], []
    for a, b in pairs:
        line = [f"{a} vs {b}"]
        for metric, statistic, sign in (("P&L", np.mean, 1),
                                        ("CVaR", lambda x: np.mean(cvar_loss(x)), -1)):
            for regime in REGIMES:
                point, low, high = paired_bootstrap(block(a, regime), block(b, regime), statistic)
                clear = "better" if min(sign * low, sign * high) > 0 else (
                    "worse" if max(sign * low, sign * high) < 0 else "unclear")
                records.append(dict(a=a, b=b, metric=metric, regime=regime, difference=point,
                                    low=low, high=high, verdict=clear))
                text = f"{point:+.0f} [{low:.0f}, {high:.0f}]"
                line.append(f"\\textbf{{{text}}}" if clear == "better" else
                            f"\\textit{{{text}}}" if clear == "worse" else text)
        rows += [" & ".join([line[0], r"P\&L"] + line[1:5]), " & ".join(["", "CVaR"] + line[5:]),
                 "\\addlinespace[2pt]"]
    pd.DataFrame(records).to_csv("results/comparisons.csv", index=False)
    header = " & & " + " & ".join(TITLES[r] for r in REGIMES)
    write_table("comparisons", header, rows[:-1], "llrrrr")


def table_shield(df):
    names = {"none/full": "No shield", "position/hard": "Position-only, hard check",
             "inflight/hard": "In-flight, hard check", "position/full": "Position-only, full",
             "inflight/full": "In-flight, full"}
    rows = []
    for key, name in names.items():
        line = [name]
        for tau in (5, 10):
            d = df[(df.label == key) & (df.regime == "ood") & (df.latency == tau)]
            line += [f"{d.worst_inventory.max():.0f}", f"{100 * d.violation_rate.mean():.2f}",
                     f"{d.cvar95.mean():.0f}"]
        rows.append(" & ".join(line))
    header = (" & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$\\tau={t}$}}" for t in (5, 10))
              + " \\\\\n" + r"Shield" + r" & $\max|q|$ & Viol.\,\% & CVaR" * 2)
    write_table("shield", header, rows, "l" + "rrr" * 2)


def table_policy_ablation(df):
    names = {"ppo": "PPO (full)", "ppo_blind": "Latency-blind", "ppo_nominal": "Calm-trained"}
    rows = []
    for key, name in names.items():
        line = [name]
        for regime, tau in (("calm", 0), ("toxic", 0), ("toxic", 5), ("ood", 5)):
            d = df[(df.controller == key) & (df.regime == regime) & (df.latency == tau)]
            line += [f"{d.pnl.mean():.0f}", f"{d.cvar95.mean():.0f}"]
        rows.append(" & ".join(line))
    header = (r" & \multicolumn{2}{c}{Calm, 0} & \multicolumn{2}{c}{Toxic, 0} & "
              r"\multicolumn{2}{c}{Toxic, 5} & \multicolumn{2}{c}{OOD, 5} \\" "\n"
              r"Policy & P\&L & CVaR & P\&L & CVaR & P\&L & CVaR & P\&L & CVaR")
    write_table("policy_ablation", header, rows, "lrrrrrrrr")


def table_nse(df):
    rows = []
    for label in df.label.unique():
        line = [label]
        for regime in ("calm", "volatile", "toxic"):
            d = df[(df.label == label) & (df.regime == regime) & (df.latency == 0)]
            line += [f"{d.pnl.mean():.0f}", f"{d.maker_lots.mean():.0f}"]
        rows.append(" & ".join(line))
    header = (r" & \multicolumn{2}{c}{Calm} & \multicolumn{2}{c}{Volatile} & "
              r"\multicolumn{2}{c}{Toxic} \\" "\n"
              r"Controller & P\&L & Lots & P\&L & Lots & P\&L & Lots")
    write_table("nse", header, rows, "lrrrrrr")


def table_replay(df):
    """Zero-shot replay of one real day. Intervals resample the test windows."""
    windows = df.groupby(["label", "latency", "window"]).pnl.mean()
    rows = []
    for label in ("Fixed", "Fixed+shield", "AS", "AS-stat", "AS-flow", "PPO", "PPO+shield", "SAC",
                  "SAC+shield"):
        line = [label]
        for tau in (0, 5, 10):
            x = windows.loc[(label, tau)].to_numpy()
            draws = np.random.default_rng(0).integers(0, len(x), (5000, len(x)))
            low, high = np.percentile(x[draws].mean(1), (2.5, 97.5))
            line.append(f"{round(x.mean())} [{low:.0f}, {high:.0f}]")
        worst = df[(df.label == label) & (df.latency == 10)].max_abs_inventory.max()
        rows.append(" & ".join([*line, f"{worst:.0f}"]))
    header = (r" & \multicolumn{3}{c}{Mean P\&L per window} & $\max|q|$ \\" "\n"
              r"Controller & $\tau=0$ & $\tau=5$ & $\tau=10$ & $\tau=10$")
    write_table("replay", header, rows, "lrrrr")


def numbers():
    """Constants quoted in the text, so the prose cannot drift from the results."""
    cal = json.loads(Path("results/calibration.json").read_text())
    bench = json.loads(Path("results/benchmark.json").read_text())
    none, shield = cal["none"], cal["inflight"]
    macros = {
        "numSteps": f"{bench['steps_per_second'] / 1000:.0f}{{,}}000",
        "numNs": f"{bench['ns_per_step'] / 1000:.1f}",
        "numOps": f"{bench['book_ops_per_second'] / 1e6:.1f}",
        "calSigma": f"{cal['market']['sigma']:.3f}", "calK": f"{cal['market']['k']:.2f}",
        "calGammaNone": none["as_textbook"]["gamma"],
        "calGammaShield": shield["as_textbook"]["gamma"],
        "calOffset": none["fixed"]["offset"],
        "calStatGamma": none["as_stationary"]["gamma"], "calStatSkew": none["as_stationary"]["skew"],
        "calFlowGamma": none["as_flow"]["gamma"], "calFlowSkew": none["as_flow"]["skew"],
        "calFlowFlow": none["as_flow"]["flow_skew"],
        "calStatSkewShield": shield["as_stationary"]["skew"],
        "calFlowSkewShield": shield["as_flow"]["skew"],
        "calFlowFlowShield": shield["as_flow"]["flow_skew"],
    }
    Path("paper/numbers.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))


def main():
    read = lambda name: pd.read_csv(f"results/{name}.csv")  # noqa: E731
    grid = read("grid")
    figure_latency(grid)
    figure_shield(read("shield_ablation"))
    figure_frontier(read("frontier"), grid)
    figure_episode()
    figure_policy()
    figure_learning()
    numbers()
    table_main(grid)
    table_comparisons(grid)
    table_shield(read("shield_ablation"))
    table_policy_ablation(read("policy_ablation"))
    table_nse(read("nse"))
    table_replay(read("replay"))
    print(json.dumps(sorted(p.name for p in FIGURES.glob("*.pdf"))))


if __name__ == "__main__":
    main()
