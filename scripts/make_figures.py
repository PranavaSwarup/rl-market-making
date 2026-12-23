"""Draws every figure and LaTeX table in the paper from the CSV files in results/."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mmrl import Simulator  # noqa: E402
from mmrl.calibrate import load_baselines  # noqa: E402
from mmrl.evaluate import eval_seed  # noqa: E402
from mmrl.presets import LATENCIES, REGIMES, SEEDS, make_config  # noqa: E402
from mmrl.train import load  # noqa: E402

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
# Colour says which controller, line style says whether the shield is on.
STYLE = {
    "Fixed": (GRAY, "--", "s"),
    "AS": (BLUE, "--", "o"),
    "AS+shield": (BLUE, "-", "o"),
    "PPO": (ORANGE, "--", "^"),
    "PPO+shield": (ORANGE, "-", "^"),
    "SAC": (AQUA, "--", "D"),
    "SAC+shield": (AQUA, "-", "D"),
}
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
        mean, sd = g.mean().loc[list(LATENCIES)], g.std().loc[list(LATENCIES)]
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
        # Fixed is off the scale once markets turn toxic; the table carries its numbers.
        for ax, regime in zip(axes, REGIMES):
            latency_lines(ax, grid[grid.regime == regime], metric,
                          [s for s in STYLE if s != "Fixed"])
            ax.set_title(TITLES[regime], loc="left")
            ax.axhline(0, color=MUTED, linewidth=0.8)
        axes[0].set_ylabel(ylabel)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6,
                   bbox_to_anchor=(0.5, -0.13))
        fig.tight_layout()
        save(fig, name)


def figure_shield(df):
    styles = {"No shield": (GRAY, "--", "s"), "Position-only": (ORANGE, "-", "^"),
              "In-flight (ours)": (BLUE, "-", "o")}
    df = df.assign(label=df["shield"].map(dict(zip(("none", "position", "inflight"), styles))))
    toxic = df[df.regime == "ood"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, metric, title in zip(axes, ("worst_inventory", "pnl", "cvar95"),
                                 ("Worst |inventory| (lots)", "Mean P&L", "CVaR95 loss")):
        latency_lines(ax, toxic, metric, styles, styles)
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
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.3))
    for row, tau in enumerate((0, 5)):
        for ax, regime in zip(axes[row], ("calm", "toxic", "ood")):
            pick = lambda d: d[(d.regime == regime) & (d.latency == tau)]  # noqa: E731
            for shield, line in (("none", "--"), ("inflight", "-")):
                d = pick(frontier[frontier.shield == shield]).copy()
                d["gamma"] = d.controller.str[3:].astype(float)
                m = d.groupby("gamma")[["cvar95", "pnl"]].mean()
                ax.plot(m.cvar95, m.pnl, color=BLUE, linestyle=line, marker="o", markersize=3.5,
                        linewidth=1.2, label="AS, all $\\gamma$" + (" + shield" if line == "-" else ""))
            for label in ("PPO", "PPO+shield", "SAC", "SAC+shield"):
                d = pick(grid[grid.label == label])
                colour, line, marker = STYLE[label]
                ax.scatter(d.cvar95.mean(), d.pnl.mean(), s=42, marker=marker, zorder=5,
                           facecolor=colour if line == "-" else "white", edgecolor=colour,
                           linewidth=1.4, label=label)
            ax.set_title(f"{TITLES[regime]}, latency {tau}", loc="left", fontsize=8)
            if row:
                ax.set_xlabel("CVaR95 loss")
        axes[row][0].set_ylabel("Mean P&L")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=6,
               bbox_to_anchor=(0.5, -0.05), columnspacing=1.0, handletextpad=0.4)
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
    """One toxic episode, same market, with and without the shield."""
    seed, tau = eval_seed(3), 5
    policy = load("ppo", 0)
    runs = [("No shield", "none", GRAY, "--"), ("In-flight shield", "inflight", BLUE, "-")]
    traces = [(n, trace(policy, s, "toxic", tau, seed), c, ls) for n, s, c, ls in runs]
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
    axes[1].legend(loc="best", fontsize=7)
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
        stoikov = np.clip(load_baselines()["as"](obs), 0.5, None)
        learned = np.clip(np.stack([load("ppo", s)(obs) for s in SEEDS]), 0.5, None)
        ax.plot(q, stoikov[:, 1], color=BLUE, label="AS")
        ax.plot(q, -stoikov[:, 0], color=BLUE)
        ax.plot(q, learned[..., 1].mean(0), color=ORANGE, label="PPO")
        ax.plot(q, -learned[..., 0].mean(0), color=ORANGE)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(f"Latency {tau}", loc="left", fontsize=8)
        ax.set_xlabel("Inventory (lots)")
        ax.set_ylim(-8, 8)
    axes[0].set_ylabel("Quote minus mid (ticks)")
    axes[0].legend(fontsize=7, loc="upper right")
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
        ax.set_ylim(-600, 300)
        ax.legend()
    axes[0].set_ylabel("Training P&L per episode")
    fig.tight_layout()
    save(fig, "learning")


def pm(values, digits=0):
    return f"{values.mean():.{digits}f}\\,$\\pm$\\,{values.std():.{digits}f}"


def write_table(name, header, rows, columns):
    TABLES.mkdir(parents=True, exist_ok=True)
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    (TABLES / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n"
        "\\bottomrule\n\\end{tabular}\n")


def table_main(grid):
    """Mean over latencies would hide the story, so show no latency and 5 steps."""
    rows = []
    for regime in REGIMES:
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{TITLES[regime]}}}}} \\\\")
        for label in STYLE:
            cells = [label]
            for tau in (0, 5):
                d = grid[(grid.regime == regime) & (grid.latency == tau) & (grid.label == label)]
                cells += [pm(d.pnl), pm(d.cvar95), pm(d.mean_abs_inventory, 1),
                          f"{100 * d.violation_rate.mean():.1f}"]
            rows.append(" & ".join(cells))
        rows.append("\\addlinespace")
    header = (r" & \multicolumn{4}{c}{Latency 0} & \multicolumn{4}{c}{Latency 5} \\"
              "\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
              r"Controller & P\&L & CVaR95 & $E|q|$ & Viol.\,\% & P\&L & CVaR95 & $E|q|$ & Viol.\,\%")
    write_table("main", header, rows[:-1], "lrrrrrrrr")


def table_policy_ablation(df):
    names = {"ppo": "PPO (full)", "ppo_blind": "Latency-blind", "ppo_nominal": "Calm-trained"}
    rows = []
    for key, name in names.items():
        cells = [name]
        for regime, tau in (("calm", 0), ("toxic", 0), ("toxic", 5), ("ood", 5)):
            d = df[(df.controller == key) & (df.regime == regime) & (df.latency == tau)]
            cells += [f"{d.pnl.mean():.0f}", f"{d.cvar95.mean():.0f}"]
        rows.append(" & ".join(cells))
    header = (r" & \multicolumn{2}{c}{Calm, 0} & \multicolumn{2}{c}{Toxic, 0} & "
              r"\multicolumn{2}{c}{Toxic, 5} & \multicolumn{2}{c}{OOD, 5} \\" "\n"
              r"Policy & P\&L & CVaR & P\&L & CVaR & P\&L & CVaR & P\&L & CVaR")
    write_table("policy_ablation", header, rows, "lrrrrrrrr")


def table_nse(df):
    rows = []
    for label in df.label.unique():
        cells = [label.replace("&", "\\&")]
        for regime in ("calm", "volatile", "toxic"):
            d = df[(df.label == label) & (df.regime == regime) & (df.latency == 0)]
            cells += [pm(d.pnl), f"{d.maker_lots.mean():.0f}"]
        rows.append(" & ".join(cells))
    header = (r" & \multicolumn{2}{c}{Calm} & \multicolumn{2}{c}{Volatile} & "
              r"\multicolumn{2}{c}{Toxic} \\" "\n"
              r"Controller & P\&L & Lots & P\&L & Lots & P\&L & Lots")
    write_table("nse", header, rows, "lrrrrrr")


def main():
    read = lambda name: pd.read_csv(f"results/{name}.csv")  # noqa: E731
    grid = read("grid")
    figure_latency(grid)
    figure_shield(read("shield_ablation"))
    figure_frontier(read("frontier"), grid)
    figure_episode()
    figure_policy()
    figure_learning()
    table_main(grid)
    table_policy_ablation(read("policy_ablation"))
    table_nse(read("nse"))
    print(json.dumps(sorted(p.name for p in FIGURES.glob("*.pdf"))))


if __name__ == "__main__":
    main()
