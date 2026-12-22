import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROPERTIES = ["viscosity", "density", "water_activity", "heat_capacity"]
LABELS = {
    "viscosity": r"$\eta$ (mPa s)",
    "density": r"$\rho$ (g cm$^{-3}$)",
    "water_activity": r"$A_w$",
    "heat_capacity": r"$C_p$ (J g$^{-1}$ K$^{-1}$)",
}
TITLES = {"viscosity": r"$\eta$", "density": r"$\rho$", "water_activity": r"$A_w$", "heat_capacity": r"$C_p$"}
SOLUTIONS = [("E1", 0.75), ("E1", 0.25), ("E2", 0.75), ("E2", 0.25)]
COLORS = {("E1", 0.75): "#1f4e79", ("E1", 0.25): "#6fa8dc", ("E2", 0.75): "#990000", ("E2", 0.25): "#e69138"}
MARKERS = {("E1", 0.75): "o", ("E1", 0.25): "s", ("E2", 0.75): "^", ("E2", 0.25): "D"}

plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "legend.fontsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def solution_label(electrolyte, x):
    return f"{electrolyte}, $x$ = {x:.2f}"


def panel_label(ax, letter):
    ax.text(-0.02, 1.04, f"({letter})", transform=ax.transAxes, va="bottom", ha="right", fontweight="bold")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join("figures", name), dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_measurements():
    a = pd.read_csv("data/measurements_viscosity_density_water_activity.csv")
    b = pd.read_csv("data/measurements_heat_capacity.csv")
    data = {
        "viscosity": a.rename(columns={"viscosity_mPa_s": "value", "viscosity_sd_mPa_s": "sd"}),
        "density": a.rename(columns={"density_g_cm3": "value"}).assign(sd=np.nan),
        "water_activity": a.rename(columns={"water_activity": "value", "water_activity_sd": "sd"}),
        "heat_capacity": b.rename(columns={"heat_capacity_J_g_K": "value"}).assign(sd=np.nan),
    }
    return {p: d[["electrolyte", "x", "T_C", "value", "sd"]] for p, d in data.items()}


def select(df, electrolyte, x):
    return df[(df["electrolyte"] == electrolyte) & np.isclose(df["x"], x)]


def figure_measurements(meas):
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    for ax, p, letter in zip(axs.flat, PROPERTIES, "abcd"):
        for s in SOLUTIONS:
            g = select(meas[p], *s)
            yerr = g["sd"] if g["sd"].notna().any() else None
            ax.errorbar(g["T_C"], g["value"], yerr=yerr, fmt=MARKERS[s] + "-", color=COLORS[s],
                        ms=5, lw=1, capsize=2, label=solution_label(*s))
        ax.set_xlabel(r"$T$ ($^\circ$C)")
        ax.set_ylabel(LABELS[p])
        panel_label(ax, letter)
    axs[0, 0].legend(frameon=False)
    save(fig, "fig1_experimental_data.png")


def figure_synthetic(meas):
    syn = pd.read_csv("results/synthetic_data.csv")
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, p, letter in zip(axs.flat, PROPERTIES, "abcd"):
        for electrolyte, color in [("E1", "#6f8fb0"), ("E2", "#c98b6b")]:
            g = syn[(syn["property"] == p) & (syn["electrolyte"] == electrolyte)]
            ax.scatter(g["T_C"], g["value"], s=6, c=color, alpha=0.35, edgecolors="none",
                       label="Synthetic " + electrolyte)
        for s in SOLUTIONS:
            g = select(meas[p], *s)
            ax.plot(g["T_C"], g["value"], MARKERS[s], color=COLORS[s], mec="k", mew=0.5, ms=6,
                    label=solution_label(*s))
        ax.set_xlabel(r"$T$ ($^\circ$C)")
        ax.set_ylabel(LABELS[p])
        panel_label(ax, letter)
    axs[0, 0].legend(frameon=False, fontsize=8, markerscale=1.5)
    save(fig, "fig2_synthetic_data.png")


def figure_pareto():
    fronts = pd.read_csv("results/pareto_fronts.csv")
    fig, axs = plt.subplots(2, 4, figsize=(14, 7), sharex=True)
    for j, p in enumerate(PROPERTIES):
        for i, electrolyte in enumerate(["E1", "E2"]):
            ax = axs[i, j]
            g = fronts[(fronts["property"] == p) & (fronts["electrolyte"] == electrolyte)].sort_values("complexity")
            ax.plot(g["complexity"], g["validation_loss"], "-o", color="#2e7d32", ms=4, lw=1)
            chosen = g[g["selected"] == 1]
            ax.plot(chosen["complexity"], chosen["validation_loss"], "o", ms=13, mfc="none", mec="#c00000", mew=2)
            ax.set_yscale("log")
            if i == 0:
                ax.set_title(TITLES[p])
            if i == 1:
                ax.set_xlabel("Complexity")
            if j == 0:
                ax.set_ylabel(electrolyte + " validation loss")
    save(fig, "fig3_pareto_fronts.png")


def figure_cross_validation():
    cv = pd.read_csv("results/cross_validation_predictions.csv")
    shown = [
        ("GPR + SR, refitted constants", "*", "#c00000", 70),
        ("SR on measurements", "o", "#7f7f7f", 30),
        ("MLR", "s", "#1f77b4", 28),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(9, 8.5))
    for ax, p, letter in zip(axs.flat, PROPERTIES, "abcd"):
        g = cv[(cv["property"] == p) & cv["method"].isin([m for m, _, _, _ in shown])]
        for method, marker, color, size in shown:
            h = g[g["method"] == method]
            ax.scatter(h["measured"], h["predicted"], marker=marker, c=color, s=size, alpha=0.85,
                       edgecolors="none", label=method)
        lo = min(g["measured"].min(), g["predicted"].min())
        hi = max(g["measured"].max(), g["predicted"].max())
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Measured " + LABELS[p])
        ax.set_ylabel("Predicted")
        panel_label(ax, letter)
    axs[0, 0].legend(frameon=False, loc="lower right")
    save(fig, "fig4_cv_parity.png")


def figure_expressions(meas):
    curves = pd.read_csv("results/expression_curves.csv")
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, p, letter in zip(axs.flat, PROPERTIES, "abcd"):
        for s in SOLUTIONS:
            c = select(curves[curves["property"] == p], *s)
            ax.fill_between(c["T_C"], c["lower95"], c["upper95"], color=COLORS[s], alpha=0.18, lw=0)
            ax.plot(c["T_C"], c["value"], color=COLORS[s], lw=1.5)
            g = select(meas[p], *s)
            ax.plot(g["T_C"], g["value"], MARKERS[s], color=COLORS[s], ms=5, label=solution_label(*s))
        ax.set_xlabel(r"$T$ ($^\circ$C)")
        ax.set_ylabel(LABELS[p])
        panel_label(ax, letter)
    axs[0, 0].legend(frameon=False)
    save(fig, "fig5_final_expressions.png")


def figure_stability_bands(meas):
    bands = pd.read_csv("results/stability_bands.csv")
    fig, axs = plt.subplots(2, 4, figsize=(14, 7), sharex="col")
    for j, p in enumerate(PROPERTIES):
        for i, constants in enumerate(["SR constants", "fitted constants"]):
            ax = axs[i, j]
            b = bands[(bands["property"] == p) & (bands["constants"] == constants)]
            for s in SOLUTIONS:
                c = select(b, *s)
                ax.fill_between(c["T_C"], c["p5"], c["p95"], color=COLORS[s], alpha=0.25, lw=0)
                ax.plot(c["T_C"], c["median"], color=COLORS[s], lw=1.2)
                g = select(meas[p], *s)
                ax.plot(g["T_C"], g["value"], MARKERS[s], color=COLORS[s], ms=4, label=solution_label(*s))
            if i == 1:
                ax.set_xlabel(r"$T$ ($^\circ$C)")
            if j == 0:
                ax.set_ylabel(("SR constants" if i == 0 else "Fitted constants") + "\n" + LABELS[p])
    axs[0, 0].legend(frameon=False, fontsize=8)
    save(fig, "fig6_stability_bands.png")


def figure_stability_size():
    spread = pd.read_csv("results/stability_spread.csv")
    sizes = sorted(spread["N_s"].unique())
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.5), sharey=True)
    for ax, p, letter in zip(axs.flat, PROPERTIES, "abcd"):
        for electrolyte in ["E1", "E2"]:
            for targets in ["posterior mean", "posterior draw"]:
                g = spread[(spread["property"] == p) & (spread["electrolyte"] == electrolyte)
                           & (spread["synthetic_targets"] == targets)].sort_values("N_s")
                ax.plot(g["N_s"], g["relative_spread_fitted_constants"],
                        marker="o" if targets == "posterior mean" else "s",
                        ls="-" if electrolyte == "E1" else "--",
                        color="#1f4e79" if electrolyte == "E1" else "#990000",
                        mfc=None if targets == "posterior mean" else "white",
                        label=f"{electrolyte}, {targets}")
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(n) for n in sizes])
        ax.set_xlabel(r"$N_s$")
        ax.set_title(TITLES[p])
        panel_label(ax, letter)
    for ax in axs[:, 0]:
        ax.set_ylabel("Prediction spread / SD of data")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    save(fig, "fig7_stability_vs_N.png")


def main():
    os.makedirs("figures", exist_ok=True)
    meas = load_measurements()
    figure_measurements(meas)
    figure_synthetic(meas)
    figure_pareto()
    figure_cross_validation()
    figure_expressions(meas)
    figure_stability_bands(meas)
    figure_stability_size()


if __name__ == "__main__":
    main()
