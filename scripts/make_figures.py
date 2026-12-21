#!/usr/bin/env python3
"""Generate publication-grade glueball spectrum & 9D confinement-wall figure from cert JSON.
Uses exact outward integer rounding (format_outward_interval) from verify_luscher_ymqm.py
and strips PNG metadata chunks via PIL."""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from verify_luscher_ymqm import format_outward_interval

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main() -> None:
    cert = json.loads((ROOT / "certs" / "luscher_su2_3mat_R40_cert.json").read_text(encoding="utf-8"))
    enc = cert["enclosures"]

    e0_lo, e0_hi = format_outward_interval(enc["E0_0pp"]["lo_scaled_1e8"], enc["E0_0pp"]["hi_scaled_1e8"], 8, 7)
    e1_lo, e1_hi = format_outward_interval(enc["E1_2pp"]["lo_scaled_1e8"], enc["E1_2pp"]["hi_scaled_1e8"], 8, 6)
    e6_lo, e6_hi = format_outward_interval(enc["E6_0pp_star"]["lo_scaled_1e8"], enc["E6_0pp_star"]["hi_scaled_1e8"], 8, 5)
    g2_lo, g2_hi = format_outward_interval(enc["Delta_2pp"]["lo_scaled_1e8"], enc["Delta_2pp"]["hi_scaled_1e8"], 8, 6)

    e0_mid = 0.5 * (float(enc["E0_0pp"]["lo_str"]) + float(enc["E0_0pp"]["hi_str"]))
    e1_mid = 0.5 * (float(enc["E1_2pp"]["lo_str"]) + float(enc["E1_2pp"]["hi_str"]))
    e6_mid = 0.5 * (float(enc["E6_0pp_star"]["lo_str"]) + float(enc["E6_0pp_star"]["hi_str"]))
    e7_thr = float(enc["E7_lower_threshold_scaled_1e8"]) / 1e8

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=220)
    plt.rcParams.update({"font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 10.5})

    # Panel (a): Certified continuum glueball spectrum across SO(3)_space spins J^P
    ax1.axhspan(e7_thr, 7.45, color="#e8eef6", alpha=0.80, label=r"Above threshold $E_7 > 13/2$ (not certified empty)")
    ax1.axhline(7.0, color="#3b5998", linestyle="--", linewidth=1.2, label=r"Tail operator level $7$ ($N \geq 20$)")
    ax1.axhline(e7_thr, color="#6c757d", linestyle=":", linewidth=1.2, label=r"Certified lower wall $13/2 = 6.50$")

    # Spin-1 empty selection rule shading
    ax1.axvspan(0.6, 1.4, color="#f5e6e8", alpha=0.65)
    ax1.text(1.0, 5.15, r"$J=1^\pm$" + "\n" + r"empty", fontsize=7.6, ha="center", va="center", color="#8b1e3f")

    levels = [
        (0, e0_mid, rf"$0^{{++}}:\ E_0 \in [{e0_lo}, {e0_hi}]\ (\times 1)$", "#b22222"),
        (2, e1_mid, rf"$2^{{++}}:\ E_{{1..5}} \in [{e1_lo}, {e1_hi}]\ (\times 5)$", "#1f6f8b"),
        (0, e6_mid, rf"$0^{{++*}}:\ E_6 \in [{e6_lo}, {e6_hi}]\ (\times 1)$", "#2e7d32"),
    ]
    for j_val, e_val, lbl, col in levels:
        ax1.hlines(e_val, j_val - 0.36, j_val + 0.36, colors=col, linewidth=3.0, label=lbl)

    # Mass gap arrow
    ax1.annotate(
        "",
        xy=(1.75, e1_mid),
        xytext=(1.75, e0_mid),
        arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.3),
    )
    ax1.text(2.15, 0.5 * (e0_mid + e1_mid), rf"$\Delta_{{2^{{++}}}} \in [{g2_lo},$" + "\n" + rf"$\quad {g2_hi}]$", fontsize=7.8, va="center")

    # Excluded spins J = 3..8 (Bazley) and J >= 9 (analytic Hardy)
    for j_ex in [3, 4, 5, 6, 7, 8]:
        ax1.plot([j_ex], [e7_thr], marker="^", color="#444444", markersize=5)
    ax1.plot([9], [6.669], marker="^", color="#1b5e20", markersize=6)
    ax1.text(5.8, 6.76, r"$J=3\ldots 8$: $N_H(13/2)=0$ (Arb)", fontsize=7.6, ha="center", color="#333333")
    ax1.text(8.6, 7.15, r"$J\geq 9$: Hardy $>6.66$", fontsize=7.4, ha="center", color="#1b5e20")

    ax1.set_xlim(-0.7, 9.6)
    ax1.set_ylim(2.20, 7.38)
    ax1.set_xticks(range(0, 10))
    ax1.set_xlabel(r"Spatial angular momentum $J$ ($SO(3)_{\mathrm{space}}$, both parities $P=\pm$)")
    ax1.set_ylabel(r"Untruncated QM energy $E$")
    ax1.set_title(r"(a) Certified Glueball Spectrum of 3-Matrix $SU(2)$ YMQM")
    ax1.legend(loc="lower right", fontsize=6.5, framealpha=0.95)
    ax1.grid(True, linestyle=":", alpha=0.4)

    # Panel (b): Upgraded 9D Confinement Wall + Averaged 9D Radial Hardy Exclusion
    n_vals = np.arange(0, 41, 1)
    conf_up = np.sqrt((9.0 / 8.0) * (2.0 * n_vals + 4.5))
    beta_old = (np.sqrt(5.0) - 1.0) / 2.0
    conf_old = beta_old * np.sqrt(2.0 * n_vals + 5.5) - beta_old

    ax2.plot(n_vals, conf_up, color="#1f4e79", linewidth=2.3, label=r"Rotationally averaged $\sqrt{\frac{9}{8}(2N_9+\frac{9}{2})}$")
    ax2.plot(n_vals, conf_old, color="#8c8c8c", linestyle="-.", linewidth=1.4, label=r"Unaveraged $\beta\sqrt{2N_9+\frac{11}{2}}-\beta$")
    ax2.plot([0, 19], [0.0, 0.0], color="#b22222", linestyle="--", linewidth=1.5, label=r"Tail operator $D = 7(I - P_{19})$ (step at $N\geq 20$)")
    ax2.plot([19, 19], [0.0, 7.0], color="#b22222", linestyle="--", linewidth=1.1, alpha=0.7)
    ax2.plot([19, 40], [7.0, 7.0], color="#b22222", linestyle="--", linewidth=1.5)
    ax2.axvline(19, color="#6c757d", linestyle=":", linewidth=1.1)
    ax2.fill_between(n_vals[n_vals >= 20], 7.0, conf_up[n_vals >= 20], color="#c8e6c9", alpha=0.75, label=r"Strict margin $\sqrt{50.0625}-7 > 0.0754$ ($N\geq 20$)")
    ax2.scatter([20], [np.sqrt(50.0625)], color="#2e7d32", zorder=5, s=30)
    ax2.text(28.5, 6.25, r"$N=20:\ \sqrt{50.0625}\approx 7.0755$", fontsize=7.9, color="#1b5e20", ha="center")
    ax2.text(10.0, 4.75, r"$N_{\mathrm{tail}}$ drops" + "\n" + r"$56 \to 14$ ($E>6.04$)" + "\n" + r"$74 \to 20$ ($E>7.00$)", fontsize=7.6, ha="center",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8f9fa", edgecolor="#adb5bd"))

    ax2.set_xlim(0, 40)
    ax2.set_ylim(-0.2, 10.2)
    ax2.set_xlabel(r"Total 9D harmonic-oscillator degree $N_9$")
    ax2.set_ylabel(r"Operator lower bound")
    ax2.set_title(r"(b) Rotationally Averaged Confinement Wall & $A_{\mathrm{rem}} = H_3 - D$")
    ax2.legend(loc="upper left", fontsize=7.1, framealpha=0.94)
    ax2.grid(True, linestyle=":", alpha=0.4)

    plt.tight_layout()
    pdf_path = ROOT / "paper" / "figs" / "fig1_luscher_spectrum.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_raw = ROOT / "assets" / "_tmp_overview.png"
    png_raw.parent.mkdir(parents=True, exist_ok=True)
    png_clean = ROOT / "assets" / "overview.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_raw, dpi=180, bbox_inches="tight")
    plt.close(fig)

    with Image.open(png_raw) as im:
        im.convert("RGB").save(png_clean, format="PNG", optimize=True)
    png_raw.unlink()
    print(f"Wrote {pdf_path} and {png_clean}")


if __name__ == "__main__":
    main()
