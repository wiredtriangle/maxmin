"""
Minimax (Chebyshev / Remez) Polynomial Approximation Playground
--------------------------------------------------------------
Interactive matplotlib app that lets you:
- choose a function f(x)
- choose degree n
- compare:
    1) minimax (L∞) best-uniform polynomial via a simple Remez algorithm
    2) least-squares polynomial via numpy.polyfit
- visualize:
    - f(x) and both polynomials
    - error curves
    - equioscillation points (where error hits ±E and alternates)

Run:
    python minimax_playground.py

Dependencies:
    numpy, matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.widgets import Slider, RadioButtons, Button, CheckButtons

# ---------------------------
# Theme & color palette
# ---------------------------
plt.style.use("dark_background")

plt.rcParams.update({
    "font.family": "monospace",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})

COLORS = {
    "bg": "#1e1e2e",
    "surface": "#2a2a3d",
    "text": "#cdd6f4",
    "subtext": "#a6adc8",
    "accent1": "#89b4fa",   # blue — f(x)
    "accent2": "#f38ba8",   # pink — minimax
    "accent3": "#a6e3a1",   # green — least squares
    "accent4": "#f9e2af",   # yellow — equioscillation pts
    "grid": "#45475a",
    "widget_track": "#313244",
    "widget_active": "#74c7ec",
    "border": "#585b70",
}


# ---------------------------
# Functions users can explore
# ---------------------------
def get_function(name):
    if name == "sin(x)":
        return lambda x: np.sin(x)
    if name == "exp(x)":
        return lambda x: np.exp(x)
    if name == "|x|":
        return lambda x: np.abs(x)
    if name == "1/(1+25x^2)":
        return lambda x: 1.0 / (1.0 + 25.0 * x**2)
    if name == "tanh(3x)":
        return lambda x: np.tanh(3.0 * x)
    raise ValueError("Unknown function")


# ---------------------------
# Utility: Chebyshev points
# ---------------------------
def chebyshev_extrema_points(a, b, m):
    """
    Chebyshev extrema points (cos-spaced), mapped from [-1,1] to [a,b].
    Includes endpoints, good for initializing Remez.
    """
    k = np.arange(m)
    x = np.cos(np.pi * k / (m - 1))  # from 1 down to -1
    # map [-1,1] -> [a,b]
    return 0.5 * (a + b) + 0.5 * (b - a) * x[::-1]  # increasing order


# ---------------------------
# Find local maxima candidates
# ---------------------------
def local_maxima_indices(y):
    """
    Return indices i where |y| has a local maximum (simple discrete criterion).
    Includes endpoints.
    """
    ay = np.abs(y)
    idx = [0]
    for i in range(1, len(ay) - 1):
        if ay[i] >= ay[i - 1] and ay[i] >= ay[i + 1]:
            idx.append(i)
    idx.append(len(ay) - 1)
    return np.array(idx, dtype=int)


def pick_alternating_extrema(x, err, n_plus_2):
    """
    Given grid x and error err(x), pick n+2 extrema points with alternating sign,
    aiming for large |err|. This is a heuristic but works well for a demo.

    Strategy:
    - find local maxima candidates of |err|
    - sort them by |err| descending
    - greedily pick points that alternate sign and are spread out
    - if we can't get enough, fall back to evenly spaced points
    """
    cand = local_maxima_indices(err)
    cand = cand[np.argsort(-np.abs(err[cand]))]  # descending by magnitude

    chosen = []
    chosen_signs = []

    def sgn(v):
        return 1 if v >= 0 else -1

    for i in cand:
        if len(chosen) == 0:
            chosen.append(i)
            chosen_signs.append(sgn(err[i]))
            if len(chosen) == n_plus_2:
                break
            continue

        # enforce alternating sign
        if sgn(err[i]) == chosen_signs[-1]:
            continue

        # avoid picking points extremely close to existing ones
        if any(abs(i - j) < max(2, len(x) // 200) for j in chosen):
            continue

        chosen.append(i)
        chosen_signs.append(sgn(err[i]))
        if len(chosen) == n_plus_2:
            break

    # If not enough, try a second pass without spacing constraint
    if len(chosen) < n_plus_2:
        for i in cand:
            if len(chosen) == 0:
                chosen.append(i)
                chosen_signs.append(sgn(err[i]))
            else:
                if sgn(err[i]) == chosen_signs[-1]:
                    continue
                chosen.append(i)
                chosen_signs.append(sgn(err[i]))
            if len(chosen) == n_plus_2:
                break

    # If still not enough, fallback to roughly Chebyshev extrema points on grid
    if len(chosen) < n_plus_2:
        fallback = np.linspace(0, len(x) - 1, n_plus_2).astype(int).tolist()
        chosen = fallback

    chosen = np.array(sorted(set(chosen)), dtype=int)

    # If we ended up with too many due to set(), trim by magnitude but keep order
    if len(chosen) > n_plus_2:
        chosen = chosen[np.argsort(-np.abs(err[chosen]))][:n_plus_2]
        chosen = np.array(sorted(chosen), dtype=int)

    # If too few after set(), just pad with evenly spaced
    if len(chosen) < n_plus_2:
        need = n_plus_2 - len(chosen)
        pad = np.linspace(0, len(x) - 1, n_plus_2).astype(int)
        # add those not already included
        for i in pad:
            if i not in chosen:
                chosen = np.append(chosen, i)
                need -= 1
                if need == 0:
                    break
        chosen = np.array(sorted(chosen), dtype=int)

    # Enforce strict count
    if len(chosen) != n_plus_2:
        # last-resort exact selection
        chosen = np.linspace(0, len(x) - 1, n_plus_2).astype(int)

    return chosen


# ---------------------------
# Remez algorithm (demo)
# ---------------------------
def remez_minimax_poly(f, a, b, n, grid_N=2000, max_iter=25, tol=1e-8):
    """
    Compute minimax (best uniform) polynomial approximation of degree n on [a,b]
    using a simple Remez exchange algorithm.

    Returns:
        coeffs (highest power first, numpy poly1d style),
        E (estimated uniform error),
        x_ext (extremal points used at the end, length n+2)
    """
    m = n + 2
    x_ext = chebyshev_extrema_points(a, b, m)

    # dense grid for finding extrema
    xg = np.linspace(a, b, grid_N)
    fg = f(xg)

    last_E = None

    for _ in range(max_iter):
        # Build the linear system:
        # P(x_i) + s_i * E = f(x_i), with s_i alternating ±1
        # Unknowns: a0..an (n+1) and E (1) => n+2 unknowns
        s = np.array([1 if (i % 2 == 0) else -1 for i in range(m)], dtype=float)

        # Vandermonde for polynomial coefficients (ascending powers for stability here)
        V = np.vander(x_ext, N=n + 1, increasing=True)  # columns: x^0 ... x^n
        A = np.hstack([V, s.reshape(-1, 1)])
        bvec = f(x_ext)

        sol, *_ = np.linalg.lstsq(A, bvec, rcond=None)
        a_asc = sol[: n + 1]     # ascending order
        E = float(sol[-1])

        # Evaluate polynomial on grid
        # np.polyval expects descending, so reverse
        coeffs_desc = a_asc[::-1]
        Pg = np.polyval(coeffs_desc, xg)
        err = fg - Pg

        # Choose new extremal points from grid error
        idx = pick_alternating_extrema(xg, err, m)
        new_x_ext = xg[idx]

        # Convergence check: E and extremal points stable
        if last_E is not None:
            if abs(abs(E) - abs(last_E)) < tol and np.max(np.abs(new_x_ext - x_ext)) < 1e-6:
                x_ext = new_x_ext
                break

        last_E = E
        x_ext = new_x_ext

    # Re-solve once more with final x_ext for clean output
    s = np.array([1 if (i % 2 == 0) else -1 for i in range(m)], dtype=float)
    V = np.vander(x_ext, N=n + 1, increasing=True)
    A = np.hstack([V, s.reshape(-1, 1)])
    bvec = f(x_ext)
    sol, *_ = np.linalg.lstsq(A, bvec, rcond=None)
    a_asc = sol[: n + 1]
    E = float(sol[-1])
    coeffs_desc = a_asc[::-1]
    return coeffs_desc, abs(E), x_ext


# ---------------------------
# Least squares polynomial
# ---------------------------
def least_squares_poly(f, a, b, n, samples=400):
    xs = np.linspace(a, b, samples)
    ys = f(xs)
    coeffs = np.polyfit(xs, ys, deg=n)
    return coeffs


# ---------------------------
# Interactive app
# ---------------------------
class App:
    def __init__(self):
        self.func_names = ["sin(x)", "exp(x)", "|x|", "1/(1+25x^2)", "tanh(3x)"]
        self.fname = "sin(x)"

        self.a = -1.0
        self.b = 1.0
        self.n = 5

        self.grid_N = 2000
        self.show_ls = True
        self.show_extrema = True

        self._build_figure()
        self._update(None)

    def _build_figure(self):
        self.fig = plt.figure(figsize=(13, 8), facecolor=COLORS["bg"])
        self.fig.canvas.manager.set_window_title("Minimax (Remez) vs Least Squares Polynomial Playground")
        self.fig.suptitle(
            "Minimax (Remez) vs Least Squares Polynomial Approximation",
            fontsize=15, fontweight="bold", color=COLORS["text"], y=0.98,
        )

        # GridSpec: 2 rows for plots (left), controls stacked (right)
        gs = gridspec.GridSpec(
            2, 2, figure=self.fig,
            width_ratios=[3, 1], height_ratios=[3, 1],
            left=0.07, right=0.72, bottom=0.13, top=0.92,
            hspace=0.38, wspace=0.05,
        )

        self.ax1 = self.fig.add_subplot(gs[0, 0])
        self.ax1.set_facecolor(COLORS["surface"])

        self.ax2 = self.fig.add_subplot(gs[1, 0])
        self.ax2.set_facecolor(COLORS["surface"])

        # Right-side controls (manual axes positions for widgets)
        ax_radio = self.fig.add_axes([0.75, 0.60, 0.22, 0.32])
        ax_radio.set_facecolor(COLORS["surface"])
        self.radio = RadioButtons(ax_radio, self.func_names, active=self.func_names.index(self.fname))

        ax_deg = self.fig.add_axes([0.75, 0.52, 0.22, 0.03])
        self.s_deg = Slider(
            ax_deg, "degree n", 0, 20, valinit=self.n, valstep=1,
            color=COLORS["widget_active"], track_color=COLORS["widget_track"],
        )

        ax_a = self.fig.add_axes([0.75, 0.46, 0.22, 0.03])
        self.s_a = Slider(
            ax_a, "a", -5.0, 0.0, valinit=self.a,
            color=COLORS["widget_active"], track_color=COLORS["widget_track"],
        )

        ax_b = self.fig.add_axes([0.75, 0.40, 0.22, 0.03])
        self.s_b = Slider(
            ax_b, "b", 0.0, 5.0, valinit=self.b,
            color=COLORS["widget_active"], track_color=COLORS["widget_track"],
        )

        ax_chk = self.fig.add_axes([0.75, 0.24, 0.22, 0.12])
        ax_chk.set_facecolor(COLORS["surface"])
        self.chk = CheckButtons(ax_chk, ["show least squares", "show equioscillation pts"], [self.show_ls, self.show_extrema])

        ax_btn = self.fig.add_axes([0.75, 0.16, 0.22, 0.05])
        self.btn = Button(ax_btn, "Recompute", color=COLORS["surface"], hovercolor=COLORS["grid"])

        ax_help = self.fig.add_axes([0.75, 0.02, 0.22, 0.12])
        ax_help.set_facecolor(COLORS["surface"])
        ax_help.axis("off")
        ax_help.text(
            0.05, 0.95,
            "\u2022 Minimax flattens the worst\n"
            "  error peak (L\u221e norm).\n"
            "\u2022 Error curve 'bounces' between\n"
            "  +E and \u2212E at ~n+2 points.\n"
            "\u2022 Least squares minimizes average\n"
            "  error; can have bigger peaks.",
            va="top", fontsize=9, fontfamily="monospace",
            color=COLORS["subtext"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor=COLORS["surface"],
                      edgecolor=COLORS["border"], alpha=0.9),
        )

        # connect events
        self.radio.on_clicked(self._update)
        self.s_deg.on_changed(self._update)
        self.s_a.on_changed(self._update)
        self.s_b.on_changed(self._update)
        self.chk.on_clicked(self._toggle)
        self.btn.on_clicked(self._update)

        self.status = self.fig.text(
            0.07, 0.005, "", fontsize=8, color=COLORS["subtext"],
            fontfamily="monospace", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", facecolor=COLORS["surface"],
                      edgecolor=COLORS["border"], alpha=0.9),
        )

    def _toggle(self, label):
        if label == "show least squares":
            self.show_ls = not self.show_ls
        elif label == "show equioscillation pts":
            self.show_extrema = not self.show_extrema
        self._update(None)

    def _update(self, _):
        self.fname = self.radio.value_selected
        f = get_function(self.fname)

        self.n = int(self.s_deg.val)
        a = float(self.s_a.val)
        b = float(self.s_b.val)
        if b <= a + 1e-6:
            b = a + 1e-6

        self.a, self.b = a, b

        x = np.linspace(a, b, self.grid_N)
        y = f(x)

        # Compute minimax polynomial (Remez)
        try:
            coeffs_m, E, x_ext = remez_minimax_poly(f, a, b, self.n, grid_N=self.grid_N)
            pm = np.polyval(coeffs_m, x)
            em = y - pm
            remez_ok = True
        except Exception as e:
            # If Remez fails (can happen for weird settings), fall back
            coeffs_m = np.zeros(self.n + 1)
            E = np.nan
            pm = np.zeros_like(x)
            em = y - pm
            x_ext = np.array([])
            remez_ok = False
            remez_err = str(e)

        # Least squares
        if self.show_ls:
            coeffs_ls = least_squares_poly(f, a, b, self.n)
            pls = np.polyval(coeffs_ls, x)
            els = y - pls
        else:
            coeffs_ls = None
            pls = None
            els = None

        # Clear and restyle axes
        for ax in (self.ax1, self.ax2):
            ax.cla()
            ax.set_facecolor(COLORS["surface"])
            ax.grid(True, alpha=0.2, linestyle="--", color=COLORS["grid"])
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
            for spine in ("bottom", "left"):
                ax.spines[spine].set_color(COLORS["border"])
            ax.tick_params(colors=COLORS["subtext"])

        self.ax1.set_title("Function and Polynomial Approximations", color=COLORS["text"])
        self.ax1.set_xlabel("x", color=COLORS["subtext"])
        self.ax1.set_ylabel("y", color=COLORS["subtext"])

        self.ax2.set_title("Error: f(x) \u2212 P(x)", color=COLORS["text"])
        self.ax2.set_xlabel("x", color=COLORS["subtext"])
        self.ax2.set_ylabel("error", color=COLORS["subtext"])

        # Plot function & approximations (themed line styles)
        self.ax1.plot(x, y, color=COLORS["accent1"], linewidth=2.2, alpha=0.85,
                      label=f"f(x) = {self.fname}")
        self.ax1.plot(x, pm, color=COLORS["accent2"], linewidth=1.6,
                      label=f"minimax degree {self.n}")

        if self.show_ls and pls is not None:
            self.ax1.plot(x, pls, color=COLORS["accent3"], linewidth=1.6,
                          linestyle="--", label=f"least squares degree {self.n}")

        self.ax1.legend(loc="best", fancybox=True, framealpha=0.7,
                        edgecolor=COLORS["border"], facecolor=COLORS["surface"])

        # Plot errors with shaded bands
        self.ax2.plot(x, em, color=COLORS["accent2"], linewidth=1.4, label="minimax error")
        self.ax2.fill_between(x, em, 0, color=COLORS["accent2"], alpha=0.12)

        if self.show_ls and els is not None:
            self.ax2.plot(x, els, color=COLORS["accent3"], linewidth=1.4,
                          linestyle="--", label="least squares error")
            self.ax2.fill_between(x, els, 0, color=COLORS["accent3"], alpha=0.08)

        # Show +/-E reference lines with labels
        if np.isfinite(E):
            self.ax2.axhline(E, linestyle=":", linewidth=1, color=COLORS["accent4"], alpha=0.7)
            self.ax2.axhline(-E, linestyle=":", linewidth=1, color=COLORS["accent4"], alpha=0.7)
            self.ax2.text(b, E, " +E", va="bottom", ha="left", fontsize=8,
                          color=COLORS["accent4"], clip_on=False)
            self.ax2.text(b, -E, " \u2212E", va="top", ha="left", fontsize=8,
                          color=COLORS["accent4"], clip_on=False)

        # Equioscillation points (diamond markers)
        if self.show_extrema and remez_ok and len(x_ext) > 0:
            yext = f(x_ext) - np.polyval(coeffs_m, x_ext)
            self.ax2.scatter(x_ext, yext, s=55, zorder=5, marker="D",
                             color=COLORS["accent4"], edgecolors="white",
                             linewidths=0.8, label="equioscillation pts")

        self.ax2.legend(loc="best", fancybox=True, framealpha=0.7,
                        edgecolor=COLORS["border"], facecolor=COLORS["surface"])

        # Status text: compare worst-case errors
        worst_m = float(np.max(np.abs(em)))
        if self.show_ls and els is not None:
            worst_ls = float(np.max(np.abs(els)))
            msg = (
                f"Interval [{a:.3g}, {b:.3g}] | degree n={self.n}\n"
                f"Minimax (Remez) max|error| \u2248 {worst_m:.3e}  (E \u2248 {E:.3e})\n"
                f"Least squares max|error| \u2248 {worst_ls:.3e}\n"
                f"Tip: In minimax, error curve should hit ~\u00b1E at ~n+2 points with alternating sign."
            )
        else:
            msg = (
                f"Interval [{a:.3g}, {b:.3g}] | degree n={self.n}\n"
                f"Minimax (Remez) max|error| \u2248 {worst_m:.3e}  (E \u2248 {E:.3e})\n"
                f"Tip: In minimax, error curve should hit ~\u00b1E at ~n+2 points with alternating sign."
            )

        if not remez_ok:
            msg += f"\nRemez warning: {remez_err}"

        self.status.set_text(msg)

        self.fig.canvas.draw_idle()


def main():
    App()
    plt.show()


if __name__ == "__main__":
    main()
