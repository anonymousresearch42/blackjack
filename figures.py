
from fractions import Fraction
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ==============================================================================
# 0. Global styling (serif + Computer Modern mathtext; no LaTeX install needed)
# ==============================================================================
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.linewidth": 1.0,
    "axes.edgecolor": "#222222",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "axes.labelsize": 12,
    "legend.frameon": True,
    "legend.edgecolor": "#bdbdbd",
    "legend.facecolor": "white",
    "legend.framealpha": 1.0,
    "pdf.fonttype": 42, # Clean embedded TrueType fonts in exported PDFs
    "ps.fonttype": 42,
})

# Infinite-deck 52-card value distribution: p(1..9)=1/13, p(10)=4/13
CARD_PROBS = [(c, Fraction(4, 13) if c == 10 else Fraction(1, 13)) for c in range(1, 11)]


# ==============================================================================
# 1. Exact rational solvers
# ==============================================================================
def solve_single_player_fixed_ace():
    """Backward DP for single-player expected terminal score (fixed Ace = 1)."""
    V = {y: Fraction(0) for y in range(22, 32)}
    H = {}
    for x in range(21, -1, -1):
        hx = sum(p * V[x + c] for c, p in CARD_PROBS)
        H[x] = hx
        V[x] = max(Fraction(x), hx)
    return V, H


def dealer_dist_fixed_ace(D):
    """Exact dealer terminal score distribution for fixed-Ace threshold D."""
    dist = {}
    for x in range(21, -1, -1):
        if x >= D:
            dist[x] = {x: Fraction(1)}
        else:
            d = {}
            for c, p in CARD_PROBS:
                nx = x + c
                sub = {"bust": Fraction(1)} if nx > 21 else dist[nx]
                for k, v in sub.items():
                    d[k] = d.get(k, Fraction(0)) + p * v
            dist[x] = d
    return dist[0]


def house_edge_fixed_ace(D):
    """Guaranteed house edge (%) against optimal player (fixed Ace = 1)."""
    mu = dealer_dist_fixed_ace(D)
    mu_bust = mu.get("bust", Fraction(0))

    def stop_payoff(x):
        win = mu_bust + sum(v for k, v in mu.items() if k != "bust" and k < x)
        tie = mu.get(x, Fraction(0))
        return win + Fraction(1, 2) * tie

    W = {y: Fraction(0) for y in range(22, 32)}
    for x in range(21, -1, -1):
        cont = sum(p * W[x + c] for c, p in CARD_PROBS)
        W[x] = max(stop_payoff(x), cont)

    return (Fraction(1) - 2 * W[0]) * 100


def flex_next_state(total, is_soft, c):
    """Transition in the 33-state flexible-Ace model (Ace = 1 or 11)."""
    if not is_soft:
        if c == 1 and total + 11 <= 21:
            return (total + 11, True)
        nt = total + c
        return None if nt > 21 else (nt, False)
    else:
        nt = total + c
        if nt <= 21:
            return (nt, True)
        # Exceeds 21: demote the soft Ace from 11 to 1
        return (nt - 10, False)


def flex_states_desc():
    """Order all 33 non-bust states descending by minimum card sum (acyclic DP)."""
    states = [(x, False) for x in range(22)] + [(x, True) for x in range(11, 22)]
    states.sort(key=lambda s: (s[0] - 10 if s[1] else s[0], s[1]), reverse=True)
    return states


FLEX_STATES_DESC = flex_states_desc()


def dealer_dist_flex_ace(D_hard, D_soft):
    """Exact dealer terminal distribution for flexible-Ace rule (D_hard, D_soft)."""
    dist = {}
    for st in FLEX_STATES_DESC:
        total, is_soft = st
        threshold = D_soft if is_soft else D_hard
        if total >= threshold:
            dist[st] = {total: Fraction(1)}
        else:
            d = {}
            for c, p in CARD_PROBS:
                nst = flex_next_state(total, is_soft, c)
                sub = {"bust": Fraction(1)} if nst is None else dist[nst]
                for k, v in sub.items():
                    d[k] = d.get(k, Fraction(0)) + p * v
            dist[st] = d
    return dist[(0, False)]


def house_edge_flex_ace(D_hard, D_soft):
    """Guaranteed house edge (%) against optimal player (flexible Ace)."""
    mu = dealer_dist_flex_ace(D_hard, D_soft)
    mu_bust = mu.get("bust", Fraction(0))

    stop_val = {}
    for x in range(22):
        win = mu_bust + sum(v for k, v in mu.items() if k != "bust" and k < x)
        tie = mu.get(x, Fraction(0))
        stop_val[x] = win + Fraction(1, 2) * tie

    W = {}
    for st in FLEX_STATES_DESC:
        total, is_soft = st
        cont = Fraction(0)
        for c, p in CARD_PROBS:
            nst = flex_next_state(total, is_soft, c)
            if nst is not None:
                cont += p * W[nst]
        W[st] = max(stop_val[total], cont)

    return (Fraction(1) - 2 * W[(0, False)]) * 100


# ==============================================================================
# 2. Compute exact data & print sanity checks
# ==============================================================================
V_sp, H_sp = solve_single_player_fixed_ace()
Ds = list(range(12, 20))
fixed_edges = [float(house_edge_fixed_ace(D)) for D in Ds]
h_edges = [float(house_edge_flex_ace(D, D + 1)) for D in Ds]
s_edges = [float(house_edge_flex_ace(D, D)) for D in Ds]

print("=== Verification Check ===")
print(f"V(0) = {float(V_sp[0]):.5f}, V(1) = {float(V_sp[1]):.5f}, V(2) = {float(V_sp[2]):.5f}")
print(f"H(11) = {H_sp[11]} ≈ {float(H_sp[11]):.5f}")
print(f"H(12) = {H_sp[12]} ≈ {float(H_sp[12]):.5f}")
idx17, idx18 = Ds.index(17), Ds.index(18)
print(f"D=17: Fixed={fixed_edges[idx17]:+.4f}%, H17={h_edges[idx17]:+.4f}%, S17={s_edges[idx17]:+.4f}%")
print(f"D=18: Fixed={fixed_edges[idx18]:+.4f}%, H18={h_edges[idx18]:+.4f}%, S18={s_edges[idx18]:+.4f}%")


# ==============================================================================
# 3. Figure 1: Single-player Bellman values (legend outside, vertical arrows)
# ==============================================================================
xs = list(range(22))
h_vals = [float(H_sp[x]) for x in xs]
stop_vals = [float(x) for x in xs]

fig1, ax1 = plt.subplots(figsize=(8.0, 4.9))
ax1.set_axisbelow(True)

# Background regions and boundary line
ax1.axvspan(-1.0, 11.5, facecolor="#eef4fb", alpha=1.0, zorder=0)
ax1.axvspan(11.5, 22.0, facecolor="#faf6f0", alpha=1.0, zorder=0)
ax1.grid(True, linestyle=":", color="#cfcfcf", linewidth=0.75, zorder=1)
ax1.axvline(11.5, color="#666666", linestyle=":", linewidth=1.4, zorder=2)

# Curves
ax1.plot(
    xs, stop_vals, color="#424242", linestyle="--", linewidth=2.0,
    marker="s", markersize=5.6, zorder=3
)
ax1.plot(
    xs, h_vals, color="#164875", linestyle="-", linewidth=2.2,
    marker="o", markersize=6.0, zorder=4
)

# --- Strictly vertical arrows with corresponding centered labels ---
# 1) Local maximum at x = 1: vertical arrow pointing UP from below
ax1.annotate(
    "", xy=(1, h_vals[1] - 0.38), xytext=(1, 12.6),
    arrowprops=dict(arrowstyle="->", color="#222222", lw=1.15, shrinkA=0, shrinkB=0),
    zorder=5,
)
ax1.text(
    1, 12.3, r"$V(1) > V(0) > V(2)$",
    ha="center", va="top", color="#222222", fontsize=8.5,
    bbox=dict(facecolor="#eef4fb", edgecolor="none", pad=1.5),
    zorder=6,
)

# 2) Global maximum at x = 11: vertical arrow pointing DOWN from above
ax1.annotate(
    "", xy=(11, h_vals[11] + 0.38), xytext=(11, 19.65),
    arrowprops=dict(arrowstyle="->", color="#164875", lw=1.2, shrinkA=0, shrinkB=0),
    zorder=5,
)
ax1.text(
    11, 19.85, r"$H(11) = \frac{228}{13} \approx 17.54$",
    ha="center", va="bottom", color="#164875", fontsize=9.2,
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.8),
    zorder=6,
)

# 3) First stop at x = 12: vertical arrow pointing UP from below (no curve overlap)
ax1.annotate(
    "", xy=(12, h_vals[12] - 0.38), xytext=(12, 5.4),
    arrowprops=dict(arrowstyle="->", color="#8c2323", lw=1.2, shrinkA=0, shrinkB=0),
    zorder=5,
)
ax1.text(
    12, 5.1, "First stop: $x = 12$\n" + r"$H(12) = \frac{153}{13} \approx 11.77$",
    ha="center", va="top", color="#8c2323", fontsize=9.2, linespacing=1.35,
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2.0),
    zorder=6,
)

# Axes formatting
ax1.set_xlim(-1.0, 22.0)
ax1.set_ylim(-0.8, 22.8)
ax1.set_xticks(range(0, 22, 2))
ax1.set_yticks([0.0, 2.5, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0])
ax1.set_xlabel(r"Current score $x$", labelpad=7)
ax1.set_ylabel("Expected terminal score", labelpad=8)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Legend placed OUTSIDE the graph area (centered below the x-axis label)
legend_handles_1 = [
    Patch(facecolor="#eef4fb", edgecolor="#c8d6e5", linewidth=0.8, label=r"Draw region ($x \leq 11$)"),
    Patch(facecolor="#faf6f0", edgecolor="#e0d6c6", linewidth=0.8, label=r"Stop region ($x \geq 12$)"),
    Line2D([0], [0], color="#424242", linestyle="--", linewidth=2.0, marker="s", markersize=5.6, label=r"Stop value: $x$"),
    Line2D([0], [0], color="#164875", linestyle="-", linewidth=2.2, marker="o", markersize=6.0, label=r"Continuation value: $H(x)$"),
]
ax1.legend(
    handles=legend_handles_1,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18),
    ncol=2,
    fontsize=9.8,
    columnspacing=2.2,
    handlelength=2.4,
    borderpad=0.65,
)

fig1.savefig("fig1_single_player.pdf", format="pdf", bbox_inches="tight", pad_inches=0.14)
plt.show()


# ==============================================================================
# 4. Figure 2: Stackelberg cliff (legend outside the graph area)
# ==============================================================================
fig2, ax2 = plt.subplots(figsize=(8.4, 5.0))
ax2.set_axisbelow(True)

# Negative house-edge shading and zero line
ax2.axhspan(-19.5, 0, facecolor="#faf2f1", alpha=1.0, zorder=0)
ax2.grid(True, linestyle=":", color="#cfcfcf", linewidth=0.75, zorder=1)
ax2.axhline(0, color="#111111", linestyle="--", linewidth=1.35, zorder=2)

# Curves
ax2.plot(
    Ds, fixed_edges, color="#164875", linestyle="-", linewidth=2.1,
    marker="o", markersize=6.4, zorder=4, label=r"Fixed Ace ($A=1$)"
)
ax2.plot(
    Ds, h_edges, color="#8c2323", linestyle="-", linewidth=2.1,
    marker="s", markersize=5.8, zorder=3.5, label=r"Flexible Ace: H-rule $(D, D+1)$"
)
ax2.plot(
    Ds, s_edges, color="#246848", linestyle="--", linewidth=2.1,
    marker="^", markersize=6.4, zorder=3, label=r"Flexible Ace: S-rule $(D, D)$"
)

# Peak callout box
peak_text = (
    r"Peak at $D^* = 17$" + "\n"
    f"Fixed Ace: {fixed_edges[idx17]:+.2f}%\n"
    f"H17: {h_edges[idx17]:+.2f}% vs. S17: {s_edges[idx17]:+.2f}%"
)
ax2.annotate(
    peak_text,
    xy=(16.91, fixed_edges[idx17]),
    xytext=(12.25, 5.2),
    va="center", ha="left",
    fontsize=9.3, color="#222222", linespacing=1.35,
    bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#bdbdbd", linewidth=0.9),
    arrowprops=dict(arrowstyle="->", color="#222222", lw=1.15, shrinkA=2, shrinkB=5),
    zorder=6,
)

# Cliff callout
ax2.annotate(
    "Cliff at $D = 18$\n(all rules turn negative)",
    xy=(17.93, fixed_edges[idx18]),
    xytext=(16.25, -8.8),
    va="center", ha="center",
    fontsize=9.3, color="#8c2323", linespacing=1.35,
    arrowprops=dict(arrowstyle="->", color="#8c2323", lw=1.15, shrinkA=5, shrinkB=5),
    zorder=6,
)

# Axes formatting (also fixes the original "(\%)" typo)
ax2.set_xlim(11.6, 19.4)
ax2.set_ylim(-19.5, 10.6)
ax2.set_xticks(Ds)
ax2.set_yticks([-15, -10, -5, 0, 5, 10])
ax2.set_xlabel(r"Dealer hard stopping threshold $D$", labelpad=7)
ax2.set_ylabel("Guaranteed House Edge (%)", labelpad=8)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

# Legend placed OUTSIDE the graph area (single horizontal row below x-axis label)
ax2.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.18),
    ncol=3,
    fontsize=8.8,
    columnspacing=1.1,
    handlelength=1.9,
    handletextpad=0.5,
    borderpad=0.6,
)

fig2.savefig("fig2_stackelberg_cliff.pdf", format="pdf", bbox_inches="tight", pad_inches=0.14)
plt.show()


# ==============================================================================
# 5. Automatically download both PDFs when running inside Google Colab
# ==============================================================================
try:
    from google.colab import files
    files.download("fig1_single_player.pdf")
    files.download("fig2_stackelberg_cliff.pdf")
except ImportError:
    print("Saved fig1_single_player.pdf and fig2_stackelberg_cliff.pdf in the current directory.")

