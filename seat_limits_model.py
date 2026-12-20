"""
Replication code for
"How Many Boards Should a Shariah Scholar Sit On?" (Inandra).

Computes the certifier's chosen leniency as a global maximiser on a grid,
under the functional forms and parameters of Appendix A:

    V(l, n) = n r [1 - s(l* - l)] - n d(l) - theta [1 - (1 - p(l))^n] (n r + Phi)

with l* = 1, r = 1 (so Phi is the ratio Phi/r), d = 0,
s(x) = x^k / k for x >= 0 (k = 2 is the quadratic baseline),
p(l) = 1 - exp(-lambda l).

Usage:
    python seat_limits_model.py            # prints every number quoted in Section 4
    python seat_limits_model.py --figure   # also writes figure1.png
"""

import sys
import numpy as np

GRID = np.linspace(0.0, 1.0, 400_001)   # leniency grid on the unit interval
BASE = dict(lam=0.18, theta=0.42, Phi=0.0, k=2.0)
KAPPA_SLOPE = 0.045                       # capacity function kappa(n) = 0.045 n


def payoff(l, n, lam, theta, Phi, k=2.0):
    """Symmetric payoff (3) with r = 1, l* = 1, d = 0."""
    s = (1.0 - l) ** k / k
    detect = 1.0 - np.exp(-lam * n * l)
    return n * (1.0 - s) - theta * detect * (n + Phi)


def chosen_leniency(n, lam, theta, Phi, k=2.0, lower=0.0):
    """Global maximiser on the grid, optionally restricted to l >= lower."""
    g = GRID if lower <= 0 else GRID[GRID >= lower]
    v = payoff(g, n, lam, theta, Phi, k)
    return g[np.argmax(v)]


def path(nmax, **p):
    return np.array([chosen_leniency(n, **p) for n in range(1, nmax + 1)])


def turning_point(ls):
    """Seat count at which interior (l > 0) chosen leniency is smallest."""
    interior = np.where(ls > 0, ls, np.inf)
    return int(np.argmin(interior)) + 1


def strict_band(ls):
    """First and last seat counts at which the certifier is fully strict."""
    idx = np.where(ls == 0)[0]
    return (int(idx[0]) + 1, int(idx[-1]) + 1) if idx.size else None


def foc_roots(n, lam, theta, Phi):
    """Interior roots of the first-order condition (5) with r = 1, d = 0:
    1 - l = theta * lam * (n + Phi) * exp(-lam n l)."""
    g = 1.0 - GRID - theta * lam * (n + Phi) * np.exp(-lam * n * GRID)
    sign = np.sign(g)
    cross = np.where(sign[:-1] * sign[1:] < 0)[0]
    return GRID[cross]


def delivered_with_capacity(n, lam, theta, Phi, k=2.0):
    """Delivered leniency m = l + kappa(n), with chosen l >= 0, so m >= kappa(n)."""
    kappa = min(KAPPA_SLOPE * n, 1.0)
    return chosen_leniency(n, lam, theta, Phi, k, lower=kappa), kappa


def limiting_threshold(k, lam=0.18, n=5000):
    """Discriminating share above which full strictness beats the interior
    optimum at a large portfolio, found by bisection on theta."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if chosen_leniency(n, lam, mid, 0.0, k) == 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def report():
    p = BASE
    base = path(60, **p)
    print("Baseline (lambda=0.18, theta=0.42, Phi/r=0)")
    print("  turning point (seats):", turning_point(base))
    print("  onset of non-concavity 1/(lambda sqrt(theta)):",
          round(1 / (p['lam'] * np.sqrt(p['theta'])), 2))
    first_two = next(n for n in range(1, 60)
                     if len(foc_roots(n, p['lam'], p['theta'], 0.0)) >= 2)
    print("  second interior FOC root appears at n =", first_two)
    agree = all(
        np.isclose(chosen_leniency(n, **p), foc_roots(n, p['lam'], p['theta'], 0.0).max(), atol=1e-4)
        for n in range(1, 61) if len(foc_roots(n, p['lam'], p['theta'], 0.0))
    )
    print("  global maximiser = largest interior root at every n <= 60:", agree)
    corner = next(n for n in range(1, 60)
                  if np.isclose(delivered_with_capacity(n, **p)[0],
                                delivered_with_capacity(n, **p)[1]))
    print("  capacity corner reached at n =", corner)

    print("\nComparative statics (one parameter at a time)")
    for th in (0.10, 0.60):
        ls = path(60, **{**p, 'theta': th})
        print(f"  theta={th:.2f}: turning point {turning_point(ls)}, strict band {strict_band(ls)}")
    for la in (0.09, 0.36):
        ls = path(60, **{**p, 'lam': la})
        print(f"  lambda={la:.2f}: turning point {turning_point(ls)}")
    for Phi in (1, 2, 3, 5, 8):
        ls = path(80, **{**p, 'Phi': float(Phi)})
        tp = turning_point(ls)
        print(f"  Phi/r={Phi}: turning point {tp} seats, n~ = {tp + Phi}, strict band {strict_band(ls)}")
    opens = next(Phi for Phi in np.arange(3.0, 5.001, 0.05)
                 if strict_band(path(60, **{**p, 'Phi': float(Phi)})) is not None)
    print(f"  band of full strictness first opens at Phi/r ~ {opens:.2f}")

    print("\nSigns at n = 7 (chosen leniency)")
    l0 = chosen_leniency(7, **p)
    for key, val in (('theta', 0.50), ('lam', 0.20), ('Phi', 1.0)):
        print(f"  raise {key}: {l0:.4f} -> {chosen_leniency(7, **{**p, key: val}):.4f}")

    print("\nLimiting threshold theta* = s(l*) = 1/k")
    for k in (1.5, 2.0, 3.0, 4.0):
        print(f"  k={k}: numerical {limiting_threshold(k):.4f}, closed form {1 / k:.4f}")


def figure(path_out="figure1.png"):
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 10, "mathtext.fontset": "dejavuserif"})
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 4.2), sharey=True)

    n30 = np.arange(1, 31)
    a = ax[0]
    _broken(a, n30, path(30, **BASE), dict(color="k", ls="-", lw=1.8, marker="o", ms=3.5),
            r"$\theta=0.42,\ \Phi/r=0$")
    _broken(a, n30, path(30, **{**BASE, "Phi": 3.0}),
            dict(color="k", ls="--", lw=1.4, marker="s", ms=3.5, mfc="white"), r"$\theta=0.42,\ \Phi/r=3$")
    _broken(a, n30, path(30, **{**BASE, "theta": 0.60}),
            dict(color="0.45", ls=":", lw=1.4, marker="^", ms=4), r"$\theta=0.60,\ \Phi/r=0$")
    a.annotate("turn at 7", xy=(7, chosen_leniency(7, **BASE)), xytext=(12.5, 0.66),
               style="italic", arrowprops=dict(arrowstyle="->", lw=0.7))
    a.annotate("turn at 5", xy=(5, chosen_leniency(5, **{**BASE, "Phi": 3.0})), xytext=(1.5, 0.46),
               style="italic", arrowprops=dict(arrowstyle="->", lw=0.7))
    a.annotate("withdrawal to full\nstrictness from 12", xy=(12.2, 0.01), xytext=(13, 0.34),
               style="italic", arrowprops=dict(arrowstyle="->", lw=0.7))
    a.set_title("(a) Discriminating share and outside standing")
    a.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.09))

    n50 = np.arange(1, 51)
    b = ax[1]
    styles = {0: dict(color="k", ls="-", lw=1.4, marker="o", ms=3.5),
              3: dict(color="k", ls="--", lw=1.2, marker="s", ms=3.5, mfc="white"),
              5: dict(color="0.35", ls="--", lw=1.2, marker="D", ms=3.2, mfc="white"),
              8: dict(color="0.55", ls=":", lw=1.4, marker="^", ms=4, mfc="white")}
    for Phi, st in styles.items():
        _broken(b, n50, path(50, **{**BASE, "Phi": float(Phi)}), st, rf"$\Phi/r={Phi}$")
    b.text(13, 0.13, "full strictness: $n=11$ to $24$ at $\\Phi/r=5$,\n$n=6$ to $41$ at $\\Phi/r=8$",
           style="italic", fontsize=9.5)
    b.set_title(r"(b) Outside standing at $\theta=0.42$")
    b.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))

    for a in ax:
        a.axhline(1.0, color="0.6", lw=0.7, ls=":")
        a.set_xlabel("Number of appointments held, $n$")
        a.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Chosen leniency, $l$")
    fig.tight_layout()
    fig.savefig(path_out, dpi=300)


def _broken(a, n, ls, style, label):
    """Join consecutive points, breaking the line where the optimum jumps
    between the interior and the corner."""
    cuts = np.where(np.diff((ls == 0).astype(int)) != 0)[0] + 1
    for j, s in enumerate(np.split(np.arange(len(n)), cuts)):
        a.plot(n[s], ls[s], label=label if j == 0 else None, **style)


if __name__ == "__main__":
    report()
    if "--figure" in sys.argv:
        figure()
