
#!/usr/bin/env python3
"""
Exact rational analysis of Simplified Blackjack (target 21, with replacement).
Computes:
  1. Single-player score maximization (fixed Ace = 1 and flexible Ace = 1/11).
  2. Exact 22x22 symmetric payoff matrix U(S, T), best responses, and exact Nash
     equilibrium (pure uniqueness certificate or exact rational mixed minimax).
  3. Casino asymmetry (double-bust goes to the House) and Stackelberg optimal
     dealer threshold D* compared with the standard casino rule D = 17.
  4. Optional CSV export of the exact rational 22x22 matrix for reproducibility.
"""

from fractions import Fraction
import csv

TARGET = 21
BUST = -1

# Infinite 52-card deck (with replacement): 1..9 have prob 1/13; 10 (10,J,Q,K) has 4/13.
DECK_PROBS = {c: Fraction(1, 13) for c in range(1, 10)}
DECK_PROBS[10] = Fraction(4, 13)
assert sum(DECK_PROBS.values()) == Fraction(1)


# =============================================================================
# 1. SINGLE-PLAYER EXPECTED SCORE MAXIMIZATION
# =============================================================================

def single_player_fixed_ace():
    """Backward dynamic programming for single-player score maximization (Ace = 1)."""
    V = {}
    H = {}
    for x in range(TARGET, -1, -1):
        cont = Fraction(0)
        for c, p in DECK_PROBS.items():
            if x + c <= TARGET:
                cont += p * V[x + c]
        H[x] = cont
        V[x] = max(Fraction(x), cont)
    return V, H


def single_player_flexible_ace():
    """
    Backward dynamic programming with flexible Ace (1 or 11).
    State (x, is_soft):
      - Hard states x in 11..21 depend only on hard states > x.
      - Soft states x in 11..21 depend on soft states > x and hard states >= 12.
      - Hard states x in 0..10 depend on hard states > x and soft states >= 11.
    """
    V_hard, H_hard = {}, {}
    V_soft, H_soft = {}, {}

    # Step 1: hard states 21 down to 11
    for x in range(TARGET, 10, -1):
        cont = Fraction(0)
        for c, p in DECK_PROBS.items():
            if x + c <= TARGET:
                cont += p * V_hard[x + c]
        H_hard[x] = cont
        V_hard[x] = max(Fraction(x), cont)

    # Step 2: soft states 21 down to 11
    for x in range(TARGET, 10, -1):
        cont = Fraction(0)
        for c, p in DECK_PROBS.items():
            nx = x + c
            if nx <= TARGET:
                cont += p * V_soft[nx]
            else:
                # Soft Ace converts from 11 to 1 -> hard total nx - 10
                cont += p * V_hard[nx - 10]
        H_soft[x] = cont
        V_soft[x] = max(Fraction(x), cont)

    # Step 3: hard states 10 down to 0
    for x in range(10, -1, -1):
        cont = Fraction(0)
        for c, p in DECK_PROBS.items():
            if c == 1:
                cont += p * V_soft[x + 11]
            else:
                cont += p * V_hard[x + c]
        H_hard[x] = cont
        V_hard[x] = max(Fraction(x), cont)

    return V_hard, H_hard, V_soft, H_soft


# =============================================================================
# 2. TERMINAL DISTRIBUTIONS & SYMMETRIC 22x22 PAYOFF MATRIX (Ace = 1)
# =============================================================================

def terminal_distribution(threshold):
    """
    Exact terminal score distribution from x = 0 under pure threshold strategy T:
    draw while score < T; stop once score >= T (or bust > 21).
    """
    dist = {}
    for x in range(TARGET, -1, -1):
        if x >= threshold:
            dist[x] = {x: Fraction(1)}
        else:
            d = {}
            for c, p in DECK_PROBS.items():
                nx = x + c
                if nx > TARGET:
                    d[BUST] = d.get(BUST, Fraction(0)) + p
                else:
                    for outcome, prob in dist[nx].items():
                        d[outcome] = d.get(outcome, Fraction(0)) + p * prob
            dist[x] = d
    assert sum(dist[0].values()) == Fraction(1)
    return dist[0]


def symmetric_payoff(dist_S, dist_T):
    """U(S, T) = Pr(X_S > X_T) + 0.5 * Pr(X_S = X_T), with BUST = -1."""
    payoff = Fraction(0)
    for xS, pS in dist_S.items():
        for xT, pT in dist_T.items():
            if xS > xT:
                payoff += pS * pT
            elif xS == xT:
                payoff += pS * pT * Fraction(1, 2)
    return payoff


def build_symmetric_matrix(dists):
    n = len(dists)
    U = [[Fraction(0)] * n for _ in range(n)]
    for s in range(n):
        U[s][s] = Fraction(1, 2)
        for t in range(s + 1, n):
            val = symmetric_payoff(dists[s], dists[t])
            U[s][t] = val
            U[t][s] = Fraction(1) - val
    return U


# =============================================================================
# 3. EXACT NASH EQUILIBRIUM SOLVER (PURE CHECK + EXACT RATIONAL SIMPLEX)
# =============================================================================

def solve_symmetric_mixed_nash(U):
    """
    Exact rational Simplex (Bland's rule) for a symmetric constant-sum-1 game.
    Shifts payoffs to M_ij = U_ij + 1 > 0 (value 3/2) and solves:
        maximize sum_j y_j   subject to   M y <= 1, y >= 0.
    Normalizing q = y / sum(y) yields an exact symmetric Nash equilibrium (q, q).
    """
    n = len(U)
    tableau = []
    for i in range(n):
        row = [U[i][j] + Fraction(1) for j in range(n)]
        row += [Fraction(1) if k == i else Fraction(0) for k in range(n)]
        row.append(Fraction(1))
        tableau.append(row)
    tableau.append([Fraction(-1)] * n + [Fraction(0)] * (n + 1))
    basis = list(range(n, 2 * n))

    while True:
        enter = next((c for c in range(2 * n) if tableau[n][c] < 0), None)
        if enter is None:
            break
        leave = None
        min_ratio = None
        for r in range(n):
            a = tableau[r][enter]
            if a > 0:
                ratio = tableau[r][-1] / a
                if (
                    leave is None
                    or ratio < min_ratio
                    or (ratio == min_ratio and basis[r] < basis[leave])
                ):
                    min_ratio = ratio
                    leave = r
        if leave is None:
            raise RuntimeError("Unbounded LP encountered.")

        pivot = tableau[leave][enter]
        tableau[leave] = [val / pivot for val in tableau[leave]]
        for r in range(n + 1):
            if r != leave and tableau[r][enter] != 0:
                factor = tableau[r][enter]
                tableau[r] = [
                    tableau[r][c] - factor * tableau[leave][c]
                    for c in range(2 * n + 1)
                ]
        basis[leave] = enter

    y = [Fraction(0)] * n
    for r in range(n):
        if basis[r] < n:
            y[basis[r]] = tableau[r][-1]
    total_y = sum(y)
    q = [val / total_y for val in y]

    # Exact verification of the Nash guarantee
    assert sum(q) == Fraction(1)
    assert all(p >= 0 for p in q)
    for i in range(n):
        assert sum(U[i][j] * q[j] for j in range(n)) <= Fraction(1, 2)
    return q


def analyze_nash(U):
    n = len(U)
    # Check for pure Nash equilibria first
    pure_strict = []
    pure_weak = []
    for t in range(n):
        margins = [(U[t][s] - Fraction(1, 2), s) for s in range(n) if s != t]
        min_margin, closest_s = min(margins, key=lambda item: item[0])
        if min_margin > 0:
            pure_strict.append((t, min_margin, closest_s))
        elif min_margin == 0:
            pure_weak.append((t, closest_s))

    if pure_strict:
        return "pure_strict", pure_strict
    if pure_weak:
        return "pure_weak", pure_weak
    q = solve_symmetric_mixed_nash(U)
    return "mixed", q


# =============================================================================
# 4. CASINO ASYMMETRY (DOUBLE-BUST -> HOUSE) & STACKELBERG DEALER THRESHOLD
# =============================================================================

def casino_house_score(dist_D, dist_P):
    """
    House win-or-tie score in [0, 1]:
      - Player bust (-1) -> House wins (1), even if House also busts.
      - Player non-bust & House bust -> Player wins (0).
      - Both non-bust -> higher score wins; tie = 1/2.
    Casino house edge on an even-money bet is 2 * score - 1.
    """
    score = Fraction(0)
    for xD, pD in dist_D.items():
        for xP, pP in dist_P.items():
            prob = pD * pP
            if xP == BUST:
                score += prob
            elif xD == BUST:
                continue
            elif xD > xP:
                score += prob
            elif xD == xP:
                score += prob * Fraction(1, 2)
    return score


def analyze_stackelberg(dists):
    """
    House commits publicly to threshold D; Player picks best response P*(D)
    minimizing house edge. Returns full Stackelberg table over D = 0..21.
    """
    n = len(dists)
    results = []
    for D in range(n):
        edges = [
            (2 * casino_house_score(dists[D], dists[P]) - Fraction(1), P)
            for P in range(n)
        ]
        min_edge = min(e for e, _ in edges)
        best_Ps = [P for e, P in edges if e == min_edge]
        results.append((D, best_Ps, min_edge))
    return results


def export_matrix_csv(U, filename="blackjack_symmetric_22x22_exact.csv"):
    n = len(U)
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["S\\T"] + list(range(n)))
        for s in range(n):
            writer.writerow([s] + [f"{U[s][t].numerator}/{U[s][t].denominator}" for t in range(n)])


# =============================================================================
# MAIN REPORT
# =============================================================================

def main():
    print("=" * 74)
    print("1. SINGLE-PLAYER SCORE MAXIMIZATION (ACE = 1)")
    print("=" * 74)
    V, H = single_player_fixed_ace()
    first_stop = next(x for x in range(TARGET + 1) if Fraction(x) >= H[x])
    print(f"Optimal stopping threshold (Ace = 1): x = {first_stop}")
    print(f"V(0)  = {float(V[0]):.6f}")
    print(f"H(11) = {H[11]} = {float(H[11]):.6f}  (> 11 -> Draw)")
    print(f"H(12) = {H[12]} = {float(H[12]):.6f}  (< 12 -> Stop)")
    print("\nState |    V(x)   |    H(x)   | Action")
    print("-" * 40)
    for x in range(15):
        action = "Draw" if H[x] > x else "Stop"
        print(f"  {x:2d}  | {float(V[x]):9.5f} | {float(H[x]):9.5f} | {action}")

    print("\n" + "=" * 74)
    print("1B. SINGLE-PLAYER SCORE MAXIMIZATION (FLEXIBLE ACE = 1 OR 11)")
    print("=" * 74)
    Vh, Hh, Vs, Hs = single_player_flexible_ace()
    hard_stop = next(x for x in range(TARGET + 1) if Fraction(x) >= Hh[x])
    soft_stop = next(x for x in range(11, TARGET + 1) if Fraction(x) >= Hs[x])
    print(f"Hard stopping threshold: {hard_stop}  (H_hard(12) = {Hh[12]} = {float(Hh[12]):.6f})")
    print(f"Soft stopping threshold: {soft_stop}  (H_soft(16) = {Hs[16]} = {float(Hs[16]):.6f}, "
          f"H_soft(17) = {Hs[17]} = {float(Hs[17]):.6f})")
    print(f"V_hard(0) = {float(Vh[0]):.6f}")

    print("\n" + "=" * 74)
    print("2. SYMMETRIC 2-PLAYER GAME (ACE = 1): BEST RESPONSES & NASH EQUILIBRIUM")
    print("=" * 74)
    dists = [terminal_distribution(T) for T in range(TARGET + 1)]
    U = build_symmetric_matrix(dists)
    export_matrix_csv(U)

    print("  T | Bust(T)  | BR(T) | Max Payoff U(BR, T)")
    print("-" * 46)
    for T in range(10, TARGET + 1):
        max_u = max(U[S][T] for S in range(TARGET + 1))
        brs = [S for S in range(TARGET + 1) if U[S][T] == max_u]
        bust_p = dists[T].get(BUST, Fraction(0))
        print(f" {T:2d} | {float(bust_p):7.4f}  | {str(brs):5s} | {float(max_u):.6f}")

    eq_type, eq_data = analyze_nash(U)
    print("\n--- EXACT NASH EQUILIBRIUM RESULT ---")
    if eq_type == "pure_strict":
        for t, margin, closest_s in eq_data:
            print(f"UNIQUE STRICT PURE NASH EQUILIBRIUM: ({t}, {t}) (unique even in mixed strategies)")
            print(f"Closest rival threshold: T = {closest_s}")
            print(f"U({t}, {closest_s}) = {float(U[t][closest_s]):.8f}")
            print(f"Exact minimum margin U({t}, {closest_s}) - 1/2 =")
            print(f"  float : {float(margin):.10e}")
            print(f"  exact : {margin.numerator} / {margin.denominator}")
    elif eq_type == "pure_weak":
        print(f"WEAK PURE NASH EQUILIBRIUM: {eq_data}")
    else:
        q = eq_data
        print("NO PURE NASH EQUILIBRIUM. EXACT SYMMETRIC MIXED NASH EQUILIBRIUM:")
        for t, prob in enumerate(q):
            if prob > 0:
                print(f"  T = {t:2d} : prob = {float(prob):.8f}  (exact: {prob})")
        print("\nPayoff of each pure threshold i against equilibrium mixture q:")
        for i in range(12, TARGET + 1):
            val = sum(U[i][j] * q[j] for j in range(TARGET + 1))
            tag = " <-- support" if q[i] > 0 else ""
            print(f"  U({i:2d}, q) = {float(val):.8f}{tag}")

    print("\n" + "=" * 74)
    print("3. CASINO ASYMMETRY (DOUBLE-BUST -> HOUSE): STACKELBERG DEALER THRESHOLD")
    print("=" * 74)
    stack = analyze_stackelberg(dists)
    best_edge = max(edge for _, _, edge in stack)
    best_Ds = [D for D, _, edge in stack if edge == best_edge]

    print("Dealer D | Dealer Bust | Player BR(D) | House Edge (%) | House Score")
    print("-" * 70)
    for D, best_Ps, edge in stack:
        if 12 <= D <= TARGET:
            bust_d = dists[D].get(BUST, Fraction(0))
            score = (edge + Fraction(1)) / 2
            mark = " <-- OPTIMAL D*" if D in best_Ds else (" <-- Casino 17" if D == 17 else "")
            print(
                f"   {D:2d}    |   {float(bust_d)*100:6.2f}%   | "
                f"{str(best_Ps):12s} |   {float(edge)*100:+8.4f}%    |  {float(score):.6f}{mark}"
            )

    print(f"\nGlobal Stackelberg optimal dealer threshold (over D = 0..21): D* = {best_Ds}")
    print(f"Maximum guaranteed House Edge = {float(best_edge)*100:+.6f}%")
    print("\nSaved exact 22x22 symmetric payoff matrix to: blackjack_symmetric_22x22_exact.csv")


if __name__ == "__main__":
    main()

