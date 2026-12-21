#!/usr/bin/env python3
"""
Exact rational verification extensions for Simplified Blackjack (target 21):
  1. Unconstrained Bellman optimality check (Ace = 1):
       - Verifies whether (17, 17) is a Nash equilibrium over ALL state-dependent
         stopping policies (not only threshold strategies).
       - Verifies whether Stackelberg best responses against D in 12..21 are
         pure threshold policies (no non-threshold "holes").
  2. Flexible Ace (1 or 11) competitive & casino analysis:
       - Exact Stackelberg house edge over dealer rules (D_hard, D_soft),
         highlighting S17 vs H17 and the global optimum against an unconstrained
         Bellman-optimal player.
       - Checks whether any pure (T_hard, T_soft) rule is a Nash equilibrium
         over all state-dependent policies in the symmetric flexible-Ace game.
"""

from fractions import Fraction

TARGET = 21
BUST = -1

DECK_PROBS = {c: Fraction(1, 13) for c in range(1, 10)}
DECK_PROBS[10] = Fraction(4, 13)
assert sum(DECK_PROBS.values()) == Fraction(1)


# =============================================================================
# HELPER FUNCTIONS: DISTRIBUTIONS & PAYOFFS
# =============================================================================

def terminal_dist_fixed(threshold):
    """Exact terminal distribution from x=0 under fixed-Ace threshold T."""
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
                    for out, prob in dist[nx].items():
                        d[out] = d.get(out, Fraction(0)) + p * prob
            dist[x] = d
    assert sum(dist[0].values()) == Fraction(1)
    return dist[0]


def terminal_dist_flexible(T_hard, T_soft):
    """
    Exact terminal distribution from (0, hard) with flexible Ace (1 or 11).
    Stops on hard total x >= T_hard, and on soft total x >= T_soft.
    """
    dist_hard = {}
    dist_soft = {}

    # Step 1: hard states 21 down to 11
    for x in range(TARGET, 10, -1):
        if x >= T_hard:
            dist_hard[x] = {x: Fraction(1)}
        else:
            d = {}
            for c, p in DECK_PROBS.items():
                nx = x + c
                if nx > TARGET:
                    d[BUST] = d.get(BUST, Fraction(0)) + p
                else:
                    for out, prob in dist_hard[nx].items():
                        d[out] = d.get(out, Fraction(0)) + p * prob
            dist_hard[x] = d

    # Step 2: soft states 21 down to 11
    for x in range(TARGET, 10, -1):
        if x >= T_soft:
            dist_soft[x] = {x: Fraction(1)}
        else:
            d = {}
            for c, p in DECK_PROBS.items():
                nx = x + c
                nxt = dist_soft[nx] if nx <= TARGET else dist_hard[nx - 10]
                for out, prob in nxt.items():
                    d[out] = d.get(out, Fraction(0)) + p * prob
            dist_soft[x] = d

    # Step 3: hard states 10 down to 0
    for x in range(10, -1, -1):
        if x >= T_hard:
            dist_hard[x] = {x: Fraction(1)}
        else:
            d = {}
            for c, p in DECK_PROBS.items():
                nxt = dist_soft[x + 11] if c == 1 else dist_hard[x + c]
                for out, prob in nxt.items():
                    d[out] = d.get(out, Fraction(0)) + p * prob
            dist_hard[x] = d

    assert sum(dist_hard[0].values()) == Fraction(1)
    return dist_hard[0]


def stop_payoffs(dist_opp, mode):
    """
    Returns (bust_val, stop_val_dict) for a player facing dist_opp:
      - mode == 'symmetric': bust ties opponent bust (1/2).
      - mode == 'casino_player': player bust always loses (0), even on double bust.
    """
    if mode == "symmetric":
        bust_val = Fraction(1, 2) * dist_opp.get(BUST, Fraction(0))
    elif mode == "casino_player":
        bust_val = Fraction(0)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    stop_val = {}
    for x in range(TARGET + 1):
        val = Fraction(0)
        for y, py in dist_opp.items():
            if y < x:  # includes BUST = -1
                val += py
            elif y == x:
                val += Fraction(1, 2) * py
        stop_val[x] = val
    return bust_val, stop_val


# =============================================================================
# UNCONSTRAINED BELLMAN BEST RESPONSES
# =============================================================================

def bellman_fixed(dist_opp, mode):
    """Exact unconstrained optimal stopping policy against dist_opp (Ace = 1)."""
    bust_val, stop_val = stop_payoffs(dist_opp, mode)
    W = {}
    action = {}
    for x in range(TARGET, -1, -1):
        cont = Fraction(0)
        for c, p in DECK_PROBS.items():
            nx = x + c
            cont += p * (W[nx] if nx <= TARGET else bust_val)
        if cont > stop_val[x]:
            W[x] = cont
            action[x] = "D"
        elif stop_val[x] > cont:
            W[x] = stop_val[x]
            action[x] = "S"
        else:
            W[x] = stop_val[x]
            action[x] = "T"  # exact tie
    return W, action


def bellman_flexible(dist_opp, mode):
    """Exact unconstrained optimal stopping policy against dist_opp (Ace = 1/11)."""
    bust_val, stop_val = stop_payoffs(dist_opp, mode)
    Wh, Ws = {}, {}
    ah, as_ = {}, {}

    # Step 1: hard 21..11
    for x in range(TARGET, 10, -1):
        cont = sum(
            p * (Wh[x + c] if x + c <= TARGET else bust_val)
            for c, p in DECK_PROBS.items()
        )
        if cont > stop_val[x]:
            Wh[x], ah[x] = cont, "D"
        elif stop_val[x] > cont:
            Wh[x], ah[x] = stop_val[x], "S"
        else:
            Wh[x], ah[x] = stop_val[x], "T"

    # Step 2: soft 21..11
    for x in range(TARGET, 10, -1):
        cont = sum(
            p * (Ws[x + c] if x + c <= TARGET else Wh[x + c - 10])
            for c, p in DECK_PROBS.items()
        )
        if cont > stop_val[x]:
            Ws[x], as_[x] = cont, "D"
        elif stop_val[x] > cont:
            Ws[x], as_[x] = stop_val[x], "S"
        else:
            Ws[x], as_[x] = stop_val[x], "T"

    # Step 3: hard 10..0
    for x in range(10, -1, -1):
        cont = sum(
            p * (Ws[x + 11] if c == 1 else Wh[x + c])
            for c, p in DECK_PROBS.items()
        )
        if cont > stop_val[x]:
            Wh[x], ah[x] = cont, "D"
        elif stop_val[x] > cont:
            Wh[x], ah[x] = stop_val[x], "S"
        else:
            Wh[x], ah[x] = stop_val[x], "T"

    return Wh, Ws, ah, as_


def describe_threshold(actions, low, high):
    """Checks whether an action dict over [low..high] is a clean threshold."""
    draws = [x for x in range(low, high + 1) if actions[x] == "D"]
    stops = [x for x in range(low, high + 1) if actions[x] == "S"]
    ties = [x for x in range(low, high + 1) if actions[x] == "T"]
    max_d = max(draws) if draws else low - 1
    min_s = min(stops) if stops else high + 1
    if max_d < min_s:
        t_str = f"T={max_d + 1}" + (f" (tie at {ties})" if ties else "")
        return True, max_d + 1, t_str
    pattern = "".join(f"{x}:{actions[x]} " for x in range(low, high + 1))
    return False, None, f"NON-THRESHOLD [{pattern.strip()}]"


# =============================================================================
# MAIN VERIFICATION REPORT
# =============================================================================

def main():
    print("=" * 78)
    print("1. UNCONSTRAINED BELLMAN CHECK (ACE = 1) — SYMMETRIC GAME AGAINST T = 17")
    print("=" * 78)
    dist17 = terminal_dist_fixed(17)
    W_sym, act_sym = bellman_fixed(dist17, "symmetric")
    is_thr, thr, desc = describe_threshold(act_sym, 0, 21)
    print(f"Best unconstrained payoff against T=17 : W(0) = {W_sym[0]} = {float(W_sym[0]):.10f}")
    print(f"Exact equality W(0) == 1/2?            : {W_sym[0] == Fraction(1, 2)}")
    print(f"Optimal unconstrained policy           : {desc}")
    print("Actions 11..21:", " ".join(f"{x}:{act_sym[x]}" for x in range(11, 22)))

    print("\n" + "=" * 78)
    print("2. UNCONSTRAINED BELLMAN CHECK (ACE = 1) — CASINO STACKELBERG (D = 12..21)")
    print("=" * 78)
    print("Dealer D | Unconstrained Player Policy | House Edge (%) | Clean Threshold?")
    print("-" * 78)
    for D in range(12, 22):
        distD = terminal_dist_fixed(D)
        Wp, actp = bellman_fixed(distD, "casino_player")
        edge = Fraction(1) - 2 * Wp[0]
        is_thr, _, desc = describe_threshold(actp, 0, 21)
        print(f"   {D:2d}    | {desc:27s} |   {float(edge)*100:+8.4f}%    | {is_thr}")

    print("\n" + "=" * 78)
    print("3. FLEXIBLE ACE (1/11) — CASINO STACKELBERG: S-RULES vs H-RULES (12..21)")
    print("=" * 78)
    print("Rule | Dealer (Th,Ts) | Dealer Bust | Player Opt (Hard, Soft) | House Edge (%)")
    print("-" * 78)
    all_rules = []
    for Dh in range(12, 22):
        # S-rule: stand on soft Dh (Ts = Dh); H-rule: hit soft Dh (Ts = min(Dh+1, 21))
        candidates = [(f"S{Dh}", Dh, Dh)]
        if Dh < 21:
            candidates.append((f"H{Dh}", Dh, Dh + 1))
        for label, th, ts in candidates:
            distD = terminal_dist_flexible(th, ts)
            Wh, Ws, ah, as_ = bellman_flexible(distD, "casino_player")
            edge = Fraction(1) - 2 * Wh[0]
            bust = distD.get(BUST, Fraction(0))
            _, _, desc_h = describe_threshold(ah, 0, 21)
            _, _, desc_s = describe_threshold(as_, 11, 21)
            all_rules.append((edge, label, th, ts, bust, desc_h, desc_s))
            if 15 <= Dh <= 19:
                print(
                    f"{label:4s} |    ({th:2d}, {ts:2d})    |   {float(bust)*100:6.2f}%   | "
                    f"({desc_h:5s}, {desc_s:5s})           |   {float(edge)*100:+8.4f}%"
                )

    # Also search ALL pairs (Dh, Ds) with 12 <= Dh <= 21 and 12 <= Ds <= 21
    best_global = None
    for Dh in range(12, 22):
        for Ds in range(12, 22):
            distD = terminal_dist_flexible(Dh, Ds)
            Wh, Ws, ah, as_ = bellman_flexible(distD, "casino_player")
            edge = Fraction(1) - 2 * Wh[0]
            if best_global is None or edge > best_global[0]:
                _, _, dh_str = describe_threshold(ah, 0, 21)
                _, _, ds_str = describe_threshold(as_, 11, 21)
                best_global = (edge, Dh, Ds, dh_str, ds_str)

    # Exact S17 vs H17 comparison
    s17 = next(r for r in all_rules if r[1] == "S17")
    h17 = next(r for r in all_rules if r[1] == "H17")
    diff_h17_s17 = h17[0] - s17[0]
    print("\n--- EXACT S17 vs H17 SUMMARY (FLEXIBLE ACE, NO UPCARD) ---")
    print(f"S17 House Edge = {float(s17[0])*100:+.6f}%  (Player BR: hard {s17[5]}, soft {s17[6]})")
    print(f"H17 House Edge = {float(h17[0])*100:+.6f}%  (Player BR: hard {h17[5]}, soft {h17[6]})")
    print(f"H17 - S17 diff = {float(diff_h17_s17)*100:+.6f} percentage points")
    print(
        f"Global optimal dealer rule over ALL (Dh, Ds) in [12..21]^2: "
        f"(Dh={best_global[1]}, Ds={best_global[2]}) -> Edge = {float(best_global[0])*100:+.6f}% "
        f"(Player BR: hard {best_global[3]}, soft {best_global[4]})"
    )

    print("\n" + "=" * 78)
    print("4. FLEXIBLE ACE (1/11) — SYMMETRIC GAME: CHECKING PURE NASH EQUILIBRIA")
    print("=" * 78)
    exact_nash = []
    closest = None
    for Th in range(14, 20):
        for Ts in range(Th, 22):
            dist = terminal_dist_flexible(Th, Ts)
            Wh, Ws, ah, as_ = bellman_flexible(dist, "symmetric")
            exploit = Wh[0] - Fraction(1, 2)
            _, _, dh_str = describe_threshold(ah, 0, 21)
            _, _, ds_str = describe_threshold(as_, 11, 21)
            if exploit == 0:
                exact_nash.append((Th, Ts, dh_str, ds_str))
            if closest is None or exploit < closest[0]:
                closest = (exploit, Th, Ts, dh_str, ds_str)

    if exact_nash:
        print("EXACT PURE NASH EQUILIBRIA OVER ALL STATE-DEPENDENT POLICIES:")
        for Th, Ts, dh_str, ds_str in exact_nash:
            print(f"  (Th={Th}, Ts={Ts}) -> Unconstrained BR: hard {dh_str}, soft {ds_str}")
    else:
        print("No pure (Th, Ts) equilibrium found in [14..19] x [Th..21].")
        print(
            f"Least exploitable pure rule: (Th={closest[1]}, Ts={closest[2]}), "
            f"max deviation gain = {float(closest[0]):.8f} "
            f"(BR: hard {closest[3]}, soft {closest[4]})"
        )


if __name__ == "__main__":
    main()
