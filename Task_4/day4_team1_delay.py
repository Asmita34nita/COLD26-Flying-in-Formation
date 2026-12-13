"""COLD'26 Day 4 - Team 1: Delay.

Write the functions marked TODO (C1-C5: the functions and the experiments), then run:   python day4_team1_delay.py
C5 is the discrete-time (z-domain) view of the same loop.

Drones are labelled 1-4 (anticlockwise from the bottom-left corner). In the code, drone n is index n-1
in every array, list and edge list.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from common import H, GRAPHS, random_start, cable_error, formation_error
from day1_team1_graphs import laplacian, eigenvalues
from day1_team2_simulator import time_below

DT = 0.01
TAU = 0.1      # delay [s]
K = 1.0


def simulate_delayed(p_init, edges, t_end, tau=TAU, k=K, gusts=(), offsets=H, dt=DT):
    """C1. Formation law in which every command is computed from the positions tau seconds earlier.
    Before t = 0 the positions are p_init. gusts = [(time, drone index, push), ...] act on the current positions.
    Returns times (T,) and positions (T, 4, 2)."""
    # What this function must do, step by step:
    # 1. L = laplacian(edges); the delay in steps is d = int(round(tau / dt)) (0.1 s / 0.01 s = 10 steps).
    # 2. Make a "memory" list of past positions. Before t = 0 the drones sat at p_init, so start it with
    #    d + 1 copies of p_init. The FIRST entry is always the position from tau ago, the LAST entry is now.
    # 3. Sort the gusts by time. Repeat for t_end / dt steps (t = step * dt):
    #    a. If a gust is due (its time <= t): add its push to that drone's CURRENT position p, and also put
    #       the pushed p in the last entry of the memory (the drone is moved now, but the others only see it
    #       tau later).
    #    b. old = the first entry of the memory.  Move:  p = p - dt * k * L @ (old - offsets).
    #    c. Add the new p at the end of the memory and remove the first entry (the list keeps d + 1 entries).
    #    d. Store the time (step + 1) * dt and the position p.
    # 4. Return the times and positions as numpy arrays.
    # Check: with tau = 0 this must give the same result as the Day 1 simulator.
    raise NotImplementedError("C1: write simulate_delayed")


def converges(edges, k, tau=TAU, t_end=40.0, seed=1):
    """Given. True if the formation error is still shrinking at the end of a run from random_start(seed)."""
    ts, ps = simulate_delayed(random_start(seed), edges, t_end, tau=tau, k=k)
    if not np.all(np.isfinite(ps[-1])):
        return False
    err = np.array([formation_error(p) for p in ps])
    if err[-1] < 1e-6:                           # already reached the target
        return True
    n = int(round(10.0 / DT))                    # otherwise: compare the last 10 s with the 10 s before
    return err[-n:].max() < err[-2 * n:-n].max()


def max_stable_gain(edges, tau=TAU, k_hi=10.0, tol=0.05):
    """C2. Return the largest gain (to within tol) for which the formation converges. Use converges(...)."""
    # What this function must do:
    # converges(edges, k, tau) tells you whether gain k works. Small gains work, large ones do not, so the
    # answer lies between lo = 0 and hi = k_hi. Repeat while hi - lo > tol:
    #    try the middle  mid = (lo + hi) / 2;  if it converges, the limit is above it (lo = mid),
    #    otherwise the limit is below it (hi = mid).
    # Return lo (the largest gain known to work). This is called bisection.
    raise NotImplementedError("C2: write max_stable_gain")


def max_delay(edges, k=K, tau_hi=1.0, tol=0.005):
    """C4. Return the largest delay (to within tol) for which the formation converges with gain k."""
    # What this function must do:
    # Exactly the same bisection as max_stable_gain, but now the gain k is fixed and the DELAY is the unknown,
    # between 0 and tau_hi:  converges(edges, k, mid)  for each middle delay mid.
    raise NotImplementedError("C4: write max_delay")


# ---------------------------------------------------------------------------
# Given: printing and plotting helpers for the experiments.

def print_c2_table(rows):
    """rows: list of (graph name, lambda_n, predicted, predicted with tau + DT/2, measured)."""
    print(f"C2: largest stable gain with tau = {TAU} s")
    print("    (each 0.01 s update adds about half a step of delay, so the second prediction uses tau + DT/2)")
    print(f"{'graph':<12}{'lambda_n':>10}{'predicted':>12}{'measured':>11}")
    for name, lam_n, pred, pred_half, meas in rows:
        print(f"{name:<12}{lam_n:>10.3f}{pred:>12.2f}{meas:>11.2f}")


def plot_recovery(gains, curves, times, graph):
    """gains: the gains tried; curves: list of (ts, cable error over time), one per gain;
    times: time to < 1 mm for each gain (None if never). Prints the table and saves the plots."""
    print(f"\nC3: push drone 3 by (0, 0.3) m on a finished square ({graph}, tau = {TAU} s)")
    print(f"{'gain k':>8}{'time to < 1 mm [s]':>21}")
    for k, tb in zip(gains, times):
        print(f"{k:>8.1f}{(f'{tb:.2f}' if tb is not None else 'never'):>21}")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for k, (ts, err) in zip(gains, curves):
        ax[0].semilogy(ts, np.clip(err, 1e-8, None), label=f"k = {k}")
    ax[0].axhline(1e-3, ls="--", color="gray", lw=0.8)
    ax[0].set(xlabel="time [s]", ylabel="cable error [m]", title="Recovery after a push", xlim=(0, 15), ylim=(1e-6, 1))
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(gains, [t if t is not None else np.nan for t in times], "o-")
    ax[1].set(xlabel="gain k", ylabel="time to < 1 mm [s]", title="Recovery time against gain")
    for a in ax:
        a.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig("day4_team1_best_gain.png", dpi=120)


# ---------------------------------------------------------------------------
# Team 1 writes the experiments too.

def experiment_c2():
    """C2. For every graph in GRAPHS: lambda_n, the predicted limit, the prediction with tau + DT/2,
    and the measured limit. Print them with print_c2_table(rows)."""
    # What this function must do, step by step:
    # 1. rows = []
    # 2. for name, edges in GRAPHS.items():
    #       lam_n = eigenvalues(laplacian(edges))[-1]           (largest eigenvalue: the last one, Day 1)
    #       predicted = np.pi / (2 * lam_n * TAU)               (P2: k * lam_n * tau < pi / 2, solved for k)
    #       predicted_half = np.pi / (2 * lam_n * (TAU + DT / 2))   (the same with half a step more delay)
    #       measured = max_stable_gain(edges)                   (your bisection; a few seconds per graph)
    #       rows.append((name, lam_n, predicted, predicted_half, measured))
    # 3. print_c2_table(rows)                                   (given)
    raise NotImplementedError("C2: write experiment_c2")


def experiment_c3(graph="ring", gains=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)):
    """C3. For each gain: start from the finished square H, push drone 3 by (0, 0.3) m at t = 0,
    simulate 25 s with the delay, and find the time for the cable error to stay below 1 mm.
    Show the results with plot_recovery(gains, curves, times, graph)."""
    # What this function must do, step by step:
    # 1. curves, times = [], []
    # 2. for k in gains:
    #       ts, ps = simulate_delayed(H, GRAPHS[graph], 25.0, k=k, gusts=[(0.0, 2, (0.0, 0.3))])
    #           (start from the finished square H; at t = 0 drone 3 (index 2) is pushed 0.3 m up.
    #            The same start and push for every gain, so that only k changes.)
    #       err = np.array([cable_error(p) for p in ps])          (cable error of every frame)
    #       curves.append((ts, err))
    #       times.append(time_below(ts, err, 1e-3))                (Day 1: when it STAYS below 1 mm, or None)
    # 3. plot_recovery(gains, curves, times, graph)               (given: prints the table and plots)
    raise NotImplementedError("C3: write experiment_c3")


def experiment_c4(graph="ring"):
    """C4. Print the predicted largest delay on the graph with gain K, the prediction minus half a step,
    and the measured largest delay."""
    # What this function must do, step by step:
    # 1. edges = GRAPHS[graph]; lam_n = the LAST (largest) entry of eigenvalues(laplacian(edges)).
    # 2. P2 says the loop is stable while  K * lam_n * tau < pi / 2.  Solve it for tau:
    #        pred = pi / (2 * K * lam_n)                       (use np.pi)
    # 3. The simulation adds about half a step of delay, so the second prediction is  pred - DT / 2.
    # 4. measured = max_delay(edges)                          (your bisection; it takes a few seconds)
    # 5. Print them with the given helper:  print_c4_result(graph, pred, pred - DT / 2, measured)
    raise NotImplementedError("C4: write experiment_c4")


def print_c4_result(graph, pred, pred_half, measured):
    """Given. Prints the C4 result."""
    print(f"\nC4: largest delay on the {graph} with k = {K}: predicted {pred:.3f} s "
          f"(minus half a step: {pred_half:.3f} s), measured {measured:.3f} s")


def print_c5_limits(rows):
    """Given. rows: list of (graph name, lambda_n, continuous limit, discrete limit)."""
    print(f"\nC5 (a): continuous and discrete limits (tau = {TAU} s, dt = {DT} s, d = {int(round(TAU / DT))} steps)")
    print(f"{'graph':<12}{'lambda_n':>10}{'continuous':>12}{'discrete':>10}")
    for name, lam_n, cont, disc in rows:
        print(f"{name:<12}{lam_n:>10.3f}{cont:>12.2f}{disc:>10.3f}")


def print_c5_rates(graph, rows):
    """Given. rows: list of (gain k, largest |pole| r, decay rate [1/s], predicted time [s])."""
    print(f"\nC5 (b): on the {graph}, slowest pole against the gain (push of 0.3 m, recovery to 1 mm)")
    print(f"{'gain k':>8}{'max |pole|':>12}{'rate [1/s]':>12}{'predicted time [s]':>20}")
    for k, r, rate, t_pred in rows:
        print(f"{k:>8.1f}{r:>12.4f}{rate:>12.2f}{t_pred:>20.2f}")


# ---------------------------------------------------------------------------
# C5: the same loop in discrete time (z-domain).
#
# The simulation updates every DT with positions d = tau / DT steps old. For one pattern (eigenvalue lam of L)
#     e[m+1] = e[m] - a e[m-d],   a = k lam DT,
# so with a disturbance w[m] added at each step the transfer function is
#     G(z) = E(z) / W(z) = z^d / (z^(d+1) - z^d + a),
# and the loop is stable exactly when every root of z^(d+1) - z^d + a lies inside the unit circle |z| < 1.

def plot_poles(lam, gains, tau=TAU, dt=DT, filename="day4_team1_poles.png"):
    """Given. Draw the poles of G(z) for one eigenvalue lam and several gains, with the unit circle."""
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(th), np.sin(th), "k-", lw=0.8)
    for k in gains:
        z = discrete_poles(k, lam, tau, dt)
        ax.plot(z.real, z.imag, "o", ms=4, label=f"k = {k:g} (max |z| = {np.abs(z).max():.3f})")
    ax.set(title=f"Poles of the delayed loop, lambda = {lam:g}, d = {int(round(tau / dt))} steps",
           xlabel="Re z", ylabel="Im z", aspect="equal", xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(filename, dpi=120)


def discrete_poles(k, lam, tau=TAU, dt=DT):
    """C5. Return the poles of G(z) for gain k and eigenvalue lam: the roots of z^(d+1) - z^d + k lam dt."""
    # What this function must do, step by step:
    # 1. d = int(round(tau / dt))  (0.1 / 0.01 = 10 steps of delay) and a = k * lam * dt.
    # 2. np.roots wants the coefficients of the polynomial, highest power first. z^(d+1) - z^d + a has d + 2 of
    #    them:  [1, -1, 0, 0, ..., 0, a]   (for d = 10: 1, -1, nine zeros, a).  Build it like this:
    #        coeffs = np.zeros(d + 2)
    #        coeffs[0] = 1.0          # z^(d+1)
    #        coeffs[1] -= 1.0         # - z^d
    #        coeffs[-1] += a          # + a
    #    (Use -= and += : for d = 0 there are only two coefficients and they become [1, -1 + a].)
    # 3. return np.roots(coeffs)      (d + 1 complex numbers: the poles)
    # Check: discrete_poles(1, 4, tau=0, dt=0.01) should give [0.96].
    raise NotImplementedError("C5: write discrete_poles")


def discrete_limit(lam, tau=TAU, dt=DT, k_hi=10.0, tol=1e-3):
    """C5. Return the largest gain (to within tol) for which every pole of G(z) is inside the unit circle."""
    # What this function must do, step by step (the same bisection as max_stable_gain):
    # 1. lo = 0.0, hi = k_hi.
    # 2. While hi - lo > tol:
    #       mid = (lo + hi) / 2
    #       stable = np.abs(discrete_poles(mid, lam, tau, dt)).max() < 1    (every pole inside the unit circle)
    #       if stable: lo = mid   (the limit is above mid)   else: hi = mid
    # 3. return lo
    # No simulation is needed, so this is instant. Check: discrete_limit(4) should be about 3.74.
    raise NotImplementedError("C5: write discrete_limit")


def experiment_c5(graph="ring", gains=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)):
    """C5. (a) For every graph: lambda_n, the continuous limit of P2, and the discrete limit; compare with your
    measured C2 limits. (b) On the graph, for every gain of C3: the largest |pole| over the non-zero eigenvalues,
    the decay rate -ln(r)/DT and the predicted recovery time ln(300)/rate (0.3 m down to 1 mm); compare with
    your C3 times. (c) plot_poles(lambda_n of the graph, a few gains including the discrete limit)."""
    # What this function must do, step by step:
    # (a) The limits of every graph.
    #     rows = []
    #     For each name, edges in GRAPHS.items():
    #         lam_n = the largest eigenvalue of laplacian(edges)       (Day 1 functions, last entry)
    #         continuous = np.pi / (2 * lam_n * TAU)                     (the rule of P2)
    #         discrete = discrete_limit(lam_n)
    #         rows.append((name, lam_n, continuous, discrete))
    #     print_c5_limits(rows)
    # (b) How fast the ring recovers, from the poles alone.
    #     lams = the eigenvalues of the graph's Laplacian that are NOT zero (keep those > 1e-9): on the ring 2, 2, 4.
    #     (The zero eigenvalue is the whole square shifting, which is not an error.)
    #     rows = []
    #     For each k in gains:
    #         r = the largest |pole| over all those eigenvalues:
    #             r = max(np.abs(discrete_poles(k, lam)).max() for lam in lams)
    #         Each step multiplies the slowest error by r, so it decays like r^m = exp(ln(r) * t / DT):
    #         rate = -np.log(r) / DT                       (per second)
    #         t_pred = np.log(300) / rate                  (time for 0.3 m to fall to 1 mm, since 0.3 / 0.001 = 300)
    #         rows.append((k, r, rate, t_pred))
    #     print_c5_rates(graph, rows)       then compare t_pred with your C3 times.
    # (c) lam_n = max(lams);  plot_poles(lam_n, (1.0, 2.0, 3.0, round(discrete_limit(lam_n), 2), 4.5))
    #     Look at the plot: which poles cross the unit circle as k grows?
    raise NotImplementedError("C5: write experiment_c5")


if __name__ == "__main__":
    class Record:                                       # everything printed also goes to a results file
        def __init__(self, filename):
            self.screen, self.file = sys.stdout, open(filename, "w")
        def write(self, text):
            self.screen.write(text)
            self.file.write(text)
        def flush(self):
            self.screen.flush()
            self.file.flush()
    sys.stdout = Record("day4_team1_delay_results.txt")
    for experiment in (experiment_c2, experiment_c3, experiment_c4, experiment_c5):
        try:
            experiment()
        except NotImplementedError as missing:
            print(missing)
    print("\nEverything above is saved in day4_team1_delay_results.txt.")
    sys.stdout.flush()
    plt.show()
