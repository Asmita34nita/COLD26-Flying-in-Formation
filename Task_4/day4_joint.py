"""COLD'26 Day 4 - Joint step: assembling the square with late information.

Both teams write this file together, using their finished Day 4 files (they must be in this folder).
Write the functions marked TODO (J1), then run:   python day4_joint.py

Drones are labelled 1-4. In the code, drone n is index n-1.
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from common import N, GRAPHS
from day1_team1_graphs import laplacian
from day4_team1_delay import max_stable_gain, TAU, DT
from day4_team2_assembly import (repulsion, closest_distance, corner_offsets, scattered_start, slot_error,
                                 plot_paths, animate_runs, KR, KS, R_HIT, RS, T_END, N_STARTS)

GRAPH = "ring"


# ---------------------------------------------------------------------------
# Given: printing and the worst-case plot and animation.

def print_header(k, n_starts):
    print(f"\nk = {k}, tau = {TAU} s, graph {GRAPH} (largest stable gain {max_stable_gain(GRAPHS[GRAPH]):.2f}), "
          f"{n_starts} random starts, repulsion and nudge on")
    print(f"{'assignment':<22}{'repulsion uses':<20}{'collisions':>11}{'worst d_min [m]':>17}{'not assembled':>15}")


def print_row(label, delayed, dmins, unfinished):
    """label: the assignment; delayed: True if the repulsion used delayed positions;
    dmins: d_min of every start; unfinished: number of starts whose final slot error is above 0.01 m."""
    use = "delayed positions" if delayed else "current positions"
    print(f"{label:<22}{use:<20}{int(np.sum(np.array(dmins) < R_HIT)):>6}/{len(dmins):<4}{min(dmins):>17.3f}{unfinished:>15}")


def show_worst_case(k, worst_case):
    """worst_case = (d_min, seed, label, delayed, ps, offsets) of the run with the smallest d_min.
    Plots its paths and returns its slow-motion animation."""
    dmin, seed, label, delayed, ps, offsets = worst_case
    title = f"k = {k}, worst case: seed {seed}\n{label}\n{'delayed' if delayed else 'current'} repulsion, d_min = {dmin:.3f} m"
    fig, ax = plt.subplots(figsize=(5, 5))
    plot_paths(ax, ps, title)
    fig.tight_layout()
    fig.savefig(f"day4_joint_k{k}.png", dpi=120)
    return animate_runs([(title, ps, offsets)])


# ---------------------------------------------------------------------------
# Both teams write these.

def assemble_delayed(p_init, offsets, k, rep_delayed, tau=TAU, kr=KR, ks=KS, dt=DT):
    """J1. Assemble the square for T_END seconds. The formation law always uses tau-old positions (Team 1's delay);
    the repulsion (with the nudge) uses tau-old positions if rep_delayed, else the current ones (as if each drone
    sensed the others itself). Before t = 0 the positions are p_init.
    Returns ps (T, 4, 2), d_min over the whole run, and the slot error at the end."""
    # What this function must do, step by step:
    # 1. Get the Laplacian of the ring:  L = laplacian(GRAPHS[GRAPH]).
    # 2. Work out how many steps the delay is:  d = tau / dt  (0.1 / 0.01 = 10 steps; use int(round(...))).
    # 3. Make a "memory" list of past positions. Before t = 0 the drones were sitting at p_init, so start
    #    the list with d + 1 copies of p_init. The FIRST entry of the list is always the position from tau ago.
    # 4. Repeat for T_END / dt steps:
    #    a. old = the first entry of the memory list (the positions tau seconds ago).
    #    b. Formation term: -k * L @ (old - offsets)        (it ALWAYS uses the old positions: Team 1's delay)
    #    c. Repulsion term: repulsion(positions, kr=kr, ks=ks), where positions is
    #         old  if rep_delayed is True   (the drones are told where the others were tau ago)
    #         p    if rep_delayed is False  (each drone senses the others right now)
    #    d. Velocity u = formation term + repulsion term;  move:  p = p + dt * u.
    #    e. Update the memory: add the new p at the END of the list and remove the FIRST entry,
    #       so the list always holds the last d + 1 positions.
    #    f. Store p, so you have the whole path at the end.
    # 5. Return three things: the array of all positions (shape (T, 4, 2)), the smallest closest_distance over
    #    all stored positions (the d_min of the run), and slot_error(final positions, offsets).
    # This is Team 1's simulate_delayed and Team 2's simulate_assembly put together: compare the two.
    raise NotImplementedError("J1: write assemble_delayed")


def run(k, n_starts=N_STARTS):
    """J1/J2. For both assignments (drone n to corner n, best assignment) and both kinds of repulsion (delayed,
    current), run every start scattered_start(1) ... scattered_start(n_starts) and print one row with print_row.
    Keep the run with the smallest d_min of all, and return show_worst_case(k, worst_case)."""
    print_header(k, n_starts)
    # What this function must do, step by step:
    # 1. There are four cases to test:
    #       assignment:  "drone n to corner n" (assign = False)  or  "best assignment" (assign = True)
    #       repulsion:   delayed positions (True)  or  current positions (False)
    #    so use two nested loops: one over the two assignments, one over the two kinds of repulsion.
    # 2. For each case, test every start seed = 1, 2, ..., n_starts (the SAME starts in every case, so the
    #    four rows can be compared fairly):
    #    a. p0 = scattered_start(seed)                          (the random start)
    #    b. offsets = corner_offsets(p0, assign)                (which corner each drone flies to)
    #    c. ps, dmin, err = assemble_delayed(p0, offsets, k, delayed)
    #    d. Save dmin in a list. If err > 0.01 the square did not form: add 1 to a "not assembled" counter.
    #    e. Keep the closest call of all: if this dmin is the smallest seen so far (over ALL cases), save
    #       worst_case = (dmin, seed, label, delayed, ps, offsets).
    # 3. After all the starts of one case: print_row(label, delayed, dmins, unfinished)  (one table row).
    # 4. After all four cases: return show_worst_case(k, worst_case)  (plots and animates the closest call).
    raise NotImplementedError("J1: write run")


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
    sys.stdout = Record("day4_joint_results.txt")
    anims = []                       # keep the animations in a list, or they stop
    for k in (1.0, 3.0):             # J1: k = 1, J2: k = 3
        try:
            anims.append(run(k))
        except NotImplementedError as missing:
            print(missing)
            break
    print("\nEverything above is saved in day4_joint_results.txt.")
    sys.stdout.flush()
    plt.show()
