"""COLD'26 Day 2 - Team 2: Gusts and failures.

Write the five functions that raise NotImplementedError (C1-C5), then run:   python day2_team2_robustness.py

Drones are labelled 1-4 (anticlockwise from the bottom-left corner). In the code, drone n is index n-1
in every array, list and edge list: e.g. b = [1, 0, 0, 0] means only drone 1 sees the leader.
"""
import itertools
import numpy as np
import matplotlib.pyplot as plt
from common import N, H, GRAPHS, neighbours, random_start, cable_error
from day1_team2_simulator import euler_step, formation_control, time_below

DT = 0.01
K = 1.0


def gust(p, drone, push):
    """C1. Return a copy of p with drone 'drone' displaced by 'push'. Do not change p itself."""
    # Hint: copy first (np.array(p, dtype=float) makes a new array), then add push to row 'drone'.
    raise NotImplementedError("C1: write gust")


def neighbours_without(edges, failed, n=N):
    """C2. Return the neighbour lists after drone 'failed' has lost all its links (original numbering)."""
    # Hint: keep only the edges that do not touch 'failed', then call neighbours(...) from common.py.
    #       The numbering stays the same and the failed drone gets an empty list.
    raise NotImplementedError("C2: write neighbours_without")


def simulate_events(p_init, edges, t_end, gusts=(), failure=None, k=K, dt=DT):
    """C3. Formation law with gusts [(time, drone, push), ...] and at most one failure (time, drone).
    A failed drone stops where it is and loses its links.
    Returns times (T,) and positions (T, 4, 2)."""
    # Hints:
    # - Start from the loop of Day 1's simulate, with t = m * dt at the start of each step.
    # - At the start of a step, apply every gust whose time has come (use your gust).
    # - Once t reaches the failure time, switch to neighbours_without(...) and set the failed drone's
    #   command to zero from then on.
    raise NotImplementedError("C3: write simulate_events")


def cable_error_among(p, drones):
    """Cable error over the listed drones only."""
    return max(abs(np.linalg.norm(p[i] - p[j]) - np.linalg.norm(H[i] - H[j]))
               for i, j in itertools.combinations(drones, 2))


def experiment_c4(push=(0.0, 0.3), t_push=1.0, t_end=25.0):
    """C4. For every graph, start from a finished square (H) and push drone 3, then drone 1, by 'push' at t_push.
    Print the time from the push until the cable error stays below 1 mm, and where the square's centre ends up."""
    # Hints:
    # - One run is one call to your simulate_events(...) with gusts=[(time, drone index, push)].
    #   Drone 3 is index 2 and drone 1 is index 0.
    # - cable_error(p) from common.py gives the error of one frame: build an array over every frame.
    # - time_below(ts, err, threshold) from Day 1 finds when an error stays below a threshold.
    #   Use only the frames after the push, and measure the time from the push.
    # - The square's centre is the mean of the four positions in the last frame. Compare it with P1.
    # - Optional: plot the cable error against time on a log scale (plt.semilogy) for every graph.
    raise NotImplementedError("C4: write experiment_c4")


def experiment_c5(seed=1, t_fail=2.0, t_end=25.0):
    """C5. For every graph and every drone, start from random_start(seed) and fail that drone at t_fail.
    Print the final cable error among the three remaining drones."""
    # Hints:
    # - One run is one call to your simulate_events(...) with failure=(time, drone index).
    # - cable_error_among(p, drones) measures only the drones you list: leave the failed drone out.
    # - A clearly non-zero final error means the remaining drones could not form their part
    #   of the square. Compare with P3.
    # - Why is the failure at t = 2 s, while the drones are still forming the square,
    #   and not after the square is finished?
    raise NotImplementedError("C5: write experiment_c5")


if __name__ == "__main__":
    for experiment in (experiment_c4, experiment_c5):
        try:
            experiment()
        except NotImplementedError as missing:
            print(missing)
    plt.show()
