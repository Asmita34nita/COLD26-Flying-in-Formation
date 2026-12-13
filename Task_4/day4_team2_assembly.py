"""COLD'26 Day 4 - Team 2: Collisions between drones while the square assembles.

The drones are set down at random positions and assemble the square with the Day 1 formation law.
Write the functions marked TODO (C1-C7: the functions and the experiments), then run:
    python day4_team2_assembly.py

Drones are labelled 1-4 (anticlockwise from the bottom-left corner). In the code, drone n is index n-1
in every array, list and edge list.
"""
import itertools
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from common import N, H, GRAPHS
from day1_team1_graphs import laplacian

DT = 0.01
K = 1.0
RS = 0.5        # safety radius [m]
KR = 5.0        # repulsion gain
KS = 0.5        # sideways nudge (relative to the repulsion)
R_HIT = 0.15    # two drones closer than this have collided [m]
T_END = 15.0    # length of each run [s]
N_STARTS = 40   # number of random starts in C7
SAVE_GIF = False  # True: also save the C5 animation as day4_team2_c5.gif (takes about a minute)


# ---------------------------------------------------------------------------
# Given: random starts, the slot error and printing/plotting helpers.

def scattered_start(seed, half=1.5, min_sep=0.3):
    """Random start positions in [-half, half] x [-half, half], at least min_sep apart (drones set down by hand)."""
    rng = np.random.default_rng(seed)
    while True:
        p = rng.uniform(-half, half, size=(N, 2))
        if min(np.linalg.norm(p[i] - p[j]) for i, j in itertools.combinations(range(N), 2)) >= min_sep:
            return p


WRONG_CORNERS = -H.copy()       # every drone set down on the corner opposite its own
RAND_START = np.round(scattered_start(20), 1)   # P1: random start 20, rounded so it can be drawn by hand


def slot_error(p, offsets):
    """Largest distance of a drone from its slot, after removing the common shift of the shape."""
    e = p - offsets
    return np.linalg.norm(e - e.mean(axis=0), axis=1).max()


def plot_paths(ax, ps, title):
    for i in range(N):
        ax.plot(ps[:, i, 0], ps[:, i, 1], lw=1.2, color=f"C{i}", label=f"drone {i + 1}")
        ax.plot(*ps[0, i], "o", color=f"C{i}")
        ax.plot(*ps[-1, i], "s", mfc="none", color=f"C{i}")
    ax.set(title=title, xlim=(-1.8, 1.8), ylim=(-1.8, 1.8), aspect="equal")


def animate_runs(runs, t_show=5.0, every=2, save=None):
    """Animate runs side by side, in slow motion. runs: list of (label, ps, offsets), ps of shape (T, 4, 2).
    Each drone is drawn as a solid disc of radius R_HIT/2: two discs overlap exactly when the drones collide.
    The faint circle around it has radius RS/2: two faint circles overlap when the repulsion is acting.
    The crosses are the corners the drones are heading for. A red line joins the two closest drones
    whenever they are closer than R_HIT. Keep the returned object (anim = animate_runs(...)), or it stops."""
    n_frames = min(len(runs[0][1]), int(round(t_show / DT)) + 1)
    frames = range(0, n_frames, every)
    fig, axes = plt.subplots(1, len(runs), figsize=(max(4 * len(runs), 5.5), 4.4 if len(runs) > 1 else 6), squeeze=False)
    artists = []
    for ax, (label, ps, offsets) in zip(axes[0], runs):
        ax.set(title=label, xlim=(-1.8, 1.8), ylim=(-1.8, 1.8), aspect="equal")
        targets = ps[0].mean(axis=0) + offsets - offsets.mean(axis=0)
        ax.plot(targets[:, 0], targets[:, 1], "x", color="0.6", ms=8)
        trails, bodies, bubbles = [], [], []
        for i in range(N):
            ax.plot(*ps[0, i], "o", ms=3, color=f"C{i}")
            trails.append(ax.plot([], [], lw=1, color=f"C{i}")[0])
            bubbles.append(ax.add_patch(plt.Circle(ps[0, i], RS / 2, color=f"C{i}", alpha=0.12, lw=0)))
            bodies.append(ax.add_patch(plt.Circle(ps[0, i], R_HIT / 2, color=f"C{i}", label=f"drone {i + 1}")))
        link = ax.plot([], [], "r-", lw=2)[0]
        info = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", family="monospace", fontsize=9)
        alarm = ax.text(0.5, 0.06, "", transform=ax.transAxes, ha="center", color="red", weight="bold")
        closest = np.array([closest_distance(p) for p in ps[:n_frames]])
        hits = np.nonzero(closest < R_HIT)[0]
        artists.append((ps, trails, bodies, bubbles, link, info, alarm, closest, hits[0] if len(hits) else None))
    axes[0][-1].legend(loc="upper right", fontsize=7)

    def draw(m):
        for ps, trails, bodies, bubbles, link, info, alarm, closest, first_hit in artists:
            p = ps[m]
            for i in range(N):
                trails[i].set_data(ps[:m + 1, i, 0], ps[:m + 1, i, 1])
                bodies[i].center = bubbles[i].center = p[i]
            i, j = min(itertools.combinations(range(N), 2), key=lambda ij: np.linalg.norm(p[ij[0]] - p[ij[1]]))
            if closest[m] < R_HIT:
                link.set_data([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]])
            else:
                link.set_data([], [])
            info.set_text(f"t = {m * DT:4.2f} s\nclosest = {closest[m]:.3f} m\nd_min so far = {closest[:m + 1].min():.3f} m")
            if first_hit is not None and m >= first_hit:
                q = ps[first_hit]
                a, b = min(itertools.combinations(range(N), 2), key=lambda ij: np.linalg.norm(q[ij[0]] - q[ij[1]]))
                alarm.set_text(f"COLLISION: drones {a + 1} and {b + 1} at t = {first_hit * DT:.2f} s")
            else:
                alarm.set_text("")
        return []

    anim = FuncAnimation(fig, draw, frames=frames, interval=40, repeat=True)
    fig.tight_layout()
    if save:
        anim.save(save, writer="pillow", fps=25)
    return anim


def closest_distance(p):
    """C1. Return the smallest distance between any two drones."""
    # What this function must do:
    # Go through every pair of drones (i, j) once: itertools.combinations(range(len(p)), 2) gives them.
    # For each pair, the distance is np.linalg.norm(p[i] - p[j]). Return the smallest one.
    raise NotImplementedError("C1: write closest_distance")


def repulsion(p, rs=RS, kr=KR, ks=0.0):
    """C2. Return the repulsion term of every drone (shape (4, 2)).
    Every drone j closer than rs pushes drone i directly away from it, kr * (rs - d) in size.
    ks > 0 adds a sideways nudge: the push turned by 90 degrees (always to the same side), times ks."""
    # What this function must do, step by step:
    # 1. Start with u = zeros, one row per drone.
    # 2. For every drone i and every OTHER drone j (all pairs, not only neighbours in the graph):
    #    a. r = p[i] - p[j] (points from j to i) and d = its length.
    #    b. If 0 < d < rs, j is inside i's safety bubble:
    #       push = kr * (rs - d) * r / d     (away from j; zero at the edge of the bubble, stronger closer in)
    #       nudge = the push turned by 90 degrees, times ks:  (x, y) turned is (-y, x)
    #       add push + nudge to u[i].
    # 3. Return u.  (The check 0 < d avoids dividing by zero if two drones are at the same point.)
    raise NotImplementedError("C2: write repulsion")


def simulate_assembly(p_init, offsets, edges, t_end=T_END, kr=KR, ks=0.0, rs=RS, k=K, dt=DT):
    """C3. Formation law towards the given offsets (no delay), plus the repulsion term (kr = 0: no avoidance).
    Returns times (T,) and positions (T, 4, 2)."""
    # What this function must do, step by step:
    # 1. L = laplacian(edges); p = a copy of p_init; lists for the times and positions, starting with t = 0.
    # 2. Repeat for t_end / dt steps:
    #    a. Formation term (Day 1):  u = -k * L @ (p - offsets).
    #    b. If kr > 0, add the avoidance:  u = u + repulsion(p, rs, kr, ks).
    #    c. Move:  p = p + dt * u, then store the time (step + 1) * dt and p.
    # 3. Return the times and positions as numpy arrays.
    raise NotImplementedError("C3: write simulate_assembly")


def best_assignment(p, slots):
    """C4. Return a tuple sigma, with sigma[i] = the slot index given to drone i, that makes the
    total squared distance from each drone to its slot as small as possible. Try every possibility."""
    # What this function must do:
    # An assignment is an ordering sigma of the slots: drone i gets slot sigma[i]. With 4 drones there are
    # 4! = 24 of them, and itertools.permutations(range(4)) lists them all.
    # For each one, the cost is the sum over the drones of the squared distance from p[i] to slots[sigma[i]].
    # Return the sigma with the smallest cost (min(..., key=cost) does this).
    raise NotImplementedError("C4: write best_assignment")


def corner_offsets(p_init, assign):
    """C4. Return the offsets (4, 2) the drones use: H itself (drone n to corner n) if assign is False;
    otherwise the corners given by best_assignment, for a square centred on the average start position."""
    # What this function must do:
    # 1. If assign is False: return H (drone n goes to corner n).
    # 2. Otherwise: the square will form around the AVERAGE start position (the formation law never changes
    #    the average of p - h, and H averages to zero). So the slots are  p_init.mean(axis=0) + H.
    # 3. sigma = best_assignment(p_init, slots); drone i must use corner sigma[i], so return the rows of H in
    #    that order:  H[list(sigma)].
    raise NotImplementedError("C4: write corner_offsets")


def summary(ts, ps, offsets):
    """C5. Return (d_min, time to assemble, total path) for one run:
    d_min             smallest closest_distance over all frames [m]
    time to assemble  first time after which slot_error stays below 0.01 m; None if it never does [s]
    total path        sum over the four drones of the length of the path each one flew [m]"""
    # What this function must do, step by step:
    # 1. d_min: closest_distance(p) for every frame p in ps; take the smallest  (min(... for p in ps)).
    # 2. Time to assemble:
    #    errs = np.array([slot_error(p, offsets) for p in ps])           (one number per frame)
    #    above = np.nonzero(errs >= 0.01)[0]       (the frame numbers where the drones are NOT yet in place)
    #    - if above is empty, they were in place from the start: the time is 0.0
    #    - else if its last entry is the final frame (len(errs) - 1), they never settle: None
    #    - else they settle from the next frame on: ts[above[-1] + 1]
    #    (This is the Day 1 time_below, with the slot error instead of the cable error.)
    # 3. Total path: for each drone i, ps[:, i] is its track (T, 2).
    #    steps = np.diff(ps[:, i], axis=0)         (the moves from one frame to the next, (T-1, 2))
    #    its path = np.linalg.norm(steps, axis=1).sum();  add the four paths together.
    # 4. return d_min, time, total_path
    raise NotImplementedError("C5: write summary")


def print_c5_row(label, dmin, t_done, path):
    """Given. One row of the C5 table."""
    print(f"{label:<44}{dmin:>10.3f}{('YES' if dmin < R_HIT else 'no'):>12}"
          f"{(f'{t_done:.2f}' if t_done is not None else 'never'):>22}{path:>16.2f}")


def experiment_c5(graph="ring"):
    """C5. Two starts. The wrong-corners start (every drone on the corner opposite its own), drone n to corner n:
    no avoidance, repulsion only, repulsion and nudge (KS). Then the random start of P1 (RAND_START), no avoidance:
    drone n to corner n, and the best assignment. Print one row per case and plot the paths.
    Return the list of runs, one (label, ps, offsets) per case, so that they can be animated."""
    print(f"C5: two starts on the {graph} (r_s = {RS} m, k_r = {KR}, collision below {R_HIT} m)")
    print(f"{'case':<44}{'d_min [m]':>10}{'collision?':>12}{'time to assemble [s]':>22}{'total path [m]':>16}")
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
    runs = []
    # What this function must do, step by step:
    # 1. Make a list of the five cases, each a tuple (label, start, assign, kr, ks):
    #       ("wrong corners: no avoidance",        WRONG_CORNERS, False, 0.0, 0.0)
    #       ("wrong corners: repulsion only",      WRONG_CORNERS, False, KR,  0.0)
    #       ("wrong corners: repulsion and nudge", WRONG_CORNERS, False, KR,  KS)
    #       ("random start: drone n to corner n",  RAND_START,    False, 0.0, 0.0)
    #       ("random start: best assignment",      RAND_START,    True,  0.0, 0.0)
    #    (kr = 0 means no avoidance; ks = KS switches the nudge on.)
    # 2. for ax, (label, start, assign, kr, ks) in zip(axes, cases):     (one plot panel per case)
    #       offsets = corner_offsets(start, assign)
    #       ts, ps = simulate_assembly(start, offsets, GRAPHS[graph], kr=kr, ks=ks)
    #       dmin, t_done, path = summary(ts, ps, offsets)
    #       print_c5_row(label, dmin, t_done, path)                      (given)
    #       plot_paths(ax, ps, label)                                    (given)
    #       runs.append((label, ps, offsets))                            (for the animation)
    raise NotImplementedError("C5: write experiment_c5")
    fig.tight_layout()
    fig.savefig("day4_team2_c5.png", dpi=120)
    return runs


# ---------------------------------------------------------------------------
# Given: the safety metrics and a test bench for any avoidance method.
#
# An avoidance method is a function avoid(p, u_nom) -> u: it receives the positions p (4, 2) and the command
# u_nom (4, 2) that the formation law wants, and returns the commands the drones actually fly.

def no_avoidance(p, u_nom):
    """Baseline: fly the formation law as it is."""
    return u_nom


def bubble(p, u_nom):
    """Baseline: the bubble of C2, repulsion with the sideways nudge."""
    return u_nom + repulsion(p, ks=KS)


def simulate_with(avoid, p_init, offsets, edges=GRAPHS["ring"], t_end=T_END, k=K, dt=DT):
    """Formation law towards the offsets, passed through avoid(p, u_nom). Returns times (T,) and positions (T, 4, 2)."""
    L = laplacian(edges)
    p = np.array(p_init, dtype=float)
    ts, ps = [0.0], [p.copy()]
    for m in range(int(round(t_end / dt))):
        p = p + dt * avoid(p, -k * L @ (p - offsets))
        ts.append((m + 1) * dt)
        ps.append(p.copy())
    return np.array(ts), np.array(ps)


def time_to_collision(r, v, r_hit=R_HIT):
    """Time until two drones at relative position r with relative velocity v come within r_hit, if both keep their
    velocity: 0 if already within r_hit, inf if they never will."""
    c = r @ r - r_hit ** 2
    if c <= 0:
        return 0.0
    a, b = v @ v, 2 * (r @ v)
    disc = b * b - 4 * a * c
    if a < 1e-12 or b >= 0 or disc < 0:
        return np.inf
    return (-b - np.sqrt(disc)) / (2 * a)


def safety_metrics(ts, ps, offsets):
    """Safety and cost of one run, as a dict:
    d_min       closest approach between any two drones [m]
    ttc_min     smallest time to collision at any moment (constant-velocity prediction) [s]
    t_inside    time two drones spent closer than RS, added over all pairs [s]
    t_assembled first time after which every drone stays within 1 cm of its slot, None if never [s]
    overhead    extra distance flown compared with straight lines from start to final slot [%]
    v_max       largest speed of any drone [m/s]"""
    dt = ts[1] - ts[0]
    vs = np.diff(ps, axis=0) / dt
    pairs = list(itertools.combinations(range(N), 2))
    dists = np.array([[np.linalg.norm(p[i] - p[j]) for i, j in pairs] for p in ps])
    ttc = min(time_to_collision(ps[m, i] - ps[m, j], vs[m, i] - vs[m, j]) for m in range(len(vs)) for i, j in pairs)
    errs = np.array([slot_error(p, offsets) for p in ps])
    above = np.nonzero(errs >= 0.01)[0]
    t_done = 0.0 if len(above) == 0 else (None if above[-1] == len(errs) - 1 else ts[above[-1] + 1])
    flown = np.linalg.norm(np.diff(ps, axis=0), axis=2).sum()
    slots = ps[-1].mean(axis=0) + offsets - offsets.mean(axis=0)
    straight = np.linalg.norm(slots - ps[0], axis=1).sum()
    return {"d_min": dists.min(), "ttc_min": ttc, "t_inside": (dists < RS).sum() * dt, "t_assembled": t_done,
            "overhead": 100 * (flown / max(straight, 1e-9) - 1), "v_max": np.linalg.norm(vs, axis=2).max()}


def print_safety_header():
    print(f"{'strategy':<34}{'collisions':>11}{'worst d_min':>12}{'mean d_min':>11}{'min TTC [s]':>12}"
          f"{'inside r_s [s]':>15}{'never':>6}{'mean time':>10}{'overhead':>9}{'v_max':>7}  wrong corners")


def print_safety_row(label, results, wrong):
    """results: safety_metrics of every random start; wrong: safety_metrics of the wrong-corners start."""
    d = np.array([r["d_min"] for r in results])
    done = [r["t_assembled"] for r in results if r["t_assembled"] is not None]
    ttc = min(r["ttc_min"] for r in results)
    w = (f"d_min {wrong['d_min']:.3f}, " +
         (f"done {wrong['t_assembled']:.2f} s" if wrong["t_assembled"] is not None else "never assembled"))
    print(f"{label:<34}{int(np.sum(d < R_HIT)):>7}/{len(d):<4}{d.min():>12.3f}{d.mean():>11.3f}"
          f"{(f'{ttc:.2f}' if np.isfinite(ttc) else 'none'):>12}{np.mean([r['t_inside'] for r in results]):>15.2f}"
          f"{len(results) - len(done):>6}{(np.mean(done) if done else float('nan')):>10.2f}"
          f"{np.mean([r['overhead'] for r in results]):>8.0f}%{max(r['v_max'] for r in results):>7.2f}  {w}")


# ---------------------------------------------------------------------------
# Team 2 writes these: a better avoidance method, and the comparison.

D_SAFE = 0.3     # distance the new method should guarantee between two drones [m] (twice R_HIT)


def my_avoidance(p, u_nom):
    """C6. A better avoidance method: return the commands (4, 2) the drones fly, given the positions p and the
    formation-law commands u_nom. Aim: never closer than D_SAFE, no deadlock, as little detour as possible.
    Design the rule yourselves, write it on paper first (P6), then code it here."""
    # This one is entirely yours to design: no method is given. Think about what is wrong with the bubble
    # (look at C5 and the C7 rows for "bubble") and what rule would do better.
    #
    # What you have:  p[i] is where drone i is now, u_nom[i] is the velocity the formation law wants for it.
    # What you return: the velocity u[i] each drone actually flies, an array of shape (4, 2).
    # Copy first (u = np.array(u_nom, dtype=float)) so that you never change u_nom itself.
    #
    # Before coding, answer on paper (P6): what is the rule, as an equation? What must each drone know about
    # the others? What should happen when two drones meet head-on (the wrong-corners start)?
    #
    # Test it on the wrong-corners start first:
    #     ts, ps = simulate_with(my_avoidance, WRONG_CORNERS, H)
    #     min(closest_distance(p) for p in ps)   -> at least D_SAFE?
    #     slot_error(ps[-1], H)                  -> below 0.01, i.e. the square formed and nothing got stuck?
    # Then run the whole file: experiment_c7 compares it with no avoidance and the bubble.
    raise NotImplementedError("C6: write my_avoidance")


def experiment_c7(n_starts=N_STARTS):
    """C7. Compare the strategies on the same n_starts random starts and on the wrong-corners start, with
    safety_metrics, one row each with print_safety_row: no avoidance, the bubble and the new method (my_avoidance),
    each with drone n to corner n and with the best assignment. Return a list of (label, ps, offsets) of the new method on the
    wrong-corners start and on RAND_START (drone n to corner n), for the animation."""
    print(f"\nC7: {n_starts} random starts and the wrong-corners start (ring, k = {K})")
    print_safety_header()
    # What this function must do, step by step:
    # 1. Two nested loops, which give the six rows of the table:
    #       for name, avoid in (("none", no_avoidance), ("bubble", bubble), ("new method", my_avoidance)):
    #           for assign in (False, True):            (False: drone n to corner n; True: best assignment)
    #    Note: avoid is a FUNCTION, passed on to simulate_with without calling it (no brackets).
    # 2. Inside, the random starts (the SAME seeds for every row, so the rows can be compared):
    #       results = []
    #       for seed in range(1, n_starts + 1):
    #           p0 = scattered_start(seed)
    #           offsets = corner_offsets(p0, assign)
    #           ts, ps = simulate_with(avoid, p0, offsets)
    #           results.append(safety_metrics(ts, ps, offsets))
    # 3. Then the wrong-corners start, once:
    #       w_off = corner_offsets(WRONG_CORNERS, assign)
    #       wrong = safety_metrics(*simulate_with(avoid, WRONG_CORNERS, w_off), w_off)
    # 4. Print the row:  print_safety_row(f"{name}, {'best assignment' if assign else 'drone n to corner n'}",
    #                                    results, wrong)
    # 5. After the loops, for the animation: simulate my_avoidance from WRONG_CORNERS and from RAND_START, both
    #    with offsets H, and return [("new method: wrong corners", ps1, H), ("new method: random start", ps2, H)].
    # The whole table takes about a minute (six rows of 41 runs).
    raise NotImplementedError("C7: write experiment_c7")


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
    sys.stdout = Record("day4_team2_assembly_results.txt")
    anim = None
    try:
        runs = experiment_c5()
        if runs:
            anim = animate_runs(runs, save="day4_team2_c5.gif" if SAVE_GIF else None)
        else:
            print("C5: append every run to runs to see the animation")
    except NotImplementedError as missing:
        print(missing)
    anim7 = None
    try:
        runs7 = experiment_c7()
        if runs7:
            anim7 = animate_runs(runs7)
    except NotImplementedError as missing:
        print(missing)
    print("\nEverything above is saved in day4_team2_assembly_results.txt.")
    sys.stdout.flush()
    plt.show()
