"""COLD'26 Day 3 - Part A (both teams): the mission in simulation.

The drones start where they were set down, assemble the square around A while the leader waits there,
then the leader carries the square from A to B and it holds at B. This is the Day 2 leader law with the
Day 1 simulator: no new control law, only a mission built from your earlier functions.
Settings are in day3_config.py.

Write the functions marked TODO (M1-M7), then run:
    python day3_mission.py                          the default mission: metrics, plots, animation, experiments
    python day3_mission.py --start random --seed 5  the same from another start (here: one that collides)
    python day3_mission.py --save                   also save the animation as day3_mission.gif
    python day3_mission.py --no-animate --skip-experiments   plots only

Drones are labelled 1-4. In the code, drone n is index n-1.
"""
import sys
import itertools
import numpy as np
import matplotlib.pyplot as plt
import day3_config as cfg
import day2_team1_leader as day2
from common import N, H, GRAPHS, neighbours, random_start, cable_error
from day1_team2_simulator import euler_step, time_below
from day2_team1_leader import leader_path, leader_control


# ---------------------------------------------------------------------------
# Given: the start positions, and the Day 2 leader pointed at this mission.

def near_corners_start(seed=None, near=None):
    """Each drone set down by hand within 'near' metres of its own corner of the square at A."""
    seed = cfg.SEED if seed is None else seed
    near = cfg.NEAR if near is None else near
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, N)
    radius = near * np.sqrt(rng.uniform(0, 1, N))
    return np.array(cfg.A) + H + np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])


def start_positions(kind=None, seed=None):
    """The start chosen in day3_config.py: 'near_corners' or 'random' (Day 1's random_start)."""
    kind = cfg.START if kind is None else kind
    seed = cfg.SEED if seed is None else seed
    return near_corners_start(seed) if kind == "near_corners" else random_start(seed)


def use_mission_settings():
    """Point your Day 2 leader (leader_path and leader_control) at this mission's A, B and T_MOVE.
    Call it before using the Day 2 functions; it reads day3_config.py every time."""
    day2.A = np.array(cfg.A, dtype=float)
    day2.B = np.array(cfg.B, dtype=float)
    day2.T_MOVE = cfg.T_MOVE


def closest_distance(p):
    """Smallest distance between any two drones."""
    return min(np.linalg.norm(p[i] - p[j]) for i, j in itertools.combinations(range(N), 2))


# ---------------------------------------------------------------------------
# Both teams write these.

def mission_leader(t):
    """M1. Return the leader's position and velocity at mission time t: it waits at A until T_ASSEMBLE,
    then follows the Day 2 path from A to B in T_MOVE, then waits at B."""
    # What this function must do:
    # 1. Call use_mission_settings(), so that your Day 2 leader_path uses this mission's A, B and T_MOVE.
    # 2. The Day 2 path starts moving at its time 0. Here it must start at mission time T_ASSEMBLE, so ask
    #    leader_path for the time t - T_ASSEMBLE. (Before its time 0 your Day 2 path stays at A with zero
    #    velocity, after T_MOVE at B: check that yours does.)
    raise NotImplementedError("M1: write mission_leader")


def cap_speed(u, vmax=None):
    """M2. Return the commands u (4, 2) with every drone's speed limited to vmax (default VMAX):
    a command faster than vmax is scaled down to vmax, keeping its direction; slower ones are unchanged."""
    # What this function must do:
    # 1. The speed of drone i is the length of its command u[i] (np.linalg.norm).
    # 2. If it is above vmax, multiply u[i] by vmax / speed: same direction, length exactly vmax.
    # 3. Do not change the input array in place; return a new one.
    raise NotImplementedError("M2: write cap_speed")


def mission_controller(p, t, nbrs, b=None):
    """M3. Return the velocity commands (4, 2) at mission time t: your Day 2 leader law (with feedforward),
    with the gains K and K0 of day3_config.py, then the speed cap. b defaults to SEES_LEADER."""
    # What this function must do:
    # 1. Call use_mission_settings().
    # 2. Your Day 2 leader_control(p, t, nbrs, b, k, k0, feedforward) already holds the whole law: the
    #    leader's velocity, the formation term over the neighbours and the leader term. Give it the same
    #    shifted time as in M1, the gains cfg.K and cfg.K0, and feedforward=True.
    # 3. While the leader waits at A, this same law assembles the square around A from any start.
    # 4. Apply cap_speed to the result: real drones have a top speed.
    raise NotImplementedError("M3: write mission_controller")


def run_mission(p_init, graph=None, dt=None):
    """M4. Simulate the whole mission (assemble, carry, hold) from p_init with mission_controller.
    Returns times (T,), positions (T, 4, 2) and commands (T, 4, 2) (the command at each stored time;
    the last row repeats the one before)."""
    # What this function must do, step by step:
    # 1. nbrs = neighbours(GRAPHS[graph]); the mission lasts T_ASSEMBLE + T_MOVE + T_HOLD.
    # 2. Like your Day 1 simulate, but the controller also needs the time: for each step m,
    #    t = m * dt, u = mission_controller(p, t, nbrs), then p = euler_step(p, u, dt).
    # 3. Store the times, the positions (start included) and the commands; at the end repeat the last
    #    command once so that all three arrays have the same length.
    raise NotImplementedError("M4: write run_mission")


def metrics(ts, ps, us):
    """M5. Return a dict with:
    'd_min'           closest approach between any two drones during the whole mission [m]
    't_assembled'     first time after which the cable error stays below 1 cm, or None [s]
    'max_lag'         largest distance between the square's centre and the leader during the carry [m]
    'max_speed'       largest commanded speed of any drone [m/s]
    'final_shape'     cable error at the end [m]
    'final_position'  distance from the square's centre to B at the end [m]
    The square's centre is the average of p - H (H averages to zero, so it is the average of p)."""
    # What this function must do:
    # - d_min: closest_distance (given) of every stored position, then the smallest.
    # - t_assembled: cable_error (common.py) of every stored position, then your Day 1 time_below(ts, err, 0.01).
    # - max_lag: for each time, the distance from the centre (p - H).mean(axis=0) to mission_leader(t)[0];
    #   keep only the times of the carry (T_ASSEMBLE <= t <= T_ASSEMBLE + T_MOVE) and take the largest.
    # - max_speed: the length of every command in us, then the largest.
    # - final_shape, final_position: the last cable error, and the distance from the last centre to B.
    raise NotImplementedError("M5: write metrics")


def experiment_starts(n_seeds=20):
    """M6. Run the mission from the near-corners start and from the random start, for seeds 1 ... n_seeds,
    and print one row per kind of start: how many runs had a collision (d_min < 0.15 m), how many came closer
    than REQ_D_MIN, the worst d_min, and how many met every requirement (use requirements_met)."""
    # What this function must do, step by step:
    # 1. Two kinds of start: "near_corners" and "random". For each kind, loop over seed = 1 ... n_seeds.
    # 2. For each seed: p0 = start_positions(kind, seed), run_mission(p0), then metrics(...).
    #    Keep every d_min in a list, and count the runs for which requirements_met(m) is True.
    # 3. After all seeds of one kind, print one row: the number of d_min below 0.15 m (collisions), the
    #    number below cfg.REQ_D_MIN, the smallest d_min, and the number of runs that met everything.
    raise NotImplementedError("M6: write experiment_starts")


def experiment_vmax(values=(0.2, 0.3, 0.5, 1.0)):
    """M7. From the start in day3_config.py, run the mission for each speed cap in 'values' and print one row
    per cap: assembly time, max lag, max speed, final distance to B, and whether every requirement is met."""
    # What this function must do, step by step:
    # 1. Use one start for every run: p0 = start_positions().
    # 2. Remember the current cfg.VMAX. For each value: set cfg.VMAX = value, run_mission(p0), metrics(...),
    #    and print one row (write 'never' if the assembly time is None).
    # 3. Put the original cfg.VMAX back at the end.
    raise NotImplementedError("M7: write experiment_vmax")


# ---------------------------------------------------------------------------
# Given: requirements, plots and the animation.

def requirements_met(m, show=False):
    checks = [
        ("closest approach >= %.2f m" % cfg.REQ_D_MIN, m["d_min"] >= cfg.REQ_D_MIN),
        ("assembled before the carry (t < %.0f s)" % cfg.T_ASSEMBLE, m["t_assembled"] is not None and m["t_assembled"] < cfg.T_ASSEMBLE),
        ("lag during the carry <= %.2f m" % cfg.REQ_MAX_LAG, m["max_lag"] <= cfg.REQ_MAX_LAG),
        ("speed <= %.2f m/s" % cfg.VMAX, m["max_speed"] <= cfg.VMAX + 1e-9),
        ("final shape error <= %.3f m" % cfg.REQ_FINAL_SHAPE, m["final_shape"] <= cfg.REQ_FINAL_SHAPE),
        ("final distance to B <= %.2f m" % cfg.REQ_FINAL_POSITION, m["final_position"] <= cfg.REQ_FINAL_POSITION),
    ]
    if show:
        for text, ok in checks:
            print(f"  {'met    ' if ok else 'NOT met'}  {text}")
    return all(ok for _, ok in checks)


def print_metrics(m):
    ta = f"{m['t_assembled']:.2f} s" if m["t_assembled"] is not None else "never"
    print(f"  closest approach {m['d_min']:.3f} m | assembled at {ta} | max lag {m['max_lag']:.3f} m | "
          f"max speed {m['max_speed']:.3f} m/s | final shape {m['final_shape']:.4f} m | "
          f"final distance to B {m['final_position']:.4f} m")


def plot_mission(ts, ps, us, filename="day3_mission_plots.png"):
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    path = np.array([mission_leader(t)[0] for t in ts])
    order = [0, 1, 2, 3, 0]
    a = ax[0, 0]
    a.plot(path[:, 0], path[:, 1], "k--", lw=1, label="leader")
    for i in range(N):
        a.plot(ps[:, i, 0], ps[:, i, 1], lw=1.2, color=f"C{i}", label=f"drone {i + 1}")
        a.plot(*ps[0, i], "o", color=f"C{i}")
    for t_snap in (cfg.T_ASSEMBLE, cfg.T_ASSEMBLE + cfg.T_MOVE / 2, ts[-1]):
        q = ps[min(int(round(t_snap / (ts[1] - ts[0]))), len(ts) - 1)][order]
        a.plot(q[:, 0], q[:, 1], color="gray", lw=0.8)
    a.set(title="Paths (o start; grey: square at the carry start, mid-carry, end)", xlabel="x [m]", ylabel="y [m]",
          xlim=(-2, 2), ylim=(-2, 2), aspect="equal")
    a.legend(frameon=False, fontsize=8)
    a = ax[0, 1]
    a.plot(ts, [closest_distance(p) for p in ps])
    a.axhline(cfg.REQ_D_MIN, color="C3", ls=":", lw=1, label="required minimum")
    a.axhline(0.15, color="C3", lw=0.8, label="collision")
    a.set(title="Closest distance between any two drones", xlabel="time [s]", ylabel="[m]")
    a.legend(frameon=False, fontsize=8)
    a = ax[1, 0]
    shape = np.array([cable_error(p) for p in ps])
    lag = np.array([np.linalg.norm((p - H).mean(axis=0) - mission_leader(t)[0]) for t, p in zip(ts, ps)])
    a.semilogy(ts, np.clip(shape, 1e-6, None), label="cable error")
    a.semilogy(ts, np.clip(lag, 1e-6, None), label="centre to leader")
    a.set(title="Shape and position errors", xlabel="time [s]", ylabel="[m]", ylim=(1e-4, 5))
    a.legend(frameon=False, fontsize=8)
    a = ax[1, 1]
    for i in range(N):
        a.plot(ts, np.linalg.norm(us[:, i], axis=1), color=f"C{i}", lw=1, label=f"drone {i + 1}")
    a.plot(ts, [np.linalg.norm(mission_leader(t)[1]) for t in ts], "k--", lw=0.8, label="leader")
    a.axhline(cfg.VMAX, color="gray", ls=":", lw=0.8, label="speed cap")
    a.set(title="Speeds", xlabel="time [s]", ylabel="[m/s]")
    a.legend(frameon=False, fontsize=8)
    for a in ax.flat:
        a.grid(True, alpha=0.3)
        if a is not ax[0, 0]:
            for tv in (cfg.T_ASSEMBLE, cfg.T_ASSEMBLE + cfg.T_MOVE):
                a.axvline(tv, color="gray", ls=":", lw=0.8)
    fig.tight_layout()
    fig.savefig(filename, dpi=120)
    return fig


def animate_mission(ts, ps, us, title="Mission", save=False, every=5):
    """Animate one mission: the drones (discs of radius 0.075 m, so two discs touch exactly at a collision),
    their trails, the square, the leader and its path, with the errors and the closest distance drawn live.
    Keep the returned object (anim = animate_mission(...)), or the animation stops."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    t_carry, t_end_carry = cfg.T_ASSEMBLE, cfg.T_ASSEMBLE + cfg.T_MOVE
    leader = np.array([mission_leader(t)[0] for t in ts])
    closest = np.array([closest_distance(p) for p in ps])
    shape = np.array([cable_error(p) for p in ps])
    lag = np.linalg.norm((ps - H).mean(axis=1) - leader, axis=1)
    speed = np.linalg.norm(us, axis=2).max(axis=1)

    fig = plt.figure(figsize=(13, 6.5))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], hspace=0.45, wspace=0.18)
    arena = fig.add_subplot(grid[:, 0])
    ax_err, ax_dist, ax_speed = (fig.add_subplot(grid[r, 1]) for r in range(3))
    fig.suptitle(title, fontsize=13)

    # arena: flight area, A, B, the leader's path
    g = 1.8
    arena.plot([-g, g, g, -g, -g], [-g, -g, g, g, -g], ":", color="0.6", lw=1)
    arena.plot(leader[:, 0], leader[:, 1], "--", color="0.5", lw=1)
    for name, pt in (("A", cfg.A), ("B", cfg.B)):
        arena.add_patch(plt.Rectangle(np.array(pt) - 0.5, 1, 1, fill=False, ls="--", lw=0.8, ec="0.75"))
        arena.annotate(name, pt, fontsize=12, color="0.4", ha="center", va="center")
    arena.set(xlim=(-2, 2), ylim=(-2, 2), aspect="equal", xlabel="x [m]", ylabel="y [m]")
    arena.grid(True, alpha=0.25)
    edges = [arena.plot([], [], color="0.3", lw=1.5)[0] for _ in range(4)]
    trails = [arena.plot([], [], lw=1, color=f"C{i}", alpha=0.7)[0] for i in range(N)]
    bodies = [arena.add_patch(plt.Circle(ps[0, i], 0.075, color=f"C{i}", zorder=5)) for i in range(N)]
    labels = [arena.text(*ps[0, i], str(i + 1), color="white", fontsize=8, ha="center", va="center",
                         weight="bold", zorder=6) for i in range(N)]
    leader_dot, = arena.plot([], [], "kx", ms=11, mew=2, zorder=7)
    for i in range(N):
        arena.plot(*ps[0, i], "o", mfc="none", color=f"C{i}", ms=7)
    link, = arena.plot([], [], "r-", lw=2.5, zorder=8)
    info = arena.text(0.02, 0.98, "", transform=arena.transAxes, va="top", family="monospace", fontsize=9,
                      bbox=dict(fc="white", ec="0.8", alpha=0.9))
    alarm = arena.text(0.5, 0.03, "", transform=arena.transAxes, ha="center", color="red", weight="bold")

    # live curves
    err_line, = ax_err.plot([], [], color="C0", label="cable error")
    lag_line, = ax_err.plot([], [], color="C1", label="centre to leader")
    ax_err.set_yscale("log")
    ax_err.axhline(0.01, color="C0", ls=":", lw=0.8)
    ax_err.set(ylabel="[m]", ylim=(1e-4, 5), title="Shape and position errors")
    ax_err.legend(frameon=False, fontsize=8, loc="upper right")
    dist_line, = ax_dist.plot([], [], color="C2")
    ax_dist.axhline(cfg.REQ_D_MIN, color="C3", ls=":", lw=1, label="required minimum")
    ax_dist.axhline(0.15, color="C3", lw=1, label="collision")
    ax_dist.set(ylabel="[m]", ylim=(0, max(1.6, closest.max() * 1.1)), title="Closest distance between drones")
    ax_dist.legend(frameon=False, fontsize=8, loc="upper right")
    speed_line, = ax_speed.plot([], [], color="C4", label="fastest drone")
    ax_speed.axhline(cfg.VMAX, color="0.5", ls=":", lw=1, label="speed cap")
    ax_speed.set(xlabel="time [s]", ylabel="[m/s]", ylim=(0, cfg.VMAX * 1.3), title="Speed")
    ax_speed.legend(frameon=False, fontsize=8, loc="upper right")
    cursors = []
    for a in (ax_err, ax_dist, ax_speed):
        a.set_xlim(0, ts[-1])
        a.grid(True, alpha=0.25)
        a.axvspan(t_carry, t_end_carry, color="0.9", zorder=0)
        a.text((t_carry + t_end_carry) / 2, 0.97, "carry", transform=a.get_xaxis_transform(),
               ha="center", va="top", fontsize=8, color="0.45")
        cursors.append(a.axvline(0, color="k", lw=0.8))
    hits = np.nonzero(closest < 0.15)[0]
    first_hit = hits[0] if len(hits) else None

    def update(f):
        p, t = ps[f], ts[f]
        for i in range(N):
            trails[i].set_data(ps[:f + 1, i, 0], ps[:f + 1, i, 1])
            bodies[i].center = p[i]
            labels[i].set_position(p[i])
        for e, (i, j) in zip(edges, ((0, 1), (1, 2), (2, 3), (3, 0))):
            e.set_data([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]])
        leader_dot.set_data([leader[f, 0]], [leader[f, 1]])
        if closest[f] < 0.15:
            i, j = min(itertools.combinations(range(N), 2), key=lambda ij: np.linalg.norm(p[ij[0]] - p[ij[1]]))
            link.set_data([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]])
        else:
            link.set_data([], [])
        phase = "assembling at A" if t < t_carry else ("carrying to B" if t < t_end_carry else "holding at B")
        info.set_text(f"t = {t:5.2f} s   {phase}\ncable error  {shape[f]:7.4f} m\n"
                      f"to leader    {lag[f]:7.4f} m\nclosest      {closest[f]:7.3f} m")
        if first_hit is not None and f >= first_hit:
            q = ps[first_hit]
            a, b = min(itertools.combinations(range(N), 2), key=lambda ij: np.linalg.norm(q[ij[0]] - q[ij[1]]))
            alarm.set_text(f"COLLISION: drones {a + 1} and {b + 1} at t = {ts[first_hit]:.2f} s")
        err_line.set_data(ts[:f + 1], np.clip(shape[:f + 1], 1e-5, None))
        lag_line.set_data(ts[:f + 1], np.clip(lag[:f + 1], 1e-5, None))
        dist_line.set_data(ts[:f + 1], closest[:f + 1])
        speed_line.set_data(ts[:f + 1], speed[:f + 1])
        for c in cursors:
            c.set_xdata([t, t])
        return []

    frames = list(range(0, len(ts), every)) + [len(ts) - 1]
    interval = 1000 * every * (ts[1] - ts[0])          # real time
    anim = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False, repeat=False)
    if save:                                            # every 0.1 s at 10 frames per second: real time, small file
        gif = FuncAnimation(fig, update, frames=list(range(0, len(ts), 10)) + [len(ts) - 1], blit=False)
        gif.save("day3_mission.gif", writer=PillowWriter(fps=10), dpi=60)
        print("animation saved to day3_mission.gif")
    return anim


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", choices=["near_corners", "random"], default=None, help="override START in day3_config.py")
    parser.add_argument("--seed", type=int, default=None, help="override SEED in day3_config.py")
    parser.add_argument("--no-animate", action="store_true", help="plots only, no animation")
    parser.add_argument("--save", action="store_true", help="also save the animation as day3_mission.gif")
    parser.add_argument("--skip-experiments", action="store_true", help="do not run M6 and M7")
    args = parser.parse_args()
    cfg.START = args.start or cfg.START
    cfg.SEED = cfg.SEED if args.seed is None else args.seed

    class Record:                                       # everything printed also goes to a results file
        def __init__(self, filename):
            self.screen, self.file = sys.stdout, open(filename, "w")
        def write(self, text):
            self.screen.write(text)
            self.file.write(text)
        def flush(self):
            self.screen.flush()
            self.file.flush()
    results_file = f"day3_mission_results_{cfg.START}_seed{cfg.SEED}.txt"
    sys.stdout = Record(results_file)
    import inspect
    todo = [f"{fn.__doc__.split('.')[0]} {fn.__name__}" for fn in (mission_leader, cap_speed, mission_controller,
            run_mission, metrics, experiment_starts, experiment_vmax)
            if "raise NotImplementedError" in inspect.getsource(fn)]
    if todo:
        print("Still to write: " + ", ".join(todo) + "\n")
    anim = None
    try:
        p_init = start_positions()
        ts, ps, us = run_mission(p_init)
        m = metrics(ts, ps, us)
        print(f"Mission with the settings in day3_config.py (start '{cfg.START}', seed {cfg.SEED}):")
        print_metrics(m)
        print("All requirements met." if requirements_met(m, show=True) else "Some requirements are NOT met.")
        plot_mission(ts, ps, us, f"day3_mission_plots_{cfg.START}_seed{cfg.SEED}.png")
        if not args.no_animate:
            anim = animate_mission(ts, ps, us, title=f"Day 3 mission: start '{cfg.START}', seed {cfg.SEED}", save=args.save)
    except NotImplementedError as missing:
        print(missing)
    if not args.skip_experiments:
        for experiment in (experiment_starts, experiment_vmax):
            try:
                experiment()
            except NotImplementedError as missing:
                print(missing)
    print(f"\nEverything above is saved in {results_file}; the plots in day3_mission_plots_{cfg.START}_seed{cfg.SEED}.png.")
    sys.stdout.flush()
    plt.show()
