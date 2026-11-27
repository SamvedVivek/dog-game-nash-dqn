#!/usr/bin/env python3
"""
The dog game, solved and visualised, in one file.

Two houses (red and blue) share one dog. Each round both pick a point in the unit
square and the dog moves to a weighted average of the picks:

    dog' = w0 * dog + (1 - w0) * (w * red_pick + (1 - w) * blue_pick)

Each player's payoff is minus the squared distance from the dog to its own house.
w is how strongly the dog listens to red; w0 is the dog's inertia (0 = none).

What this script does, in order:
  1. Exact Nash equilibrium of the continuous game (closed form, per coordinate)
     and exact exploitability (closed form best responses).
  2. Best response dynamics with round by round trails (dog, red pick, blue pick).
  3. MMD (Magnetic Mirror Descent, Sokota et al. ICLR 2023) on the 7 x 7 action
     grid: the soft (quantal response) equilibrium path, annealed towards Nash.
  4. Nash-DQN: a small network learns the payoff table from sampled play; MMD
     reads the equilibrium off it; then purification and continuous refinement.
     Upgrades tested one by one on random games, using only standard network
     parts: purification, Adam with a tanh network (2 layers of 32), an
     ensemble of 3 averaged networks (inspired by Averaged-DQN, Anschel et al.
     2017), continuous refinement. All graded by
     exploitability in the true continuous game (Lanctot et al. 2017).
  5. Q19 (inertia): can a player gain by reacting to where the dog currently is,
     when the other player holds its Nash action? Checked from the centre start
     AND from every dog position, by exact value iteration.
  6. A live, interactive window: drag the houses, move the sliders, play rounds
     with trails, keep runs to compare, switch between best response and
     Nash-DQN players, watch MMD's clouds settle, and read Q19 for the dog's
     current spot.

Usage:
    python3 dog_game.py              # analysis and figures, then the live window
    python3 dog_game.py --live       # just the live window
    python3 dog_game.py --no-live    # just the analysis and figures
    python3 dog_game.py --quick      # fast analysis with fewer games
    python3 dog_game.py --games 60   # bigger Nash-DQN test
    python3 dog_game.py --gif        # also save an animation of the game

Figures are written to a folder called dog_game_figures next to this script.
Needs only numpy and matplotlib. The live window needs a screen (run it on your
own computer, not on a headless server).
"""
from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle

HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE / "dog_game_figures"

RED, RED_D, BLUE, BLUE_D = "#d8555f", "#8f2e37", "#3f7d9e", "#26546e"
INK, MUTED, MOSS, EMBER, DOGC = "#2a2622", "#7a7369", "#2c6e49", "#a9641e", "#c88c46"


# =============================================================================
# 1. The game, its exact Nash equilibrium and exploitability
# =============================================================================
class DogGame:
    def __init__(self, house_red, house_blue, w=0.5, w0=0.0, gamma=0.9):
        self.hr = np.asarray(house_red, float)
        self.hb = np.asarray(house_blue, float)
        self.w, self.w0, self.gamma = w, w0, gamma

    def mix(self, a_red, a_blue):
        """Where the picks send the dog (before inertia)."""
        return self.w * np.asarray(a_red) + (1 - self.w) * np.asarray(a_blue)

    def step_dog(self, dog, a_red, a_blue):
        return self.w0 * np.asarray(dog) + (1 - self.w0) * self.mix(a_red, a_blue)

    def payoffs(self, a_red, a_blue):
        """Stage payoffs (red, blue): minus squared distance of the dog to each house."""
        m = self.mix(a_red, a_blue)
        return -((m - self.hr) ** 2).sum(-1), -((m - self.hb) ** 2).sum(-1)

    # The payoff separates by coordinate, so each best response is a clipped formula.
    def br_red(self, a_blue):
        return np.clip((self.hr - (1 - self.w) * np.asarray(a_blue)) / self.w, 0, 1)

    def br_blue(self, a_red):
        return np.clip((self.hb - self.w * np.asarray(a_red)) / (1 - self.w), 0, 1)

    def exploitability(self, a_red, a_blue):
        """How much the two players together could gain by switching to a best
        response, each holding the other fixed. 0 means exact Nash."""
        ur, ub = self.payoffs(a_red, a_blue)
        gain_r = self.payoffs(self.br_red(a_blue), a_blue)[0] - ur
        gain_b = self.payoffs(a_red, self.br_blue(a_red))[1] - ub
        return float(gain_r + gain_b)

    def nash(self):
        """Exact Nash of the continuous game, one coordinate at a time: the player
        whose house is higher pushes up, the other pushes down, and at most one of
        them ends up interior. Unique by Rosen (1965) except when the houses share
        a coordinate (then both target the house)."""
        red, blue = np.zeros(2), np.zeros(2)
        for k in range(2):
            red[k], blue[k] = nash_1d(self.hr[k], self.hb[k], self.w)
        return red, blue


def nash_1d(r, b, w):
    if r == b:
        return float(np.clip(r, 0, 1)), float(np.clip(r, 0, 1))
    if r < b:                                   # mirror so red's house is the higher one
        mr, mb = nash_1d(1 - r, 1 - b, w)
        return 1 - mr, 1 - mb
    if r < w:
        return r / w, 0.0                       # red can put the dog exactly on its house
    if b > w:
        return 1.0, (b - w) / (1 - w)           # blue can
    return 1.0, 0.0                             # both pinned at the edges: a corner


# =============================================================================
# 2. Best response dynamics with trails
# =============================================================================
def walk(p, target, max_step):
    d = target - p
    n = float(np.hypot(*d))
    return target.copy() if max_step <= 0 or n <= max_step else p + d / n * max_step


def simulate(game, policy, rounds=30, max_step=0.15):
    """Players start at their houses and walk at most max_step per round towards
    the targets the policy gives. Returns trails: dog, red pick, blue pick."""
    a_r, a_b = game.hr.copy(), game.hb.copy()
    dog = game.mix(a_r, a_b)
    dogs, reds, blues = [dog], [a_r], [a_b]
    for _ in range(rounds):
        t_r, t_b = policy(a_r, a_b)
        a_r, a_b = walk(a_r, t_r, max_step), walk(a_b, t_b, max_step)
        dog = game.step_dog(dog, a_r, a_b)
        dogs.append(dog); reds.append(a_r); blues.append(a_b)
    return np.array(dogs), np.array(reds), np.array(blues)


def best_response_policy(game):
    def policy(a_r, a_b):
        t_r = game.br_red(a_b)
        return t_r, game.br_blue(t_r)
    return policy


# =============================================================================
# 3. MMD on the 7 x 7 action grid
# =============================================================================
GRID = np.linspace(0, 1, 7)
ACTS = np.array([(x, y) for x in GRID for y in GRID])      # 49 spots per player
NA = len(ACTS)


def payoff_tables(game):
    """Ur[i, j], Ub[i, j]: payoffs when red stands on spot i and blue on spot j."""
    m = game.w * ACTS[:, None, :] + (1 - game.w) * ACTS[None, :, :]
    return -((m - game.hr) ** 2).sum(-1), -((m - game.hb) ** 2).sum(-1)


def mmd_step(pr, pb, Ur, Ub, alpha, eta):
    """One MMD step for both players. Uniform magnet:
    new chance  proportional to  [old chance * exp(eta * payoff)] ^ (1 / (1 + alpha * eta))"""
    qr, qb = Ur @ pb, Ub.T @ pr                 # 1. score each spot against the other's cloud
    lr = (np.log(pr) + eta * qr) / (1 + alpha * eta)   # 2. shift towards better spots, 3. magnet
    lb = (np.log(pb) + eta * qb) / (1 + alpha * eta)
    pr = np.exp(lr - lr.max()); pb = np.exp(lb - lb.max())
    return pr / pr.sum(), pb / pb.sum()


def mmd_anneal(Ur, Ub, a_hi=0.3, a_lo=0.012, levels=16, iters=120, record=False):
    """Weaken the magnet from a_hi to a_lo over `levels` steps, `iters` MMD steps
    each. The step size obeys the paper's stability rule eta = alpha / L^2."""
    L = max(0.5, np.abs(Ur).max(), np.abs(Ub).max())
    pr = np.full(NA, 1 / NA); pb = np.full(NA, 1 / NA)
    hist = [(pr, pb, a_hi)] if record else None
    for alpha in np.geomspace(a_hi, a_lo, levels):
        eta = alpha / L ** 2
        for _ in range(iters):
            pr, pb = mmd_step(pr, pb, Ur, Ub, alpha, eta)
            if record:
                hist.append((pr, pb, alpha))
    return pr, pb, hist


def nashconv(pr, pb, Ur, Ub):
    """Exploitability of mixed strategies on the grid game."""
    return float((Ur @ pb).max() - pr @ Ur @ pb + (pr @ Ub).max() - pr @ Ub @ pb)


# =============================================================================
# 4. Nash-DQN
# =============================================================================
def features(a_red, a_blue):
    return np.column_stack([a_red, a_blue, np.ones(len(a_red))])          # 5 inputs


PLAIN = dict(hidden=(20,), act="relu", opt="sgd", lr=0.05)          # the original network
UPGRADED = dict(hidden=(32, 32), act="tanh", opt="adam", lr=0.003)  # standard parts only, nothing game specific


class QNet:
    """Input: the two actions. Output: (Q_red, Q_blue). A plain multilayer network
    (ReLU or tanh hidden layers), trained by plain SGD or Adam on sampled rewards."""

    def __init__(self, rng, hidden=(20,), act="relu", opt="sgd", lr=0.05):
        dims = [5, *hidden, 2]
        self.act, self.opt, self.lr, self.t = act, opt, lr, 0
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(dims[:-1], dims[1:])]
        self.W[-1] *= 0.1
        self.b = [np.zeros(b) for b in dims[1:]]
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]

    def forward(self, X):
        hs, zs = [X], []
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            z = hs[-1] @ W + b; zs.append(z)
            hs.append(z if k == len(self.W) - 1 else (np.maximum(z, 0) if self.act == "relu" else np.tanh(z)))
        return hs[-1], (hs, zs)

    def train_step(self, X, Y):
        out, (hs, zs) = self.forward(X)
        d = (out - Y) / len(X)                                  # least squares on sampled rewards
        gW, gb = [], []
        for k in reversed(range(len(self.W))):
            gW.insert(0, hs[k].T @ d); gb.insert(0, d.sum(0))
            if k:
                slope = (zs[k - 1] > 0) if self.act == "relu" else 1 - hs[k] ** 2
                d = (d @ self.W[k].T) * slope
        params, grads = self.W + self.b, gW + gb
        if self.opt == "sgd":
            for p, g in zip(params, grads):
                p -= self.lr * g
            return
        self.t += 1                                             # Adam: each weight gets its own step size
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g; self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            p -= self.lr * (self.m[i] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[i] / (1 - 0.999 ** self.t)) + 1e-8)


ALL_X = features(ACTS[np.repeat(np.arange(NA), NA)], ACTS[np.tile(np.arange(NA), NA)])


def train_nets(game, rng, K=3, upgraded=True, steps=3000, batch=40, record=False):
    """Train K networks on rewards from random action pairs. The network is never
    told the reward formula. Returns the nets and the Q-fit error curve of the first.
    Their tables are averaged later (an ensemble, inspired by Averaged-DQN)."""
    Ur, Ub = payoff_tables(game)
    true = np.column_stack([Ur.ravel(), Ub.ravel()])
    nets, fit = [], []
    for k in range(K):
        net = QNet(rng, **(UPGRADED if upgraded else PLAIN))
        for s in range(steps):
            i = rng.integers(NA, size=batch); j = rng.integers(NA, size=batch)
            net.train_step(features(ACTS[i], ACTS[j]), np.column_stack([Ur[i, j], Ub[i, j]]))
            if record and k == 0 and s % 50 == 0:
                fit.append(float(np.sqrt(((net.forward(ALL_X)[0] - true) ** 2).mean())))
        nets.append(net)
    return nets, fit


def _climb(red, blue, who, k, qfun):
    """Move one coordinate of one player to its best value on the learned Q,
    by a coarse to fine search over [0, 1]. Returns how far it moved."""
    vec = red if who == 0 else blue
    lo, hi = 0.0, 1.0
    for n in (401, 41, 41):
        c = np.linspace(lo, hi, n)
        R = np.repeat(red[None], n, 0); B = np.repeat(blue[None], n, 0)
        (R if who == 0 else B)[:, k] = c
        i = int(qfun(R, B)[:, who].argmax()); step = (hi - lo) / (n - 1)
        lo, hi = max(0.0, c[i] - step), min(1.0, c[i] + step)
    moved = abs(c[i] - vec[k]); vec[k] = c[i]
    return moved


def solve_dqn(game, nets, purify=True, refine=True):
    """MMD on the averaged learned Q, then purification, then continuous refinement.
    Graded in the TRUE continuous game."""
    out = sum(n.forward(ALL_X)[0] for n in nets) / len(nets)
    Qr, Qb = out[:, 0].reshape(NA, NA), out[:, 1].reshape(NA, NA)
    pr, pb, _ = mmd_anneal(Qr, Qb)
    ir, ib = int(pr.argmax()), int(pb.argmax())
    if purify:                         # pure best responses on the learned Q until nobody moves
        for _ in range(30):
            nr = int(Qr[:, ib].argmax()); nb = int(Qb[nr, :].argmax())
            if (nr, nb) == (ir, ib):
                break
            ir, ib = nr, nb
    red, blue = ACTS[ir].astype(float).copy(), ACTS[ib].astype(float).copy()
    grid_red, grid_blue = red.copy(), blue.copy()
    if refine:                         # climb the learned Q anywhere in the square
        qfun = lambda R, B: sum(n.forward(features(R, B))[0] for n in nets) / len(nets)
        for _ in range(300):
            moved = max(_climb(red, blue, 0, 0, qfun), _climb(red, blue, 0, 1, qfun),
                        _climb(red, blue, 1, 0, qfun), _climb(red, blue, 1, 1, qfun))
            if moved < 1e-6:
                break
    nr_, nb_ = game.nash()
    return dict(red=red, blue=blue, grid_red=grid_red, grid_blue=grid_blue,
                exploit=game.exploitability(red, blue),
                dog_off=float(np.hypot(*(game.mix(red, blue) - game.mix(nr_, nb_)))))


STAGES = ["original Nash-DQN (ReLU, SGD)", "+ purification", "+ Adam, tanh, 2 layers of 32",
          "+ 3 networks averaged", "+ continuous refinement"]


def ablation(n_games, steps, seed=0):
    """Each upgrade added on top of the last, on the same random games."""
    rng_games = np.random.default_rng(seed)
    res = {s: {"exploit": [], "dog_off": []} for s in STAGES}
    for g in range(n_games):
        game = DogGame(rng_games.random(2), rng_games.random(2), w=0.3 + 0.4 * rng_games.random())
        plain, _ = train_nets(game, np.random.default_rng(1000 + g), K=1, upgraded=False, steps=steps)
        up, _ = train_nets(game, np.random.default_rng(2000 + g), K=3, upgraded=True, steps=steps)
        runs = [solve_dqn(game, plain, purify=False, refine=False),
                solve_dqn(game, plain, purify=True, refine=False),
                solve_dqn(game, up[:1], purify=True, refine=False),
                solve_dqn(game, up, purify=True, refine=False),
                solve_dqn(game, up, purify=True, refine=True)]
        for s, r in zip(STAGES, runs):
            res[s]["exploit"].append(r["exploit"]); res[s]["dog_off"].append(r["dog_off"])
        print(f"  game {g + 1:2d}/{n_games}: exploitability original {runs[0]['exploit']:.4f} -> "
              f"upgraded {runs[-1]['exploit']:.5f}", flush=True)
    return res


# =============================================================================
# 5. Q19: does reacting to the dog's position pay, under inertia?
# =============================================================================
def q19_values(game, who, n=201):
    """Exact values on a dog grid, by value iteration, for one player while the
    other holds its Nash action forever:
        V_react: best possible policy that may react to the dog's position
        V_fixed: holding its own Nash action forever
    The game separates by coordinate (reward, dynamics and actions all do), so
    each coordinate is solved in 1D and the 2D value is the sum."""
    nr, nb = game.nash()
    d = np.linspace(0, 1, n); a = np.linspace(0, 1, n)
    Vs, Vfs = [], []
    for k in range(2):
        if who == "red":
            h, ws, a_fix, b = game.hr[k], game.w, nr[k], nb[k]
        else:
            h, ws, a_fix, b = game.hb[k], 1 - game.w, nb[k], nr[k]
        r = -(d - h) ** 2                                       # reward on the current dog
        nxt = game.w0 * d[:, None] + (1 - game.w0) * (ws * a[None, :] + (1 - ws) * b)
        nxt_f = game.w0 * d + (1 - game.w0) * (ws * a_fix + (1 - ws) * b)
        V = np.zeros(n); Vf = np.zeros(n)
        for _ in range(5000):
            nV = r + game.gamma * np.interp(nxt, d, V).max(1)
            nVf = r + game.gamma * np.interp(nxt_f, d, Vf)
            done = max(np.abs(nV - V).max(), np.abs(nVf - Vf).max()) < 1e-11
            V, Vf = nV, nVf
            if done:
                break
        Vs.append(V); Vfs.append(Vf)
    V2 = Vs[0][:, None] + Vs[1][None, :]                        # [x index, y index]
    Vf2 = Vfs[0][:, None] + Vfs[1][None, :]
    return d, V2, Vf2


Q19_SETUPS = {
    "A (.9,.2)/(.1,.8)": ((0.9, 0.2), (0.1, 0.8)),
    "B (.88,.12)/(.3,.65)": ((0.88, 0.12), (0.3, 0.65)),
    "C (.8,.5)/(.2,.5)": ((0.8, 0.5), (0.2, 0.5)),
    "D (.7,.7)/(.2,.3)": ((0.7, 0.7), (0.2, 0.3)),
    "E (.95,.95)/(.05,.05)": ((0.95, 0.95), (0.05, 0.05)),
    "F (.45,.2)/(.3,.8) interior": ((0.45, 0.2), (0.3, 0.8)),
}


def q19_table(w0s=(0.0, 0.3, 0.6, 0.9)):
    rows = []
    for name, (hr, hb) in Q19_SETUPS.items():
        for w0 in w0s:
            game = DogGame(hr, hb, w=0.5, w0=w0)
            row = dict(setup=name, w0=w0)
            for who in ("red", "blue"):
                d, V, Vf = q19_values(game, who)
                c = len(d) // 2
                rel = (V - Vf) / np.abs(Vf).clip(1e-9) * 100
                row[who + "_centre"] = float(rel[c, c])
                row[who + "_worst"] = float(rel.max())
                row[who + "_worst_abs"] = float((V - Vf).max())
            rows.append(row)
    return rows


# =============================================================================
# Drawing helpers
# =============================================================================
def draw_yard(ax, game=None, title=None):
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor="#f1efe3", edgecolor="#d6cdbe", lw=1.2, zorder=0))
    ax.set_xlim(-0.06, 1.06); ax.set_ylim(-0.06, 1.06); ax.set_aspect("equal"); ax.axis("off")
    if game is not None:
        draw_house(ax, game.hr, RED, RED_D); draw_house(ax, game.hb, BLUE, BLUE_D)
    if title:
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")


def draw_house(ax, p, col, dark, s=0.035):
    x, y = p
    ax.add_patch(Rectangle((x - s, y - s), 2 * s, 1.5 * s, facecolor=col, edgecolor="none", zorder=6))
    ax.add_patch(Polygon([(x - 1.3 * s, y + 0.5 * s), (x, y + 1.6 * s), (x + 1.3 * s, y + 0.5 * s)],
                         facecolor=dark, edgecolor="none", zorder=6))


def draw_dog(ax, p, size=150):
    ax.scatter(*p, s=size, color=DOGC, edgecolor="white", linewidth=1.5, zorder=9)


def draw_trails(ax, trail, red=RED, blue=BLUE, dogc=INK, ls="-", lw=1.6, alpha=1.0):
    dogs, reds, blues = trail
    for pts, col in ((reds, red), (blues, blue), (dogs, dogc)):
        ax.plot(pts[:, 0], pts[:, 1], ls, color=col, lw=lw, alpha=alpha, zorder=4)
        ax.scatter(pts[1:, 0], pts[1:, 1], s=9, color=col, alpha=alpha, zorder=5)
        ax.scatter(*pts[0], s=46, facecolor="white", edgecolor=col, linewidth=1.4, alpha=alpha, zorder=5)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8.5)


# =============================================================================
# Figures
# =============================================================================
def fig_game(dqn_runs):
    """Best response dynamics vs Nash-DQN players, with trails, on a corner game and an interior game."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), dpi=160)
    for ax, (game, label, dqn) in zip(axes, dqn_runs):
        draw_yard(ax, game, label)
        nr, nb = game.nash()
        br = simulate(game, best_response_policy(game))
        dq = simulate(game, lambda a_r, a_b, d=dqn: (d["red"], d["blue"]))
        draw_trails(ax, dq, red=MOSS, blue=MOSS, dogc=MOSS, ls="--", lw=1.3, alpha=0.75)
        draw_trails(ax, br)
        ax.scatter(*nr, marker="*", s=260, color=EMBER, zorder=8)
        ax.scatter(*nb, marker="*", s=260, color=EMBER, zorder=8)
        draw_dog(ax, br[0][-1])
    fig.suptitle("The dog game: both kinds of player reach the same equilibrium", fontsize=12.5, color=INK, x=0.04, ha="left")
    fig.text(0.04, 0.03, f"w = {game.w}, inertia w0 = {game.w0}, players start at their houses and walk at most 0.15 per round.  "
             "Solid: best response players (red pick, blue pick, black dog).  Dashed green: Nash-DQN players.  "
             "Star: exact Nash.", fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(FIG / "1_game_and_trails.png", facecolor="white"); plt.close(fig)


def fig_mmd_clouds(game, hist):
    picks = [0, 120 * 5, 120 * 10, len(hist) - 1]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5), dpi=160)
    nr, nb = game.nash()
    cr = int(np.argmin(((ACTS - nr) ** 2).sum(1)))
    for ax, k in zip(axes, picks):
        pr, pb, alpha = hist[k]
        draw_yard(ax, game, f"magnet α = {alpha:.3f}\nchance red on its Nash corner: {pr[cr]:.0%}")
        ax.scatter(ACTS[:, 0] - 0.018, ACTS[:, 1] + 0.018, s=1400 * pb, color=BLUE, alpha=0.6, edgecolor="none", zorder=3)
        ax.scatter(ACTS[:, 0] + 0.018, ACTS[:, 1] - 0.018, s=1400 * pr, color=RED, alpha=0.6, edgecolor="none", zorder=3)
        ax.scatter(*nr, marker="*", s=150, color=EMBER, zorder=8); ax.scatter(*nb, marker="*", s=150, color=EMBER, zorder=8)
        draw_dog(ax, game.mix(pr @ ACTS, pb @ ACTS), 110)
    fig.suptitle("MMD: each player is a cloud of chances over 49 spots; weakening the magnet settles it on the Nash corner",
                 fontsize=12, color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(FIG / "2_mmd_clouds.png", facecolor="white"); plt.close(fig)


def fig_mmd_convergence(game, hist):
    Ur, Ub = payoff_tables(game)
    nr, nb = game.nash()
    cr = int(np.argmin(((ACTS - nr) ** 2).sum(1))); cb = int(np.argmin(((ACTS - nb) ** 2).sum(1)))
    steps = np.arange(len(hist))
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6), dpi=160)
    ax[0].semilogy(steps, [h[2] for h in hist], color=MOSS, lw=2)
    ax[0].set_title("Magnet strength α, weakened in 16 levels", fontsize=10.5)
    ax[1].plot(steps, [h[0][cr] for h in hist], color=RED, lw=2, label="red on (1, 0)")
    ax[1].plot(steps, [h[1][cb] for h in hist], color=BLUE, lw=2, ls="--", label="blue on (0, 1)")
    ax[1].set_title("Chance each player stands on its Nash spot", fontsize=10.5); ax[1].legend(frameon=False, fontsize=8.5)
    ax[2].semilogy(steps, [nashconv(h[0], h[1], Ur, Ub) for h in hist], color=EMBER, lw=2)
    ax[2].set_title("Exploitability of the soft equilibrium (grid game)", fontsize=10.5)
    for a in ax:
        a.set_xlabel("MMD step", fontsize=9); style(a)
    fig.tight_layout(); fig.savefig(FIG / "3_mmd_convergence.png", facecolor="white"); plt.close(fig)


def fig_dqn_one_game(game, fit_plain, fit_up, sol_plain, sol_up):
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160, gridspec_kw=dict(width_ratios=[1.25, 1]))
    x = np.arange(len(fit_plain)) * 50
    ax[0].semilogy(x, fit_plain, color=EMBER, lw=2, label="original: ReLU, plain SGD")
    ax[0].semilogy(x, fit_up, color=MOSS, lw=2, label="upgraded: tanh, Adam (first of 3 networks)")
    ax[0].set_xlabel("training step", fontsize=9); ax[0].set_ylabel("Q-fit error (RMSE)", fontsize=9)
    ax[0].set_title("The network learns the payoff table from sampled play", fontsize=10.5)
    ax[0].legend(frameon=False, fontsize=8.5); style(ax[0])
    draw_yard(ax[1], game, "Where each version tells the players to stand")
    nr, nb = game.nash()
    for sol, col, mk, lab in ((sol_plain, EMBER, "s", f"original: exploitability {sol_plain['exploit']:.4f}"),
                              (sol_up, MOSS, "o", f"upgraded: exploitability {sol_up['exploit']:.1e}")):
        ax[1].scatter(*sol["red"], marker=mk, s=110, facecolor="none", edgecolor=col, linewidth=2.2, zorder=7, label=lab)
        ax[1].scatter(*sol["blue"], marker=mk, s=110, facecolor="none", edgecolor=col, linewidth=2.2, zorder=7)
    ax[1].scatter(*nr, marker="*", s=200, color=INK, zorder=8, label="exact Nash")
    ax[1].scatter(*nb, marker="*", s=200, color=INK, zorder=8)
    ax[1].scatter(ACTS[:, 0], ACTS[:, 1], s=4, color="#c4bcaf", zorder=1)
    ax[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.0), ncol=1)
    fig.suptitle(f"Nash-DQN on a game with an interior equilibrium (red house {tuple(game.hr.tolist())}, blue house {tuple(game.hb.tolist())})",
                 fontsize=12, color=INK, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "4_nash_dqn_one_game.png", facecolor="white"); plt.close(fig)


def fig_ablation(res):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), dpi=160)
    y = np.arange(len(STAGES))[::-1]
    for a, key, ttl in ((ax[0], "exploit", "Exploitability in the true continuous game (log scale)"),
                        (ax[1], "dog_off", "Dog's resting point: distance from the Nash one")):
        vals = [np.array(res[s][key]) for s in STAGES]
        a.barh(y, [v.mean() for v in vals], color=[EMBER, EMBER, MOSS, MOSS, MOSS], alpha=0.85, height=0.6, label="mean")
        a.scatter([np.median(v) for v in vals], y, color=INK, s=22, zorder=5, label="median")
        a.scatter([v.max() for v in vals], y, color=INK, marker="|", s=160, zorder=5, label="worst")
        a.set_yticks(y); a.set_yticklabels(STAGES, fontsize=9)
        a.set_xscale("log"); a.set_title(ttl, fontsize=10.5); style(a)
    ax[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    n = len(res[STAGES[0]]["exploit"])
    fig.suptitle(f"Upgrading the Nash-DQN, one step at a time, on {n} random games", fontsize=12.5, color=INK, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "5_nash_dqn_ablation.png", facecolor="white"); plt.close(fig)


def fig_q19(rows):
    game = DogGame(*Q19_SETUPS["B (.88,.12)/(.3,.65)"], w=0.5, w0=0.9)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)
    gains = {who: q19_values(game, who) for who in ("red", "blue")}
    vmax = max(1e-6, max(float((V - Vf).max()) for _, V, Vf in gains.values()))   # one shared scale
    for a, who, cmap in ((ax[0], "red", "Reds"), (ax[1], "blue", "Blues")):
        d, V, Vf = gains[who]
        im = a.imshow((V - Vf).T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, vmin=0, vmax=vmax)
        draw_house(a, game.hr, RED, RED_D); draw_house(a, game.hb, BLUE, BLUE_D)
        a.scatter(0.5, 0.5, marker="x", s=70, color=INK, zorder=8)
        a.set_title(f"{who.capitalize()}'s value gain from reacting to the dog\n(by where the dog starts; x = centre; "
                    f"largest {float((V - Vf).max()):.3f})", fontsize=10)
        a.set_xlabel("dog x", fontsize=9); a.set_ylabel("dog y", fontsize=9); style(a)
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.03)
    names = list(Q19_SETUPS)
    for name, col in zip(names, [INK, RED, BLUE, MOSS, MUTED, EMBER]):
        rs = [r for r in rows if r["setup"] == name]
        ax[2].plot([r["w0"] for r in rs], [max(r["red_worst_abs"], r["blue_worst_abs"]) for r in rs],
                   "o-", color=col, lw=1.8, ms=4, label=name)
    ax[2].set_xlabel("inertia w0", fontsize=9); ax[2].set_ylabel("largest value gain (any start)", fontsize=9)
    ax[2].set_title("Gain from reacting, worst starting position", fontsize=10); ax[2].legend(frameon=False, fontsize=7.5); style(ax[2])
    fig.suptitle("Q19: with inertia, the fixed Nash action is best from the centre, but not from every dog position "
                 "(setup B, w0 = 0.9)", fontsize=12, color=INK, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(FIG / "6_q19_inertia.png", facecolor="white"); plt.close(fig)


def gif_game(game):
    from matplotlib.animation import FuncAnimation, PillowWriter
    trail = simulate(game, best_response_policy(game), rounds=30)
    fig, ax = plt.subplots(figsize=(5.2, 5.4), dpi=110)

    def frame(t):
        ax.clear(); draw_yard(ax, game, f"Round {t}")
        part = tuple(x[: t + 1] for x in trail)
        if t > 0:
            draw_trails(ax, part)
        ax.scatter(*part[1][-1], s=160, color=RED, edgecolor="white", zorder=9)
        ax.scatter(*part[2][-1], s=160, color=BLUE, edgecolor="white", zorder=9)
        draw_dog(ax, part[0][-1])
    anim = FuncAnimation(fig, frame, frames=len(trail[0]), interval=250)
    anim.save(FIG / "7_game_animation.gif", writer=PillowWriter(fps=4)); plt.close(fig)


# =============================================================================
# 6. The live, interactive visualiser (a matplotlib window)
# =============================================================================
class LiveApp:
    """Interactive dog game. Drag a house with the mouse; use the sliders and buttons.

    Left:  the yard. Players, dog, round by round trails, kept runs, exact Nash stars,
           and (optional) the dog flow field: where the dog gets pulled from each spot.
    Right: MMD's clouds for the current game (press "Run MMD" to watch them settle),
           and live readouts: exploitability, distances, Nash-DQN status, and Q19
           (could a player gain by reacting to where the dog is right now?).
    """
    KEPT_COLORS = ["#b8862e", "#1baf7a", "#8a4fc9", "#eb6834"]

    def __init__(self, fig=None):
        from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
        self.fig = fig or plt.figure(figsize=(14, 8.4))
        self.fig.patch.set_facecolor("white")
        self.hr, self.hb = np.array([0.88, 0.12]), np.array([0.3, 0.65])
        self.mode, self.show_flow = "br", True
        self.kept, self.kept_count = [], 0
        self.dqn_key, self.dqn = None, None
        self.q19 = None
        self.mmd_hist, self.mmd_k = None, 0
        self.run_left = 0
        self.dragging = None
        self.info_note = ""

        f = self.fig
        self.ax = f.add_axes([0.03, 0.22, 0.46, 0.72])
        self.ax_mmd = f.add_axes([0.56, 0.5, 0.24, 0.42])
        self.ax_info = f.add_axes([0.56, 0.2, 0.42, 0.27]); self.ax_info.axis("off")
        self.ax_mmdtxt = f.add_axes([0.81, 0.5, 0.17, 0.42]); self.ax_mmdtxt.axis("off")
        f.text(0.03, 0.965, "The dog game, live", fontsize=15, color=INK, weight="bold")
        f.text(0.2, 0.968, "drag a house to move it", fontsize=9.5, color=MUTED)

        s = lambda rect, label, lo, hi, v: Slider(f.add_axes(rect), label, lo, hi, valinit=v, color=MOSS)
        self.s_w = s([0.12, 0.135, 0.3, 0.025], "w (pull to red)", 0.1, 0.9, 0.5)
        self.s_w0 = s([0.12, 0.095, 0.3, 0.025], "w0 (inertia)", 0.0, 0.9, 0.6)
        self.s_step = s([0.12, 0.055, 0.3, 0.025], "max step", 0.0, 0.5, 0.15)
        for sl in (self.s_w, self.s_w0, self.s_step):
            sl.label.set_fontsize(9); sl.on_changed(lambda _v: self.reset())

        def b(rect, label, fn):
            bt = Button(f.add_axes(rect), label, color="#f4f1ea", hovercolor="#e6e0d3")
            bt.on_clicked(lambda _e: fn())
            return bt
        self.buttons = [
            b([0.50, 0.12, 0.10, 0.045], "Play one round", self.step),
            b([0.61, 0.12, 0.10, 0.045], "Run to equilibrium", self.run),
            b([0.72, 0.12, 0.07, 0.045], "Reset", self.reset),
            b([0.50, 0.06, 0.10, 0.045], "Keep paths", self.keep),
            b([0.61, 0.06, 0.10, 0.045], "Clear kept", self.clear_kept),
            b([0.72, 0.06, 0.07, 0.045], "Run MMD", self.run_mmd),
        ]
        for bt in self.buttons:
            bt.label.set_fontsize(9)
        self.radio = RadioButtons(f.add_axes([0.81, 0.06, 0.17, 0.1]), ["best response", "Nash-DQN"], activecolor=MOSS)
        self.radio.on_clicked(self.set_mode)
        self.check = CheckButtons(f.add_axes([0.81, 0.165, 0.17, 0.04]), ["dog flow field"], [True])
        self.check.on_clicked(lambda _l: self.toggle_flow())
        for a in (self.radio.ax, self.check.ax):
            a.set_frame_on(False)

        self.timer = f.canvas.new_timer(interval=60); self.timer.add_callback(self._tick)
        self.mmd_timer = f.canvas.new_timer(interval=30); self.mmd_timer.add_callback(self._mmd_tick)
        self.q19_timer = f.canvas.new_timer(interval=350); self.q19_timer.add_callback(self._q19_tick)
        f.canvas.mpl_connect("button_press_event", self._press)
        f.canvas.mpl_connect("motion_notify_event", self._move)
        f.canvas.mpl_connect("button_release_event", self._release)
        self.reset()

    # ---------- the game state ----------
    @property
    def game(self):
        return DogGame(self.hr, self.hb, w=self.s_w.val, w0=self.s_w0.val)

    def reset(self):
        g = self.game
        self.a_r, self.a_b = self.hr.copy(), self.hb.copy()
        self.dog = g.mix(self.a_r, self.a_b); self.round = 0
        self.trail = [(self.dog.copy(), self.a_r.copy(), self.a_b.copy())]
        self.run_left = 0; self.timer.stop()
        self.mmd_hist = None; self.mmd_timer.stop()
        key = (tuple(self.hr.round(3)), tuple(self.hb.round(3)), round(self.s_w.val, 3), round(self.s_w0.val, 3))
        if key != getattr(self, "q19_key", None):  # Q19 depends only on houses, w and w0
            self.q19, self.q19_key = None, key
            self.q19_timer.stop(); self.q19_timer.start()   # recompute shortly, once dragging stops
        self.draw()

    def targets(self):
        g = self.game
        if self.mode == "dqn":
            self.ensure_dqn()
            return self.dqn["red"], self.dqn["blue"]
        t_r = g.br_red(self.a_b)
        return t_r, g.br_blue(t_r)

    def step(self, redraw=True):
        g = self.game
        t_r, t_b = self.targets()
        self.a_r, self.a_b = walk(self.a_r, t_r, self.s_step.val), walk(self.a_b, t_b, self.s_step.val)
        self.dog = g.step_dog(self.dog, self.a_r, self.a_b); self.round += 1
        self.trail.append((self.dog.copy(), self.a_r.copy(), self.a_b.copy()))
        if redraw:
            self.draw()

    def run(self):
        st = self.s_step.val
        crossing = int(np.ceil(1.5 / st)) + 10 if st > 0 else 0
        self.run_left = min(250, max(30 + round(self.s_w0.val * 120), crossing))
        if self.mode == "dqn":
            self.ensure_dqn()
        self.timer.start()

    def _tick(self):
        if self.run_left <= 0:
            self.timer.stop(); return
        self.run_left -= 1; self.step()

    def keep(self):
        if len(self.trail) < 2:
            return
        label = ("DQN" if self.mode == "dqn" else "BR") + f" · w {self.s_w.val:.2f}, w0 {self.s_w0.val:.2f}"
        self.kept.append(dict(trail=list(self.trail), label=label,
                              color=self.KEPT_COLORS[self.kept_count % len(self.KEPT_COLORS)]))
        self.kept_count += 1
        self.kept = self.kept[-len(self.KEPT_COLORS):]
        self.draw()

    def clear_kept(self):
        self.kept, self.kept_count = [], 0; self.draw()

    def set_mode(self, label):
        self.mode = "dqn" if label == "Nash-DQN" else "br"
        if self.mode == "dqn":
            self.ensure_dqn()
        self.reset()

    def toggle_flow(self):
        self.show_flow = not self.show_flow; self.draw()

    # ---------- Nash-DQN, trained on the current game when needed ----------
    def ensure_dqn(self):
        key = (tuple(self.hr.round(2)), tuple(self.hb.round(2)), round(self.s_w.val, 2))
        if key == self.dqn_key and self.dqn is not None:
            return
        self.info_note = "training Nash-DQN on this game (3 networks)..."; self.draw()
        try:
            self.fig.canvas.flush_events()
        except NotImplementedError:
            pass
        g = self.game
        nets, _ = train_nets(g, np.random.default_rng(0), K=3, upgraded=True, steps=3000)
        self.dqn = solve_dqn(g, nets); self.dqn_key = key; self.info_note = ""

    # ---------- MMD on the current game ----------
    def run_mmd(self):
        Ur, Ub = payoff_tables(self.game)
        _, _, self.mmd_hist = mmd_anneal(Ur, Ub, record=True)
        self.mmd_k = 0; self.mmd_timer.start()

    def _mmd_tick(self):
        if self.mmd_hist is None:
            self.mmd_timer.stop(); return
        self.mmd_k = min(self.mmd_k + 60, len(self.mmd_hist) - 1)    # about 32 frames
        self.draw()
        if self.mmd_k >= len(self.mmd_hist) - 1:
            self.mmd_timer.stop()

    # ---------- Q19 for the current game (debounced: runs after you stop dragging) ----------
    def _q19_tick(self):
        self.q19_timer.stop()
        g = self.game
        self.q19 = {who: q19_values(g, who, n=101) for who in ("red", "blue")}
        self.draw()

    def q19_here(self, who):
        d, V, Vf = self.q19[who]
        i = int(round(np.clip(self.dog[0], 0, 1) * (len(d) - 1)))
        j = int(round(np.clip(self.dog[1], 0, 1) * (len(d) - 1)))
        return float(V[i, j] - Vf[i, j]), float((V[i, j] - Vf[i, j]) / max(abs(Vf[i, j]), 1e-9) * 100)

    # ---------- mouse: drag a house ----------
    def _press(self, e):
        if e.inaxes is not self.ax or e.xdata is None:
            return
        p = np.array([e.xdata, e.ydata])
        dr, db = np.hypot(*(p - self.hr)), np.hypot(*(p - self.hb))
        if min(dr, db) < 0.06:
            self.dragging = "red" if dr <= db else "blue"

    def _move(self, e):
        if not self.dragging or e.inaxes is not self.ax or e.xdata is None:
            return
        p = np.clip([e.xdata, e.ydata], 0, 1)
        if self.dragging == "red":
            self.hr = p
        else:
            self.hb = p
        self.reset()

    def _release(self, _e):
        self.dragging = None

    # ---------- drawing ----------
    def draw(self):
        g, ax = self.game, self.ax
        ax.clear(); draw_yard(ax, g)
        nr, nb = g.nash()
        if self.show_flow:                          # where the dog gets pulled from each spot
            m = g.mix(self.a_r, self.a_b)
            xs = np.linspace(0.04, 0.96, 11); X, Y = np.meshgrid(xs, xs)
            U, Vv = (1 - g.w0) * (m[0] - X), (1 - g.w0) * (m[1] - Y)
            ax.quiver(X, Y, U, Vv, color="#6b4a2b", alpha=0.28, angles="xy", scale_units="xy", scale=3.2, width=0.0035, zorder=1)
        for k in self.kept:                         # kept runs, for comparison
            t = k["trail"]
            for idx, ls, lw in ((1, ":", 1.2), (2, ":", 1.2), (0, "-", 2.0)):
                pts = np.array([x[idx] for x in t])
                ax.plot(pts[:, 0], pts[:, 1], ls, color=k["color"], lw=lw, alpha=0.85, zorder=3)
        if len(self.trail) > 1:
            draw_trails(ax, tuple(np.array([x[i] for x in self.trail]) for i in range(3)))
        ax.plot(*zip(self.a_r, self.dog), "--", color=RED, alpha=0.5, lw=1); ax.plot(*zip(self.a_b, self.dog), "--", color=BLUE, alpha=0.5, lw=1)
        ax.scatter(*nr, marker="*", s=240, color=EMBER, zorder=7); ax.scatter(*nb, marker="*", s=240, color=EMBER, zorder=7)
        ax.scatter(*self.a_r, s=230, color=RED, edgecolor="white", linewidth=2, zorder=10)
        ax.scatter(*self.a_b, s=230, color=BLUE, edgecolor="white", linewidth=2, zorder=10)
        draw_dog(ax, self.dog, 230)
        if self.kept:
            for n, k in enumerate(self.kept):
                ax.text(0.0, -0.045 - 0.035 * n, "— " + k["label"], color=k["color"], fontsize=8.5, transform=ax.transData)
        self._draw_mmd(); self._draw_info()
        self.fig.canvas.draw_idle()

    def _draw_mmd(self):
        g, ax = self.game, self.ax_mmd
        ax.clear(); draw_yard(ax, g)
        nr, nb = g.nash()
        cr = int(np.argmin(((ACTS - nr) ** 2).sum(1)))
        if self.mmd_hist is None:
            pr = pb = np.full(NA, 1 / NA); alpha, k = 0.3, 0
        else:
            pr, pb, alpha = self.mmd_hist[self.mmd_k]; k = self.mmd_k
        ax.scatter(ACTS[:, 0] - 0.018, ACTS[:, 1] + 0.018, s=900 * pb, color=BLUE, alpha=0.6, edgecolor="none", zorder=3)
        ax.scatter(ACTS[:, 0] + 0.018, ACTS[:, 1] - 0.018, s=900 * pr, color=RED, alpha=0.6, edgecolor="none", zorder=3)
        ax.scatter(*nr, marker="*", s=120, color=EMBER, zorder=8); ax.scatter(*nb, marker="*", s=120, color=EMBER, zorder=8)
        ax.set_title("MMD clouds for this game", fontsize=10.5, color=INK, loc="left")
        t = self.ax_mmdtxt; t.clear(); t.axis("off")
        lines = [("magnet strength α", MUTED), (f"{alpha:.3f}", MOSS), ("", INK),
                 ("chance red is on the grid", MUTED), ("spot nearest its Nash", MUTED), (f"{pr[cr]:.0%}", RED_D), ("", INK),
                 (f"MMD step {k} of 1920", MUTED), ("", INK),
                 ("Press Run MMD to watch", MUTED), ("the clouds settle as the", MUTED), ("magnet weakens.", MUTED)]
        for n, (s, c) in enumerate(lines):
            t.text(0.02, 0.98 - n * 0.08, s, color=c, fontsize=12 if c in (MOSS, RED_D) else 9, weight="bold" if c in (MOSS, RED_D) else "normal",
                   va="top", transform=t.transAxes)

    def _draw_info(self):
        g, t = self.game, self.ax_info
        t.clear(); t.axis("off")
        nr, nb = g.nash()
        ur, ub = g.payoffs(self.a_r, self.a_b)
        rows = [(f"Round {self.round}", INK, "bold"),
                (f"Dog's squared distance:  red house {np.sum((self.dog - g.hr) ** 2):.4f},  blue house {np.sum((self.dog - g.hb) ** 2):.4f}", INK, "normal"),
                (f"Exploitability of the current picks: {g.exploitability(self.a_r, self.a_b):.5f}   (0 = exact Nash)", INK, "normal"),
                (f"Exact Nash: red ({nr[0]:.2f}, {nr[1]:.2f}), blue ({nb[0]:.2f}, {nb[1]:.2f})  (stars)", MUTED, "normal")]
        if self.mode == "dqn":
            note = getattr(self, "info_note", "")
            if note:
                rows.append((note, MOSS, "normal"))
            elif self.dqn is not None:
                rows.append((f"Nash-DQN answer: exploitability {self.dqn['exploit']:.1e}, dog {self.dqn['dog_off']:.3f} "
                             f"from its Nash resting point", MOSS, "normal"))
        else:
            rows.append(("Players: best response (each moves towards its best pick)", MUTED, "normal"))
        if self.q19 is None:
            rows.append(("Q19: working out whether reacting to the dog would pay...", MUTED, "normal"))
        else:
            (gr, pr_), (gb, pb_) = self.q19_here("red"), self.q19_here("blue")
            col = EMBER if max(gr, gb) > 1e-6 else MUTED
            rows.append(("Q19, from the dog's spot now: gain from reacting to the dog", col, "normal"))
            rows.append((f"    red {gr:.4f} ({pr_:.1f}%),  blue {gb:.4f} ({pb_:.1f}%)  vs holding the Nash action", col, "normal"))
        for n, (s, c, wt) in enumerate(rows):
            t.text(0.0, 0.98 - n * 0.125, s, color=c, fontsize=9.5, weight=wt, va="top", transform=t.transAxes)


def live():
    if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        print("No display found, so the live window cannot open here. Run this on your own computer:\n"
              "    python3 dog_game.py --live")
        return
    app = LiveApp()
    plt.show()
    return app


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=30, help="random games for the Nash-DQN test (default 30)")
    ap.add_argument("--steps", type=int, default=3000, help="training steps per network (default 3000)")
    ap.add_argument("--quick", action="store_true", help="fast run: 6 games, 1500 steps")
    ap.add_argument("--gif", action="store_true", help="also save an animation of the game")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--live", action="store_true", help="only open the live window")
    ap.add_argument("--no-live", action="store_true", help="only run the analysis and save figures")
    args = ap.parse_args()
    if args.live:
        live(); return
    if args.no_live:
        plt.switch_backend("Agg")
    if args.quick:
        args.games, args.steps = 6, 1500
    FIG.mkdir(exist_ok=True)
    t0 = time.time()

    corner = DogGame((0.9, 0.2), (0.1, 0.8), w=0.5, w0=0.6)
    interior = DogGame((0.45, 0.2), (0.3, 0.8), w=0.5, w0=0.6)

    print("1. Exact Nash equilibrium (continuous game)")
    for name, g in (("corner game", corner), ("interior game", interior)):
        nr, nb = g.nash()
        print(f"   {name}: red {nr.round(3)}, blue {nb.round(3)}, dog rests at {g.mix(nr, nb).round(3)}, "
              f"exploitability {g.exploitability(nr, nb):.1e}")

    print("\n2. MMD on the 7 x 7 grid (exact payoff table, corner game)")
    Ur, Ub = payoff_tables(corner)
    pr, pb, hist = mmd_anneal(Ur, Ub, record=True)
    nr, _ = corner.nash(); cr = int(np.argmin(((ACTS - nr) ** 2).sum(1)))
    print(f"   after annealing: red puts {pr[cr]:.0%} on its Nash corner; most likely spot "
          f"{ACTS[pr.argmax()]}, grid exploitability {nashconv(pr, pb, Ur, Ub):.4f}")
    fig_mmd_clouds(corner, hist); fig_mmd_convergence(corner, hist)

    print("\n3. Nash-DQN on one interior game")
    plain, fit_plain = train_nets(interior, np.random.default_rng(args.seed), K=1, upgraded=False, steps=args.steps, record=True)
    up, fit_up = train_nets(interior, np.random.default_rng(args.seed + 1), K=3, upgraded=True, steps=args.steps, record=True)
    sol_plain = solve_dqn(interior, plain, purify=False, refine=False)
    sol_up = solve_dqn(interior, up)
    print(f"   original: exploitability {sol_plain['exploit']:.4f}, dog off Nash {sol_plain['dog_off']:.3f}")
    print(f"   upgraded: exploitability {sol_up['exploit']:.1e}, dog off Nash {sol_up['dog_off']:.4f}")
    fig_dqn_one_game(interior, fit_plain, fit_up, sol_plain, sol_up)
    sol_corner = solve_dqn(corner, train_nets(corner, np.random.default_rng(args.seed + 2), K=3, steps=args.steps)[0])
    fig_game([(corner, "Corner game", sol_corner), (interior, "Interior game", sol_up)])

    print(f"\n4. Nash-DQN upgrades, tested on {args.games} random games ({args.steps} training steps per network)")
    res = ablation(args.games, args.steps, args.seed)
    print(f"\n   {'stage':28s} {'mean expl.':>11} {'median':>9} {'worst':>9} {'dog off':>9}")
    for s in STAGES:
        e = np.array(res[s]["exploit"]); d = np.array(res[s]["dog_off"])
        print(f"   {s:28s} {e.mean():11.5f} {np.median(e):9.5f} {e.max():9.5f} {d.mean():9.4f}")
    fig_ablation(res)

    print("\n5. Q19: gain from reacting to the dog's position (other player holds its Nash action)")
    rows = q19_table()
    print(f"   {'setup':28s} {'w0':>4} {'red: centre':>12} {'any start':>10} {'blue: centre':>13} {'any start':>10}")
    for r in rows:
        print(f"   {r['setup']:28s} {r['w0']:4.1f} {r['red_centre']:11.4f}% {r['red_worst']:9.3f}% "
              f"{r['blue_centre']:12.4f}% {r['blue_worst']:9.3f}%")
    worst = max(max(r["red_worst"], r["blue_worst"]) for r in rows if r["w0"] > 0)
    print(f"\n   Without inertia (w0 = 0) the gain is 0 everywhere. With inertia, from the centre start the\n"
          f"   corner setups (A to E) show 0 gain, but from some starting positions reacting to the dog\n"
          f"   pays (up to {worst:.0f}% here), and setup F (interior) gains even from the centre. So the fixed\n"
          f"   Nash action is optimal along its own path, not from every state: it is not a Markov\n"
          f"   perfect equilibrium once the dog has inertia.")
    fig_q19(rows)

    if args.gif:
        gif_game(corner)
    print(f"\nFigures written to {FIG}  ({time.time() - t0:.0f} s)")
    if not args.no_live:
        print("\nOpening the live window (close it to finish)...")
        live()


if __name__ == "__main__":
    main()
