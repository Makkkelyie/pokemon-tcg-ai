"""Local best-of-N match runner mirroring kaggle_environments' cabt interpreter.

Differences from the official env are deliberate and small: no JSON replay
rendering, and an optional per-game overage-time budget (600 s per player per
game on Kaggle) that is reported but only enforced when `enforce_time=True`.
"""
from __future__ import annotations

import contextlib
import math
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field

from . import seeding
from .engine import ensure_cg, load_deck

MAX_STEPS_PER_GAME = 20000


@dataclass
class MatchResult:
    winner: int  # 0, 1, or 2 (draw)
    game_winners: list[int] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    think_time: list[float] = field(default_factory=lambda: [0.0, 0.0])
    max_game_time: list[float] = field(default_factory=lambda: [0.0, 0.0])
    decisions: list[int] = field(default_factory=lambda: [0, 0])


def _bo_decided(res, bo):
    remain = bo - sum(res)
    if res[0] > res[1] + remain:
        return 0
    if res[1] > res[0] + remain:
        return 1
    if remain <= 0:
        return 2
    return -1


def play_match(agents, bo: int = 3, time_limit: float = 600.0, enforce_time: bool = False,
               pool_per_game: bool = True, game_seed: int | None = None) -> MatchResult:
    """Play one best-of-`bo` episode between two callables (Kaggle agent signature).

    With game_seed and the seeding library loaded (ptcg/seeding.py), game k of the match draws
    its shuffles and coin flips from a stream seeded by (game_seed, k): rerunning gives the same
    games, and two agent pairs given the same seed see the same deals.

    The ladder (kaggle-environments 1.32.7 in the replays) resets the 600 s pool
    at the start of every game; pool_per_game=False shares one pool per match,
    as kaggle-environments 1.33.0 does.
    """
    cg = ensure_cg()
    game = cg.game
    out = MatchResult(winner=-1)
    deck_obs = {"select": None, "logs": [], "current": None, "search_begin_input": None}
    decks = []
    for p in range(2):
        try:
            d = agents[p](dict(deck_obs, remainingOverageTime=time_limit))
            if len(d) != 60:
                raise ValueError("deck size")
            decks.append(list(d))
        except Exception as e:  # invalid deck -> lose episode
            out.errors.append(f"p{p} deck: {e!r}")
            out.winner = 1 - p
            return out

    res = [0, 0, 0]
    count = 0
    remaining = [time_limit, time_limit]
    while True:
        if game_seed is not None:
            seeding.seed_game(game_seed * 1000003 + count)
        with seeding.game_stream():
            obs, sd = game.battle_start(decks[0], decks[1], count % 2 != 0)
        if obs is None:
            p = sd.errorPlayer if sd.errorPlayer >= 0 else 0
            out.errors.append(f"p{p} battle_start error {sd.errorType}")
            out.winner = 1 - p
            return out
        if pool_per_game:
            remaining = [time_limit, time_limit]
        steps = 0
        loser = -1
        while obs["current"]["result"] < 0:
            p = obs["current"]["yourIndex"]
            obs["remainingOverageTime"] = remaining[p]
            t0 = time.perf_counter()
            try:
                action = agents[p](obs)
                err = None
            except Exception as e:
                err = f"p{p} agent exception: {e!r}"
            dt = time.perf_counter() - t0
            remaining[p] -= dt
            out.think_time[p] += dt
            out.decisions[p] += 1
            if err is None and enforce_time and remaining[p] < 0:
                err = f"p{p} timeout"
            if err is None:
                try:
                    with seeding.game_stream():
                        obs = game.battle_select([int(a) for a in action])
                except Exception as e:
                    err = f"p{p} invalid action {action!r}: {e!r}"
            if err is not None:
                out.errors.append(err)
                loser = p
                break
            steps += 1
            if steps > MAX_STEPS_PER_GAME:
                out.errors.append("step limit")
                break
        for q in range(2):
            out.max_game_time[q] = max(out.max_game_time[q], time_limit - remaining[q])  # pool used so far
        with seeding.game_stream():
            game.battle_finish()
        if loser >= 0:  # error/timeout ends the whole episode, like the env
            out.winner = 1 - loser
            return out
        r = obs["current"]["result"] if steps <= MAX_STEPS_PER_GAME else 2
        res[min(r, 2)] += 1
        out.game_winners.append(r)
        count += 1
        w = _bo_decided(res, bo)
        if w >= 0:
            out.winner = w
            return out


# ---------------------------------------------------------------- statistics

def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


# ------------------------------------------------------------- parallel runs

@dataclass
class AgentSpec:
    """Picklable description of an agent: registry name + kwargs + deck file."""
    name: str
    deck_path: str
    kwargs: dict = field(default_factory=dict)

    def build(self, seed):
        from .agents import make_agent
        return make_agent(self.name, load_deck(self.deck_path), seed=seed, **self.kwargs)

    def label(self):
        if self.name == "ext":
            return "ext:" + os.path.basename(os.path.normpath(self.kwargs.get("path", "?")))
        kw = ",".join(f"{k}={v}" for k, v in sorted(self.kwargs.items()))
        deck = os.path.splitext(os.path.basename(self.deck_path))[0]
        return f"{self.name}({kw})[{deck}]" if kw else f"{self.name}[{deck}]"


def _run_one(args):
    a, b, i, bo, seed, swap = args
    ag_a, ag_b = a.build(seed * 2), b.build(seed * 2 + 1)
    agents = [ag_b, ag_a] if swap else [ag_a, ag_b]
    r = play_match(agents, bo=bo, game_seed=seed)
    a_idx = 1 if swap else 0
    if r.winner == 2:
        score = 0.5
    else:
        score = 1.0 if r.winner == a_idx else 0.0
    games_a = sum(1 for g in r.game_winners if g == a_idx)
    games_b = sum(1 for g in r.game_winners if g == 1 - a_idx)
    return {
        "i": i,
        "seed": seed,
        "swap": swap,
        "seeded": seeding.active(),
        "score": score,
        "games_a": games_a,
        "games_b": games_b,
        "errors": r.errors,
        "time_a": r.think_time[a_idx],
        "time_b": r.think_time[1 - a_idx],
        "max_game_time_a": r.max_game_time[a_idx],
        "max_game_time_b": r.max_game_time[1 - a_idx],
        "dec_a": r.decisions[a_idx],
        "dec_b": r.decisions[1 - a_idx],
    }


def match_tasks(a: AgentSpec, b: AgentSpec, n: int, bo: int = 3, seed: int = 0, start: int = 0):
    """Matches start..n-1 in seat-swapped pairs: matches 2k and 2k+1 share deal seed k, with
    a in seat 0 and then seat 1, so a seat or deal advantage cancels within the pair."""
    return [(a, b, i, bo, seed * 100003 + i // 2, i % 2 == 1) for i in range(start, n)]


@contextlib.contextmanager
def seeded_pool(workers: int):
    """Spawn pool whose workers load the seeding library (games reproducible); a plain pool
    if it cannot be built. The environment variable is set only while the workers start."""
    env = seeding.worker_env() or {}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        pool = mp.get_context("spawn").Pool(max(1, workers))
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    with pool:
        yield pool


def run_matches(a: AgentSpec, b: AgentSpec, n: int, workers: int = 4, bo: int = 3, seed: int = 0, progress=None):
    """n matches of a vs b in seat-swapped pairs, played in seeded worker processes, so the same
    (a, b, n, seed) gives the same results; workers=0 plays in this process, unseeded."""
    tasks = match_tasks(a, b, n, bo, seed)
    rows = []
    if workers <= 0:
        for t in tasks:
            rows.append(_run_one(t))
            if progress:
                progress(rows)
    else:
        with seeded_pool(workers) as pool:
            for r in pool.imap_unordered(_run_one, tasks):
                rows.append(r)
                if progress:
                    progress(rows)
    rows.sort(key=lambda r: r["i"])
    return summarize(rows)


def summarize(rows):
    n = len(rows)
    score = sum(r["score"] for r in rows)
    wins = sum(1 for r in rows if r["score"] == 1.0)
    ga = sum(r["games_a"] for r in rows)
    gb = sum(r["games_b"] for r in rows)
    lo, hi = wilson(score, n)
    glo, ghi = wilson(ga, ga + gb)
    dec_a = sum(r["dec_a"] for r in rows) or 1
    return {
        "matches": n,
        "match_score": score / n if n else 0.0,
        "match_ci95": (lo, hi),
        "wins": wins,
        "losses": sum(1 for r in rows if r["score"] == 0.0),
        "draws": sum(1 for r in rows if r["score"] == 0.5),
        "game_win_rate": ga / (ga + gb) if ga + gb else 0.0,
        "game_ci95": (glo, ghi),
        "errors": [e for r in rows for e in r["errors"]],
        "seeded": all(r.get("seeded") for r in rows) if rows else False,
        "ms_per_decision_a": 1000 * sum(r["time_a"] for r in rows) / dec_a,
        "max_game_time_a": max((r["max_game_time_a"] for r in rows), default=0.0),
        "rows": rows,
    }


# ------------------------------------------------------ paired A/B with SPRT

def sprt_llr(diffs, d0: float, d1: float) -> float:
    """Log-likelihood ratio of H1 (mean = d1) vs H0 (mean = d0) for paired score differences,
    normal approximation with the sample variance (the GSPRT used by fishtest)."""
    n = len(diffs)
    if n < 2:
        return 0.0
    m = sum(diffs) / n
    var = sum((x - m) ** 2 for x in diffs) / (n - 1)
    if var <= 1e-12:
        return 0.0
    return n * (m * (d1 - d0) - (d1 * d1 - d0 * d0) / 2) / var


def sprt_bounds(alpha: float = 0.05, beta: float = 0.05) -> tuple[float, float]:
    return math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)


def _ab_one(args):
    tag, k, task = args
    return tag, k, _run_one(task)


def schedule(shares: dict, n_pairs: int, start: int = 0) -> list:
    """Opponent for each deal pair: largest share deficit first, so any prefix of the schedule
    follows the shares as closely as possible."""
    names = list(shares)
    tot = sum(shares.values())
    count = {o: 0 for o in names}
    out = []
    for k in range(start + n_pairs):
        o = max(names, key=lambda x: (shares[x] / tot * (k + 1) - count[x], -names.index(x)))
        count[o] += 1
        out.append(o)
    return out[start:]


def ab_test(cand: AgentSpec, base: AgentSpec, opps: dict, shares: dict, *, bo: int = 3, seed: int = 0,
            workers: int = 7, batch_pairs: int = 14, max_pairs: int = 400, d0: float = 0.0, d1: float = 0.05,
            alpha: float = 0.05, beta: float = 0.05, min_discordant: int = 20, progress=None):
    """Candidate vs baseline, each against the same share-weighted opponents on the same deal
    seeds from both seats. Unit of comparison = one (opponent, deal seed, seat) slot, diff =
    cand score - base score in {-1, ..., 1}; slots where both agents play the same game cancel.
    Stops once the SPRT of mean diff d1 against d0 crosses a bound, or after max_pairs deals.
    The variance estimate is meaningless with only a few discordant slots, so the test may stop
    only after min_discordant of them; verdict "same" means the agents almost never diverged.

    opps maps opponent name -> AgentSpec; shares maps the same names to weights."""
    lo, hi = sprt_bounds(alpha, beta)
    rows = {"cand": {}, "base": {}}
    diffs, opp_of, verdict, llr = [], {}, "max_pairs", 0.0
    with seeded_pool(workers) as pool:
        done_pairs = 0
        while done_pairs < max_pairs:
            n_new = min(batch_pairs, max_pairs - done_pairs)
            jobs = []
            for j, o in enumerate(schedule(shares, n_new, done_pairs)):
                k = done_pairs + j
                for i in (2 * k, 2 * k + 1):
                    opp_of[i] = o
                    for tag, spec in (("cand", cand), ("base", base)):
                        (task,) = match_tasks(spec, opps[o], i + 1, bo, seed, start=i)
                        jobs.append((tag, i, task))
            for tag, i, r in pool.imap_unordered(_ab_one, jobs):
                r["opp"] = opp_of[i]
                rows[tag][i] = r
            done_pairs += n_new
            diffs = [rows["cand"][i]["score"] - rows["base"][i]["score"] for i in sorted(rows["cand"])]
            llr = sprt_llr(diffs, d0, d1)
            if progress:
                progress(summarize_ab(rows, diffs, llr, (lo, hi)))
            if sum(1 for x in diffs if x != 0) < min_discordant:
                continue
            if llr >= hi:
                verdict = "H1"
                break
            if llr <= lo:
                verdict = "H0"
                break
    out = summarize_ab(rows, diffs, llr, (lo, hi))
    if verdict == "max_pairs" and sum(1 for x in diffs if x != 0) < min_discordant:
        verdict = "same"
    out["verdict"] = verdict
    return out


def summarize_ab(rows, diffs, llr, bounds):
    n = len(diffs)
    m = sum(diffs) / n if n else 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1)) if n > 1 else 0.0
    by_opp = {}
    for i, rc in rows["cand"].items():
        d = by_opp.setdefault(rc["opp"], {"n": 0, "cand": 0.0, "base": 0.0})
        d["n"] += 1
        d["cand"] += rc["score"]
        d["base"] += rows["base"][i]["score"]
    for d in by_opp.values():
        d["cand"] /= d["n"]
        d["base"] /= d["n"]
    return {
        "slots": n,
        "cand_score": sum(r["score"] for r in rows["cand"].values()) / max(1, n),
        "base_score": sum(r["score"] for r in rows["base"].values()) / max(1, n),
        "diff": m,
        "diff_ci95": (m - 1.96 * sd / math.sqrt(n), m + 1.96 * sd / math.sqrt(n)) if n > 1 else (-1.0, 1.0),
        "discordant": sum(1 for x in diffs if x != 0) / max(1, n),
        "llr": llr,
        "bounds": bounds,
        "by_opp": by_opp,
        "seeded": all(r.get("seeded") for t in rows.values() for r in t.values()),
        "errors": [e for t in rows.values() for r in t.values() for e in r["errors"]],
    }
