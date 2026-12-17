"""Self-play data: play our agent against a share-weighted local field and save our side's decisions
in the format of scripts/build_bc_data.py, so scripts/train_bc.py can train on them.

    python scripts/selfplay.py --out data/derived/sp1 -n 600 --temp 1.0 \
        --field 1652a67e=.30,loppilot=.25,f23b6ed6=.15,a83311a9=.15,dc058243=.15

Our agent samples its moves from the policy at temperature --temp (exploration). Each match is
one npz (<out>/<seed>_<i>.npz) with the rows of our decisions only and `win` set to the match
result, so `train_bc.py --winners-only` imitates the moves of matches we won (filtered
behaviour cloning on our own games, a simple form of expert iteration).

Opponents: a deck hash plays our network in argmax mode (`ps`, deck from --dir); a name that is a
folder under build/ (for example ext_5b3c6b0f_loppilot, or the short form loppilot) is an
external agent bundle.
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from ptcg.match import AgentSpec, play_match, seeded_pool  # noqa: E402


class Recorder:
    """Wraps an agent and keeps (obs, action) for every decision with a select prompt."""

    def __init__(self, agent):
        self.agent, self.log = agent, []

    def __call__(self, obs):
        act = self.agent(obs)
        if obs.get("select") and obs.get("current"):
            self.log.append((copy.deepcopy(obs), [int(a) for a in act]))
        return act


def to_episode(deck, log, seat, won):
    """Replay-shaped dict for build_bc_data.encode_episode: only our seat's decisions."""
    steps = [[{}, {}], [{}, {}]]
    steps[1][seat] = {"action": list(deck)}
    for obs, act in log:
        steps[-1][seat].update({"status": "ACTIVE", "observation": obs})
        steps.append([{}, {}])
        steps[-1][seat] = {"action": act}
    rewards = [0, 0]
    rewards[seat] = 1 if won else -1
    rewards[1 - seat] = -rewards[seat]
    return {"steps": steps, "rewards": rewards}


def opp_spec(name, d):
    for cand in (os.path.join(ROOT, "build", name), os.path.join(ROOT, "build", f"ext_{name}")):
        if os.path.isdir(cand):
            return AgentSpec("ext", os.path.join(cand, "deck.csv"), {"path": cand})
    if os.path.isdir(os.path.join(ROOT, "build")):
        hits = [p for p in os.listdir(os.path.join(ROOT, "build")) if p.startswith("ext_") and p.endswith(name)]
        if len(hits) == 1:
            cand = os.path.join(ROOT, "build", hits[0])
            return AgentSpec("ext", os.path.join(cand, "deck.csv"), {"path": cand})
    return AgentSpec("ps", os.path.join(d, f"{name}.csv"), {"mode": "none", "guess": "none"})


def _one(args):
    me, opp, oname, seed, swap, out = args
    from build_bc_data import encode_episode
    dest = os.path.join(out, f"{seed}_{int(swap)}.npz")
    if os.path.exists(dest):
        return oname, None, "cached"
    ag = Recorder(me.build(seed * 2))
    op = opp.build(seed * 2 + 1)
    seat = 1 if swap else 0
    agents = [op, ag] if swap else [ag, op]
    t0 = time.time()
    r = play_match(agents, bo=3, game_seed=seed)
    if r.errors or r.winner not in (0, 1):
        return oname, None, f"skip {r.errors[:1]}"
    won = r.winner == seat
    deck = ag.agent.deck if hasattr(ag.agent, "deck") else None
    if deck is None:
        from ptcg.engine import load_deck
        deck = load_deck(me.deck_path)
    d = encode_episode(to_episode(deck, ag.log, seat, won))
    if d is None:
        return oname, won, "empty"
    np.savez_compressed(dest, **d)
    return oname, won, f"{len(d['target'])} rows {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("-n", type=int, default=200, help="matches")
    ap.add_argument("--field", required=True, help="opponent=share pairs")
    ap.add_argument("--dir", default="data/derived/field_1206")
    ap.add_argument("--deck", default="data/derived/field_1206/1652a67e.csv")
    ap.add_argument("--kw", default='{"mode": "none", "guess": "none"}', help="our agent's kwargs")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("-w", "--workers", type=int, default=6)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    kw = json.loads(a.kw)
    kw["play_temp"] = a.temp
    me = AgentSpec("ps", a.deck, kw)
    shares = {k: float(v) for k, v in (p.split("=") for p in a.field.split(","))}
    opps = {k: opp_spec(k, a.dir) for k in shares}
    rng = random.Random(a.seed)
    names, weights = list(shares), list(shares.values())
    tasks = []
    for i in range(a.n):
        o = rng.choices(names, weights)[0]
        tasks.append((me, opps[o], o, a.seed * 1000003 + i, i % 2 == 1, a.out))
    stats = {}
    t0 = time.time()
    with seeded_pool(a.workers) as pool:
        for k, (o, won, msg) in enumerate(pool.imap_unordered(_one, tasks), 1):
            if won is not None:
                s = stats.setdefault(o, [0, 0])
                s[0] += int(won)
                s[1] += 1
            if k % 20 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} {time.time() - t0:.0f}s " +
                      " ".join(f"{o} {w}/{n}" for o, (w, n) in sorted(stats.items())), flush=True)
    print(json.dumps({o: {"won": w, "n": n} for o, (w, n) in stats.items()}))


if __name__ == "__main__":
    main()
