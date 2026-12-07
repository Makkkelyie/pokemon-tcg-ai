"""Human-readable trace of a downloaded ladder replay: per turn, both boards and every decision.

    python scripts/replay_trace.py data/raw/replays_exc/128497573.json [--round 1] [--me 0]

Each line is "T<turn> P<seat> <option chosen>", using trace_game.describe on the observation the
deciding seat saw. Board snapshots are printed at the first decision of each turn.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trace_game import board, describe  # noqa: E402

from ptcg.engine import ensure_cg  # noqa: E402


def decisions(ep):
    """Yield (round, turn, seat, obs, chosen option indices) for every ACTIVE decision."""
    steps = ep["steps"]
    for i in range(len(steps) - 1):
        for seat in (0, 1):
            a = steps[i][seat]
            obs = a.get("observation") or {}
            if a.get("status") != "ACTIVE" or not obs.get("current") or not obs.get("select"):
                continue
            act = steps[i + 1][seat].get("action")
            if isinstance(act, list) and act and all(isinstance(x, int) for x in act):
                yield obs["current"].get("round") or 1, obs["current"].get("turn") or 0, seat, obs, act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay")
    ap.add_argument("--round", type=int)
    ap.add_argument("--me", type=int, help="mark this seat as us")
    ap.add_argument("--max-turn", type=int, default=99)
    a = ap.parse_args()
    ensure_cg()
    ep = json.load(open(a.replay))
    last = None
    for rnd, turn, seat, obs, act in decisions(ep):
        if (a.round and rnd != a.round) or turn > a.max_turn:
            continue
        if (rnd, turn) != last:
            last = (rnd, turn)
            print(f"\n=== round {rnd} turn {turn} (first player P{obs['current'].get('firstPlayer')})")
            print(board(obs))
        sel = obs["select"]
        opts = sel["option"]
        if len(opts) < 2 and sel.get("minCount", 1) == sel.get("maxCount", 1):
            continue  # forced
        tag = " (us)" if a.me == seat else ""
        chosen = "; ".join(describe(obs, opts[k]) for k in act if k < len(opts))
        print(f"  T{turn} P{seat}{tag} ctx{sel.get('context')} [{len(opts)} opts] -> {chosen}")


if __name__ == "__main__":
    main()
