"""How strong is a local Excadrill pilot? Deck E (our network) against Excadrill piloted by each agent folder.

    python scripts/exc_pilot_check.py build/ext_dcf787a1_base build/ext_dcf787a1_busy3 -n 40

On the ladder Deck E wins about 0.02-0.05 of its matches against real Excadrill pilots.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ptcg.match import AgentSpec, run_matches  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pilots", nargs="+", help="agent folders (main.py + deck.csv) piloting the opponent")
    ap.add_argument("--deck", default="data/derived/field_1206/1652a67e.csv")
    ap.add_argument("--kw", default='{"mode": "none", "guess": "none"}')
    ap.add_argument("-n", type=int, default=40)
    ap.add_argument("-w", "--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--show", type=int, default=0, help="print this many per-match rows")
    a = ap.parse_args()
    me = AgentSpec("ps", a.deck, json.loads(a.kw))
    for p in a.pilots:
        seen = []
        s = run_matches(me, AgentSpec("ext", a.deck, {"path": p}), a.n, workers=a.workers, seed=a.seed,
                        progress=lambda rows: seen.__setitem__(slice(None), rows))
        for r in sorted(seen, key=lambda r: r["i"])[: a.show]:
            print("   ", {k: r[k] for k in r if k not in ("errors",)})
        print(f"{os.path.basename(os.path.normpath(p)):24s} Deck E match score {s['match_score']:.3f} "
              f"[{s['match_ci95'][0]:.3f}, {s['match_ci95'][1]:.3f}]  games {s['game_win_rate']:.3f}  n {s['matches']}  errors {len(s['errors'])}", flush=True)


if __name__ == "__main__":
    main()
