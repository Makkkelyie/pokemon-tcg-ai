"""How often does our network pick the move a ladder player actually made? (offline, no games)

    python scripts/agreement.py data/raw/replays_exc --seat-file EPS.json --kw '{"new_cards": true}'

For each replay, one PolicySearchAgent (policy argmax, no search, no guards) is fed every
observation one seat saw, in order, so its card tracker matches; at each decision with a real
choice its pick is compared with the recorded action (as a set for multi-picks).

--seat-file: JSON list of [episode_id, our_submission_id, our_seat, ...] rows (from the
our_ladder cache); the *other* seat is evaluated, i.e. the strong opponent. Without it both
seats are evaluated.

Reports agreement overall, on decisions where a Playground card (id >= 1268) is visible to the
deciding player, and per select context.
"""
import argparse
import collections
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from replay_trace import decisions  # noqa: E402

from ptcg.agents import make_agent  # noqa: E402

NEW = 1268


def visible_new(obs):
    cur = obs["current"]
    for p in cur["players"]:
        for c in (p.get("active") or []) + (p.get("bench") or []) + (p.get("hand") or []) + (p.get("discard") or []):
            if c and c.get("id", 0) >= NEW:
                return True
    return any((o.get("id") or 0) >= NEW for o in (obs["select"].get("deck") or []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay_dir")
    ap.add_argument("--seat-file")
    ap.add_argument("--kw", default="{}")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    kw = {"mode": "none", "guess": "none", "ko_guard": False, **json.loads(a.kw)}
    jobs = []
    if a.seat_file:
        for row in json.load(open(a.seat_file)):
            jobs.append((os.path.join(a.replay_dir, f"{row[0]}.json"), [1 - row[2]]))
    else:
        jobs = [(p, [0, 1]) for p in sorted(glob.glob(os.path.join(a.replay_dir, "*.json")))]
    if a.limit:
        jobs = jobs[: a.limit]
    tot = collections.Counter()
    by_ctx = collections.defaultdict(lambda: [0, 0])
    for path, seats in jobs:
        ep = json.load(open(path))
        for seat in seats:
            deck = ep["steps"][1][seat].get("action")
            if not isinstance(deck, list) or len(deck) != 60:
                continue
            agent = make_agent("ps", deck, seed=0, **kw)
            for rnd, turn, s, obs, act in decisions(ep):
                if s != seat:
                    continue
                sel = obs["select"]
                pred = agent.act(obs)  # also advances the tracker
                if len(sel["option"]) < 2 and sel.get("minCount", 1) == sel.get("maxCount", 1):
                    continue
                ok = sorted(pred) == sorted(act)
                new = visible_new(obs)
                tot["n"] += 1
                tot["ok"] += ok
                tot["n_new"] += new
                tot["ok_new"] += ok and new
                c = by_ctx[sel.get("context")]
                c[0] += ok
                c[1] += 1
    r = {"decisions": tot["n"], "agree": tot["ok"] / max(1, tot["n"]),
         "decisions_new_visible": tot["n_new"], "agree_new_visible": tot["ok_new"] / max(1, tot["n_new"]),
         "by_context": {k: [v[0], v[1]] for k, v in sorted(by_ctx.items())}}
    print(json.dumps({k: v for k, v in r.items() if k != "by_context"}))
    for k, (ok, n) in sorted(by_ctx.items(), key=lambda kv: -kv[1][1])[:10]:
        print(f"  context {k:>3}: {ok}/{n} = {ok / n:.3f}")
    if a.out:
        json.dump(r, open(a.out, "w"))


if __name__ == "__main__":
    main()
