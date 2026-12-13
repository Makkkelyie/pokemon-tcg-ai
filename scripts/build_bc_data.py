"""Behaviour-cloning data: every real decision of both seats in ladder replays, encoded exactly
as our network sees it at play time.

    python scripts/build_bc_data.py data/external/episodes/*.zip --out data/derived/bc \
        --exclude data/raw/replays_top_vs_exc --workers 6

Per episode it writes <out>/<episode>.npz with
  rows   float16 (N, OBS_SIZE)  the encoder row for one pick step
  target int16   (N,)           option index chosen at that step (STOP = 63 ends a multi-pick)
  ctx    int16   (N,)           select context
  seat   int8    (N,)
  newv   bool    (N,)           a Playground card (id >= 1268) is visible to the decider
  win    bool    (N,)           the deciding seat won the match

Multi-picks are decomposed the way SearchAgent._decompose plays them: one step per picked
option in the recorded order, then STOP when stopping is legal and fewer than maxCount were
picked. Each seat's card tracker and forced-run counter are advanced exactly as at play time.
Episodes listed in --exclude (a folder of <episode>.json, or a JSON list) are skipped, so
benchmark replays stay held out.
"""
import argparse
import glob
import json
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

NEW = 1268


def _visible_new(obs):
    for p in obs["current"]["players"]:
        for c in (p.get("active") or []) + (p.get("bench") or []) + (p.get("hand") or []) + (p.get("discard") or []):
            if c and c.get("id", 0) >= NEW:
                return True
    return False


def encode_episode(ep, need=None, opp_has=None):
    from ptcg.agents.policy_search import _import_dipam
    from replay_trace import decisions
    _, InfoTracker, *_ = _import_dipam()
    from dipam_ptcg.rl.buffers import OBS_SIZE
    from dipam_ptcg.rl.encoder import encode
    from dipam_ptcg.rl.search_agent import STOP, SearchAgent

    rewards = ep.get("rewards") or [0, 0]
    out = {k: [] for k in ("rows", "target", "ctx", "seat", "newv", "win")}
    for seat in (0, 1):
        deck = ep["steps"][1][seat].get("action")
        if not isinstance(deck, list) or len(deck) != 60:
            continue
        if need is not None and need not in deck:  # --seat-deck-has: only seats playing that card
            continue
        if opp_has:  # --opp-deck-has: only seats facing a deck with one of these cards
            opp = ep["steps"][1][1 - seat].get("action")
            if not isinstance(opp, list) or not set(opp_has) & set(opp):
                continue
        won = (rewards[seat] or 0) > (rewards[1 - seat] or 0)
        tracker, rnd, forced_run = None, None, 0
        row = np.zeros(OBS_SIZE, dtype=np.float32)
        for r, turn, s, obs, act in decisions(ep):
            if s != seat:
                continue
            if r != rnd:
                rnd, tracker, forced_run = r, InfoTracker(deck), 0
            tracker.update(obs)
            sel = obs["select"]
            if SearchAgent._forced(sel) is not None:
                forced_run += 1
                continue
            fr, forced_run = forced_run, 0
            n = len(sel["option"])
            if not act or any(a >= n or a < 0 for a in act) or len(set(act)) != len(act) or n > STOP:
                continue
            newv = _visible_new(obs)
            picked = []
            steps = list(act) if sel["maxCount"] > 1 else act[:1]
            for k, a in enumerate(steps + [STOP]):
                stop_ok = len(picked) >= sel["minCount"] and (sel["maxCount"] > 1 or sel["minCount"] == 0)
                if a == STOP and (not stop_ok or sel["maxCount"] == 1 or len(picked) >= sel["maxCount"]):
                    break
                encode(row, obs, picked, stop_ok, fr, tracker=tracker)
                out["rows"].append(row.astype(np.float16))
                out["target"].append(a)
                out["ctx"].append(sel.get("context") or 0)
                out["seat"].append(seat)
                out["newv"].append(newv)
                out["win"].append(won)
                if a == STOP:
                    break
                picked.append(a)
    if not out["rows"]:
        return None
    return dict(rows=np.stack(out["rows"]), target=np.array(out["target"], np.int16),
                ctx=np.array(out["ctx"], np.int16), seat=np.array(out["seat"], np.int8),
                newv=np.array(out["newv"], bool), win=np.array(out["win"], bool))


def _job(args):
    src, name, out_dir, need, opp_has = args
    dest = os.path.join(out_dir, name.replace(".json", ".npz"))
    if os.path.exists(dest):
        return name, "cached"
    try:
        if src.endswith(".zip"):
            with zipfile.ZipFile(src) as z:
                ep = json.loads(z.read(name))
        else:
            ep = json.load(open(os.path.join(src, name)))
        d = encode_episode(ep, need, opp_has)
    except Exception as e:  # one bad replay should not stop the rest
        return name, f"error {e!r}"
    if d is None:
        return name, "empty"
    np.savez_compressed(dest, **d)
    return name, len(d["target"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+", help="export zips or folders of <episode>.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--only", help="JSON list of episode ids to keep")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seat-deck-has", type=int, help="keep only the seats whose deck contains this card id")
    ap.add_argument("--opp-deck-has", type=int, nargs="+", help="keep only seats whose opponent's deck has any of these")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    skip = set()
    for x in a.exclude:
        if os.path.isdir(x):
            skip |= {os.path.basename(p) for p in glob.glob(os.path.join(x, "*.json"))}
        else:
            skip |= {f"{int(r[0] if isinstance(r, list) else r)}.json" for r in json.load(open(x))}
    only = {f"{int(e)}.json" for e in json.load(open(a.only))} if a.only else None
    jobs, seen = [], set()
    for src in a.sources:
        names = zipfile.ZipFile(src).namelist() if src.endswith(".zip") else \
            [os.path.basename(p) for p in glob.glob(os.path.join(src, "*.json"))]
        for n in names:
            if n.endswith(".json") and n not in skip and n not in seen and (only is None or n in only):
                seen.add(n)
                jobs.append((src, n, a.out, a.seat_deck_has, a.opp_deck_has))
    if a.limit:
        jobs = jobs[: a.limit]
    print(f"{len(jobs)} episodes ({len(skip)} excluded)", flush=True)
    done = rows = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for name, res in ex.map(_job, jobs, chunksize=2):
            done += 1
            if isinstance(res, int):
                rows += res
            elif res != "cached":
                print(name, res, flush=True)
            if done % 100 == 0:
                print(f"{done}/{len(jobs)} episodes, {rows} rows", flush=True)
    print(f"done: {done} episodes, {rows} new rows", flush=True)


if __name__ == "__main__":
    main()
