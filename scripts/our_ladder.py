"""Our own ladder results by opponent archetype, and the opponent field to test decks against.

The daily episode export only covers matches between top agents, so this pulls our submissions'
episodes directly (public endpoints, no auth), parses each replay with meta_analysis.parse_episode
and caches one summary per episode.

    python scripts/our_ladder.py 57859176 57859183 --since 2026-11-05 --min-opp 1000 \
        --field-out data/derived/field

Prints match win rate per (submission, opponent archetype), first/second-player game win rates,
and the archetype mix of opponents rated >= --min-opp. With --field-out it writes the most common
list of each archetype as <hash>.csv for scripts/deck_gauntlet.py.
"""
import argparse
import collections
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meta_analysis import ROOT, archetype, load_card_names, parse_episode  # noqa: E402

LIST_URL = "https://www.kaggle.com/api/i/competitions.EpisodeService/ListEpisodes"
REPLAY_URL = "https://www.kaggle.com/competitions/episodes/{}/replay.json"


def curl(*args):
    return subprocess.run(["curl", "-sfL", *args], capture_output=True, check=True, timeout=300).stdout


def episodes(sid, since, min_opp):
    body = json.dumps({"submissionId": sid})
    out = []
    for e in json.loads(curl("-X", "POST", LIST_URL, "-H", "content-type: application/json", "-d", body))["episodes"]:
        if e["type"] != "EPISODE_TYPE_PUBLIC" or e["createTime"] < since:
            continue
        me = next(a for a in e["agents"] if a.get("submissionId") == sid)
        op = next(a for a in e["agents"] if a.get("submissionId") != sid)
        if me.get("reward") is None or (op.get("initialScore") or 0) < min_opp:
            continue
        out.append(dict(ep=e["id"], sub=sid, seat=e["agents"].index(me), win=me["reward"] > op["reward"],
                        opp_score=op["initialScore"]))
    return out


def summary(job, cache):
    path = os.path.join(cache, f"{job['ep']}.json")
    if os.path.exists(path):
        return json.load(open(path))
    try:
        s = parse_episode(curl(REPLAY_URL.format(job["ep"])))
    except Exception as e:  # one missing replay should not stop the rest
        return {"error": f"{job['ep']}: {e!r}"}
    s.update(job)
    json.dump(s, open(path, "w"))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subs", nargs="+", type=int)
    ap.add_argument("--since", default="2000-01-01")
    ap.add_argument("--min-opp", type=float, default=0.0)
    ap.add_argument("--cache", default=os.path.join(ROOT, "data", "derived", "our_episodes"))
    ap.add_argument("--field-out")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    jobs = [j for s in a.subs for j in episodes(s, a.since, a.min_opp)]
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda j: summary(j, a.cache), jobs))
    bad = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    print(f"{len(rows)} episodes parsed, {len(bad)} failed")
    names, info = load_card_names()

    t = collections.defaultdict(lambda: [0, 0])
    seat_games = collections.defaultdict(lambda: [0, 0])
    mix, lists = collections.Counter(), {}
    for r in rows:
        od = r["decks"][1 - r["seat"]]
        arch = archetype(r["lists"][od], names, info) if od in r["lists"] else "?"
        t[(r["sub"], arch)][0] += r["win"]
        t[(r["sub"], arch)][1] += 1
        if od in r["lists"]:
            mix[(arch, od)] += 1
            lists[od] = r["lists"][od]
        for g in r["games"]:
            if g["winner"] != 2:
                k = (r["sub"], "first" if g["first"] == r["seat"] else "second")
                seat_games[k][0] += g["winner"] == r["seat"]
                seat_games[k][1] += 1
    for sid in a.subs:
        print(f"\nsubmission {sid}: match wins / matches by opponent archetype")
        for (s, arch), (w, n) in sorted(t.items(), key=lambda kv: -kv[1][1]):
            if s == sid and n >= 5:
                print(f"   {arch:45s} {w:3d}/{n:<3d} {w / n:.2f}")
        for side in ("first", "second"):
            w, n = seat_games[(sid, side)]
            if n:
                print(f"   games going {side}: {w}/{n} {w / n:.2f}")

    by_arch = collections.Counter()
    for (arch, _), n in mix.items():
        by_arch[arch] += n
    total = sum(by_arch.values()) or 1
    print(f"\nopponent field (rated >= {a.min_opp:g}), {total} matches:")
    for arch, n in by_arch.most_common(12):
        top = max((d for (ar, d) in mix if ar == arch), key=lambda d: mix[(arch, d)])
        print(f"   {arch:45s} {n / total:.2f}  most common list {top}")
        if a.field_out:
            os.makedirs(a.field_out, exist_ok=True)
            with open(os.path.join(a.field_out, f"{top}.csv"), "w") as f:
                f.write("\n".join(map(str, lists[top])) + "\n")


if __name__ == "__main__":
    main()
