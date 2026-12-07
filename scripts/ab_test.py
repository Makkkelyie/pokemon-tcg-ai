"""Paired A/B test: is a candidate agent/deck better than the baseline against a share-weighted field?

    python scripts/ab_test.py --cand-kw '{"new_cards": "data/derived/models/bc_rows_e1.pt"}' \
        --field 1652a67e=.3,exc=.2 --dir data/derived/field_1100

Candidate and baseline each play the same opponents on the same deal seeds, from both seats
(ptcg.match.ab_test). Games are reproducible (ptcg/seeding.py), so slots where both agents make
the same decisions play out identically and cancel; only discordant slots carry signal. The run
stops when the SPRT accepts H1 (mean score gain >= --d1) or H0 (no gain), or after --max-pairs.
Both agents default to the policy-search agent in argmax mode with the KO guard, on --base-deck.
The summary is appended to --out as one JSON line.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ptcg.match import AgentSpec, ab_test  # noqa: E402


def deck_path(name, d):
    return name if name.endswith(".csv") else os.path.join(d, f"{name}.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--field", required=True, help="comma-separated opponent=share pairs (decks in --dir)")
    p.add_argument("--dir", default="data/derived/field_1100")
    p.add_argument("--base-deck", default="1652a67e")
    p.add_argument("--cand-deck", help="defaults to --base-deck")
    p.add_argument("--base-kw", default="{}", help="extra JSON kwargs for the baseline")
    p.add_argument("--cand-kw", default="{}", help="extra JSON kwargs for the candidate")
    p.add_argument("--opp-kw", default="{}", help="extra JSON kwargs for the opponents")
    p.add_argument("--bo", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("-w", "--workers", type=int, default=7)
    p.add_argument("--batch-pairs", type=int, default=14, help="deal pairs per batch between SPRT checks")
    p.add_argument("--max-pairs", type=int, default=400)
    p.add_argument("--d0", type=float, default=0.0, help="H0 mean match-score gain")
    p.add_argument("--d1", type=float, default=0.05, help="H1 mean match-score gain")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--beta", type=float, default=0.05)
    p.add_argument("--min-discordant", type=int, default=20, help="slots with different results needed before stopping")
    p.add_argument("--out", default="results/ab_tests.jsonl")
    a = p.parse_args()

    kw = {"mode": "none", "guess": "none"}
    shares = {k: float(v) for k, v in (kv.split("=") for kv in a.field.split(","))}
    opps = {o: AgentSpec("ps", deck_path(o, a.dir), {**kw, **json.loads(a.opp_kw)}) for o in shares}
    base = AgentSpec("ps", deck_path(a.base_deck, a.dir), {**kw, **json.loads(a.base_kw)})
    cand = AgentSpec("ps", deck_path(a.cand_deck or a.base_deck, a.dir), {**kw, **json.loads(a.cand_kw)})
    t0 = time.time()

    def progress(s):
        lo, hi = s["bounds"]
        print(f"{s['slots']:4d} slots  cand {s['cand_score']:.3f}  base {s['base_score']:.3f}  "
              f"diff {s['diff']:+.3f} [{s['diff_ci95'][0]:+.3f}, {s['diff_ci95'][1]:+.3f}]  "
              f"discordant {s['discordant']:.2f}  LLR {s['llr']:+.2f} ({lo:.2f}, {hi:.2f})  "
              f"{time.time() - t0:.0f}s", flush=True)

    r = ab_test(cand, base, opps, shares, bo=a.bo, seed=a.seed, workers=a.workers, batch_pairs=a.batch_pairs,
                max_pairs=a.max_pairs, d0=a.d0, d1=a.d1, alpha=a.alpha, beta=a.beta,
                min_discordant=a.min_discordant, progress=progress)
    if not r["seeded"]:
        print("WARNING: games were not seeded (seeding library unavailable); pairing gives no variance reduction")
    for o, d in sorted(r["by_opp"].items()):
        print(f"  {o:>12}: n {d['n']:4d}  cand {d['cand']:.3f}  base {d['base']:.3f}")
    print(f"verdict {r['verdict']}  ({len(r['errors'])} errors)")
    row = {"cand": cand.label(), "base": base.label(), "field": shares, "seed": a.seed, "d0": a.d0, "d1": a.d1,
           "s": round(time.time() - t0), **{k: v for k, v in r.items() if k != "errors"}, "errors": r["errors"][:5]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
