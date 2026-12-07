"""Reproducible engine randomness (ptcg/seeding.py) and the paired A/B statistics."""
import os
import subprocess
import sys

import pytest

from ptcg import seeding
from ptcg.match import schedule, sprt_bounds, sprt_llr

from .conftest import ROOT, requires_engine

TRACE = r"""
import json, sys
sys.path.insert(0, sys.argv[1])
from ptcg import seeding
from ptcg.engine import default_deck_path, ensure_cg, load_deck
cg = ensure_cg()
deck = load_deck(default_deck_path())

def trace(seed):
    seeding.seed_game(seed)
    with seeding.game_stream():
        obs, _ = cg.game.battle_start(deck, deck)
    out = []
    for _ in range(40):
        if obs["current"]["result"] >= 0:
            break
        out.append(obs["search_begin_input"])
        sel = obs["select"]
        with seeding.game_stream():
            obs = cg.game.battle_select(list(range(max(1, sel["minCount"]))))
    with seeding.game_stream():
        cg.game.battle_finish()
    return "".join(out)

print(seeding.active(), trace(3) == trace(3), trace(3) != trace(4))
"""


@requires_engine
@pytest.mark.skipif(sys.platform != "darwin", reason="the interposer is macOS-only")
def test_same_seed_same_game():
    env = seeding.worker_env()
    assert env, "could not build build/libseedrng.dylib"
    out = subprocess.run([sys.executable, "-c", TRACE, ROOT], env={**os.environ, **env},
                         capture_output=True, text=True, timeout=120)
    assert out.stdout.split() == ["True", "True", "True"], out.stderr[-2000:]


def test_without_library_seeding_is_a_noop():
    if seeding.active():
        pytest.skip("this test process was started with the interposer")
    seeding.seed_game(1)
    with seeding.game_stream():
        pass


def test_schedule_follows_shares_in_every_prefix():
    s = schedule({"a": 0.5, "b": 0.3, "c": 0.2}, 100)
    assert [s.count(x) for x in "abc"] == [50, 30, 20]
    assert schedule({"a": 0.5, "b": 0.3, "c": 0.2}, 40, start=60) == s[60:]
    for n in (10, 20):
        assert abs(s[:n].count("a") - n / 2) <= 1


def test_sprt_moves_toward_the_true_hypothesis():
    lo, hi = sprt_bounds()
    assert lo < 0 < hi
    better = [1, 0, 0, 0, 1, 0, -1, 0, 1, 0] * 50  # mean +0.1, 500 slots
    same = [1, 0, 0, -1, 0, 0, 1, 0, -1, 0] * 100  # mean 0, 1000 slots
    assert sprt_llr(better, 0.0, 0.05) > hi
    assert sprt_llr(same, 0.0, 0.05) < lo
    assert sprt_llr([0] * 50, 0.0, 0.05) == 0.0  # identical play: no evidence either way
