"""The policy-guided search agent: legal play, real searching, meta guess pool, submission load."""
import os
import subprocess
import sys
import tarfile

from ptcg.agents import make_agent
from ptcg.match import play_match

from .conftest import ROOT, requires_dipam
from .test_agents import LegalityChecker


@requires_dipam
def test_ps_legal_and_searches(deck):
    a = make_agent("ps", deck, seed=0, budget=0.05, max_sims=6, dets=2)
    b = make_agent("heuristic", deck, seed=1)
    r = play_match([LegalityChecker(a), LegalityChecker(b)])
    assert not r.errors, r.errors
    assert a.stats["searched"] > 0
    assert a.stats["errors"] == 0, a.stats


@requires_dipam
def test_gumbel_legal_and_searches(deck):
    a = make_agent("ps", deck, seed=0, mode="gumbel", k=4, dets=2, sims=8, value="blind")
    b = make_agent("heuristic", deck, seed=1)
    r = play_match([LegalityChecker(a), LegalityChecker(b)], bo=1)
    assert not r.errors, r.errors
    assert a.stats["searched"] > 0 and a.stats["sims"] > 0
    assert a.stats["errors"] == 0, a.stats


def _fake_gumbel(values, k=4, sims=16, c_scale=1.0):
    """A PolicySearchAgent whose simulations return a fixed value per action (no engine)."""
    from ptcg.agents.policy_search import PolicySearchAgent
    a = PolicySearchAgent.__new__(PolicySearchAgent)
    a.dets, a.sims, a.c_visit, a.c_scale, a.trace = 4, sims, 50.0, c_scale, []
    a.stats = {"sims": 0}
    a._world = lambda obs: (None, None)
    a._simulate_batch = lambda obs, jobs, me, turn: [values[act] for _, _, act in jobs]
    return a


def test_gumbel_halving_follows_prior_and_value():
    obs = {"current": {"yourIndex": 0, "turn": 3}}
    cands, logp = [10, 11, 12, 13], [-0.1, -2.5, -3.0, -4.0]
    same = _fake_gumbel({c: 0.2 for c in cands})
    assert same._gumbel(obs, cands, logp) == 10  # no value evidence: the prior's choice
    better = _fake_gumbel({10: -0.5, 11: 0.5, 12: -0.5, 13: -0.5})
    assert better._gumbel(obs, cands, logp) == 11  # a clear value gain overrides the prior
    weak = _fake_gumbel({10: 0.0, 11: 0.05, 12: 0.0, 13: 0.0}, c_scale=0.1)
    assert weak._gumbel(obs, cands, logp) == 10  # a small gain does not beat a big prior gap
    assert better.stats["sims"] <= 16 + 4 and better.trace[0]["n"][1] > better.trace[0]["n"][3]


@requires_dipam
def test_ps_policy_only_is_fast(deck):
    a = make_agent("ps", deck, seed=0, mode="none")
    r = play_match([a, make_agent("random", deck, seed=1)])
    assert not r.errors
    assert a.stats["searched"] == 0


@requires_dipam
def test_ko_guard_replaces_end_only_with_a_ko(deck):
    a = make_agent("ps", deck, seed=0, mode="none")
    end, atk, play = {"type": 14}, {"type": 13, "attackId": 1}, {"type": 7, "index": 0}
    obs = {"search_begin_input": "x", "select": {"type": 0, "option": [play, atk, end]}}
    a._attack_kos = lambda o, i: True
    assert a._guard_ko(obs, [2]) == [1]
    assert a._guard_ko(obs, [0]) == [0]  # only an END is ever overridden
    a._attack_kos = lambda o, i: False
    assert a._guard_ko(obs, [2]) == [2]
    assert a.stats["ko_guard"] == 1


@requires_dipam
def test_discard_guard_keeps_the_only_evolution_card(deck):
    from ptcg.cards import card_db
    db = card_db()
    dpx, dreepy, energy = (db.by_name[n][0] for n in ("Dragapult ex", "Dreepy", "Basic {P} Energy"))
    hand = [{"id": dpx}, {"id": energy}, {"id": energy}, {"id": dreepy}]
    me = {"active": [{"id": dreepy, "hp": 70, "maxHp": 70, "energies": []}], "bench": [], "benchMax": 5,
          "hand": hand, "discard": [], "prize": [None] * 6}
    opp = {"active": [], "bench": [], "benchMax": 5, "hand": None, "discard": [], "prize": [None] * 6}
    sel = {"type": 1, "context": 8, "minCount": 2, "maxCount": 2,
           "option": [{"type": 3, "area": 2, "index": i, "playerIndex": 0} for i in range(4)]}
    obs = {"current": {"yourIndex": 0, "players": [me, opp]}, "select": sel}
    a = make_agent("ps", deck, seed=0, mode="none", discard_guard=True)
    out = a._guard_discard(obs, [0, 3])
    assert 0 not in out and sorted(out) != [0, 3] and len(out) == 2
    assert a._guard_discard(obs, [1, 2]) == [1, 2]  # nothing protected was chosen
    me["bench"] = [{"id": dpx, "hp": 320, "maxHp": 320, "energies": []}]  # line in play: no protection
    assert a._guard_discard(obs, [0, 3]) == [0, 3]
    assert a.stats["discard_guard"] == 1


@requires_dipam
def test_guess_pool_matches_revealed_cards():
    import random
    from collections import Counter

    from ptcg.meta import GuessPool

    class FakeTracker:
        opp_known_hand, opp_known_deck, _last_obs = {}, {}, None

    decks = [[1] * 60, [2] * 60]
    pool = GuessPool.__new__(GuessPool)
    pool.decks, pool.weights = decks, [1.0, 1000.0]
    pool.counters = [Counter(d) for d in decks]
    t = FakeTracker()
    t.opp_known_hand = {10: 1, 11: 1}  # two revealed copies of card 1
    rng = random.Random(0)
    assert all(pool.match(t, rng) == 0 for _ in range(20))  # evidence beats the usage prior
    t.opp_known_hand = {}
    assert sum(pool.match(t, rng) for _ in range(200)) > 150  # no evidence: prior dominates


@requires_dipam
def test_ps_submission_loads(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from build_submission import build
    from ptcg.engine import default_deck_path
    _, tar_path = build(default_deck_path(), {"agent": "ps", "budget": 0.02, "max_sims": 4},
                        out_dir=str(tmp_path))
    agent_dir = tmp_path / "agent"
    with tarfile.open(tar_path) as t:
        t.extractall(agent_dir, filter="data")
    assert (agent_dir / "model.pt").exists() and (agent_dir / "dipam_ptcg").is_dir()
    code = f"""
import sys
src = open(r'{agent_dir / "main.py"}').read()
sys.path.append(r'{agent_dir}')
env = {{}}
exec(compile(src, 'main.py', 'exec'), env)
sys.path.pop()
agent = [v for v in env.values() if callable(v)][-1]
assert agent.__name__ == 'agent'
assert type(env['_AGENT']).__name__ == 'PolicySearchAgent'
assert len(agent({{'select': None}})) == 60
print('LOADED')
"""
    out = subprocess.run([sys.executable, "-I", "-c", code], cwd=str(tmp_path), capture_output=True, text=True)
    assert "LOADED" in out.stdout, out.stderr[-3000:]


def test_switch_net_on_opponent_trigger_card():
    """The specialist takes over once the opponent shows a trigger card, and resets per match."""
    from ptcg.agents.policy_search import PolicySearchAgent
    a = PolicySearchAgent.__new__(PolicySearchAgent)
    base, spec = object(), object()
    a.net = a.base_net = base
    a.switch_rules, a.stats = [(spec, frozenset({1406}))], {"switched": 0}
    a._reset_game_state = lambda: None

    def obs(mine, theirs):
        return {"current": {"yourIndex": 0, "players": [{"active": [{"id": mine}]}, {"bench": [{"id": theirs}]}]}}

    a._maybe_switch(obs(1406, 5))  # our own copy does not count
    assert a.net is base
    a._maybe_switch(obs(5, 1406))
    assert a.net is spec and a.stats["switched"] == 1
    a._maybe_switch(obs(5, 7))  # stays switched for the rest of the match
    assert a.net is spec and a.stats["switched"] == 1
    a.new_match()
    assert a.net is base


@requires_dipam
def test_switch_net_plays_legally(deck):
    a = make_agent("ps", deck, seed=0, mode="none", switch_net="data/derived/models/bc_rows_e1.pt",
                   switch_cards=list(deck))  # opponent plays the same deck, so it switches early
    b = make_agent("heuristic", deck, seed=1)
    r = play_match([LegalityChecker(a), LegalityChecker(b)], bo=1)
    assert not r.errors, r.errors
    assert a.stats["switched"] == 1 and a.net is a.switch_rules[0][0]


def test_switch_rules_pick_matching_specialist():
    from ptcg.agents.policy_search import PolicySearchAgent
    a = PolicySearchAgent.__new__(PolicySearchAgent)
    base, exc, lop = object(), object(), object()
    a.net = a.base_net = base
    a.switch_rules = [(exc, frozenset({1406})), (lop, frozenset({849, 861}))]
    a.stats, a._reset_game_state = {"switched": 0}, lambda: None
    seen = {"current": {"yourIndex": 1, "players": [{"discard": [{"id": 861}]}, {"active": [{"id": 1406}]}]}}
    a._maybe_switch(seen)
    assert a.net is lop  # the opponent (seat 0) showed Froslass; our own Excadrill card is ignored
    a.new_match()
    assert a.net is base
