"""Policy-guided determinized search on top of a pretrained policy/value network.

The network, its observation encoder and its card tracker come from Dipam
Chakraborty's public baseline (MIT; vendored as `dipam_ptcg`, see
scripts/setup_dipam.py). This module is the search driver around it:

  * gating: search only single-pick decisions where the policy is unsure
    (top-1 minus top-2 prior below `gate`), otherwise play the policy argmax;
  * candidates: the top-`k` actions by prior;
  * worlds: `dets` determinizations of the hidden cards per decision, the
    opponent's unknown cards drawn from a deck chosen from a *meta pool* of
    ladder decklists (ptcg/meta) by how well it explains the opponent's
    revealed cards, instead of a fixed guess;
  * allocation: PUCT (prior-weighted UCB, as in AlphaZero) or a uniform grid,
    with common random numbers so candidates are compared on the same worlds;
  * rollouts: `rollout` = "net" (sampled policy), "greedy" (policy argmax),
    "heuristic" (this repo's rule-based scorer, ~50x cheaper) or "none"
    (value head right after the action), stopped after `depth` turn
    boundaries; leaf = the value head;
  * mode="gumbel": noise-free Gumbel root search instead of PUCT. `k` candidates,
    `sims` simulations split by sequential halving over `dets` shared worlds,
    greedy policy continuation to the end of `depth` turns with batched network
    calls, play argmax of log prior + sigma(q) (`c_visit`, `c_scale`).
    value="blind" scores leaves with the value head that sees what the policy
    sees. The default "oracle" head expects privileged inputs that are zero at
    play time. On 5,672 local positions blind predicted the result better: AUC
    0.883 vs 0.873, and 0.724 vs 0.655 in turns 0-3;
  * override rule: deviate from the policy argmax only with >= `min_visits`
    rollouts and a mean advantage of at least `margin`;
  * time manager: per-decision budget from the remaining 600 s game pool;
  * KO guard: if the chosen action is END while an attack is available, simulate
    each attack in `ko_worlds` determinizations and play the first one that
    knocks out the opponent's Active Pokémon in all of them (the network
    sometimes ends the turn with a KO on the table; seen on the ladder).
  * discard guard (`discard_guard`, off by default): when a fixed-size discard cost
    from hand (Ultra Ball) would throw away the only copy in hand of an Evolution
    Pokémon whose line is not in play, swap it for the least valuable other offered
    card. On the ladder the network discarded the deck's only Dragapult ex in hand
    with none in play in 28 of 29 such discards.
  * attack-last guard (`attack_last`, off by default): attacking ends the turn, so when the
    network picks an attack while a Drakloak draw ability or a bench evolution into Drakloak /
    Dragapult ex is still available, take that first and decide again. Top players who won
    with Deck E used the Drakloak ability where we attacked 94 times in 120 games.
"""
import math
import os
import sys
import time

from ..engine import REPO_ROOT, ensure_cg
from ..state import ACTIVE, BENCH, DISCARD, HAND, O_ABILITY, O_ATTACK, O_END, O_EVOLVE, S_CARD, S_MAIN, card_at
from .base import Agent
from .heuristic import C_DISCARD, Ctx, card_value, pick, score_all

LOG_MOVE = 6  # log entry: card moved between areas


def _vendor_dirs():
    env = os.environ.get("PTCG_DIPAM_DIR")
    out = [env] if env else []
    out.append(os.path.join(REPO_ROOT, "data", "vendor", "dipam"))  # local checkout
    out.append(REPO_ROOT)  # inside a submission bundle: dipam_ptcg/ sits next to ptcg/
    return out


DRAKLOAK_IDS = frozenset({120})
DRAGAPULT_LINE_EVOS = frozenset({120, 121})


def _import_dipam():
    ensure_cg()
    try:
        import dipam_ptcg  # noqa: F401
    except ImportError:
        for d in _vendor_dirs():
            if os.path.isdir(os.path.join(d, "dipam_ptcg")):
                sys.path.insert(0, d)
                break
    from dipam_ptcg.rl.search_agent import SearchAgent, search_begin_raw, search_end, search_step_raw
    from dipam_ptcg.tracker import InfoTracker
    import dipam_ptcg
    base = os.path.dirname(os.path.dirname(os.path.abspath(dipam_ptcg.__file__)))
    return SearchAgent, InfoTracker, search_begin_raw, search_step_raw, search_end, base


_NET_CACHE = {}
EXCADRILL_IDS = (82, 527, 1406)  # Excadrill, Excadrill ex, Mega Excadrill ex


def _load_net(SearchAgent, base, new_cards):
    """One shared network per (vendor dir, new_cards) setting."""
    key = (base, new_cards if isinstance(new_cards, str) else bool(new_cards))
    if key not in _NET_CACHE:
        from ..newcards import extend_model, original_limits, widen_unpatched
        with original_limits():
            _NET_CACHE[key] = SearchAgent(os.path.join(base, "model.pt"), os.path.join(base, "deck.csv"),
                                          cfg=None, seed=0, device="cpu", data_dir=base, temp=0.0)
        if isinstance(new_cards, str) and new_cards.endswith(".pt"):  # fine-tuned (scripts/train_bc.py)
            from ..newcards import load_finetuned
            path = new_cards if os.path.isabs(new_cards) else os.path.join(base, new_cards)
            if not os.path.exists(path):
                path = os.path.join(REPO_ROOT, new_cards)
            load_finetuned(_NET_CACHE[key].policy, path)
        elif new_cards in ("alias", "alias_same"):  # new card = its proxy old card (ptcg/newcards.py)
            from ..newcards import alias_model
            alias_model(_NET_CACHE[key].policy, same_name_only=new_cards == "alias_same")
        elif new_cards:  # real features for Playground cards instead of one UNK row (ptcg/newcards.py)
            extend_model(_NET_CACHE[key].policy)
        else:  # same outputs as before; only safe to share a process with a patched model
            widen_unpatched(_NET_CACHE[key].policy)
    return _NET_CACHE[key]


class PolicySearchAgent(Agent):
    name = "ps"

    def __init__(self, deck, seed=None, mode="puct", budget=0.5, k=4, dets=4, gate=1.0, depth=1,
                 rollout="greedy", max_steps=60, c_puct=1.5, margin=0.0, min_visits=2, max_sims=64,
                 guess="meta", time_frac=0.04, reserve=60.0, threads=2, play_temp=0.0, ko_guard=True,
                 ko_worlds=2, discard_guard=False, attack_last=False, new_cards=False, sims=16, c_visit=50.0, c_scale=0.1,
                 value="oracle", switch_net=None, switch_cards=EXCADRILL_IDS, switch_nets=None):
        super().__init__(deck, seed)
        (SearchAgent, self.InfoTracker, self.sbegin, self.sstep, self.send, base) = _import_dipam()
        import torch
        self.torch = torch
        torch.set_num_threads(int(threads))
        self.net = self.base_net = _load_net(SearchAgent, base, new_cards)
        # Specialists: `switch_nets` is a list of [weights, [card ids]]; the first one whose cards the
        # opponent shows takes over for the rest of the match. `switch_net` + `switch_cards`
        # (default: the Excadrill line) is the single-specialist form. None keeps one network.
        rules = [[switch_net, switch_cards]] if switch_net else []
        rules += [list(r) for r in (switch_nets or [])]
        self.switch_rules = [(_load_net(SearchAgent, base, w), frozenset(int(c) for c in cards))
                             for w, cards in rules]
        self.mode = mode
        self.budget = float(budget)
        self.k = int(k)
        self.dets = int(dets)
        self.gate = float(gate)
        self.depth = int(depth)
        self.rollout = rollout
        self.max_steps = int(max_steps)
        self.c_puct = float(c_puct)
        self.margin = float(margin)
        self.min_visits = int(min_visits)
        self.max_sims = int(max_sims)
        self.guess = guess
        self.time_frac = float(time_frac)
        self.reserve = float(reserve)
        self.play_temp = float(play_temp)
        self.ko_guard = bool(ko_guard)
        self.ko_worlds = int(ko_worlds)
        self.discard_guard = bool(discard_guard)
        # True / "both": ability and bench evolution; "ability" or "evolve": only that part
        self.attack_last = ("both" if attack_last is True else attack_last) or None
        self.sims = int(sims)
        self.c_visit = float(c_visit)
        self.c_scale = float(c_scale)
        self.value = value
        self.trace = None  # set to a list to record each Gumbel search (diagnostics)
        self.pool = self._load_pool() if guess == "meta" else None
        self.stats = {"decisions": 0, "searched": 0, "overrides": 0, "sims": 0, "errors": 0, "ko_guard": 0,
                      "discard_guard": 0, "attack_last": 0, "switched": 0}
        self._reset_game_state()

    # ---------------------------------------------------------------- setup
    def _load_pool(self):
        from ..meta import load_guess_pool
        return load_guess_pool()

    def _reset_game_state(self):
        self.tracker = self.InfoTracker(self.deck)
        self.forced_run = 0
        self.round = None

    def new_match(self):
        self._reset_game_state()
        self.net = self.base_net  # the opponent of a new match is unknown again

    def _maybe_switch(self, obs):
        """Hand the match to a specialist once the opponent shows one of its trigger cards."""
        if not self.switch_rules or self.net is not self.base_net:
            return
        cur = obs["current"]
        me = cur.get("yourIndex", 0)
        seen = set()
        for i, p in enumerate(cur.get("players") or []):
            if i != me:
                for zone in ("active", "bench", "discard", "hand"):
                    seen.update(c.get("id") for c in p.get(zone) or [] if c)
        for net, cards in self.switch_rules:
            if cards & seen:
                self.net = net
                self.stats["switched"] += 1
                return

    def _bind_net(self):
        """The cached network object is shared; point its per-agent state at ours."""
        net = self.net
        net.tracker = self.tracker
        net.deck = list(self.deck)
        net.filler = list(self.deck)
        net.rng = self.rng
        if self.pool:
            net.guess_pool = self.pool.decks
            net._guess_basics = self.pool.basics

    # ----------------------------------------------------------------- play
    def act(self, obs):
        action = self._act(obs)
        if self.ko_guard:
            action = self._guard_ko(obs, action)
        if self.discard_guard:
            action = self._guard_discard(obs, action)
        if self.attack_last:
            action = self._guard_attack_last(obs, action)
        return action

    # ------------------------------------------------------ attack-last guard
    def _guard_attack_last(self, obs, action):
        sel = obs["select"]
        if sel.get("type") != S_MAIN or len(action) != 1 or sel["option"][action[0]]["type"] != O_ATTACK:
            return action
        try:
            me = obs["current"]["yourIndex"]
            for i, o in enumerate(sel["option"] if self.attack_last in ("both", "ability") else []):
                if o["type"] == O_ABILITY and o.get("index") is not None:
                    c = card_at(obs, o["area"], o["index"], o.get("playerIndex", me))
                    if c and c["id"] in DRAKLOAK_IDS:
                        self.stats["attack_last"] += 1
                        return [i]
            for i, o in enumerate(sel["option"] if self.attack_last in ("both", "evolve") else []):
                if o["type"] == O_EVOLVE and o.get("inPlayArea") == BENCH and o.get("index") is not None:
                    c = card_at(obs, HAND, o["index"], me)
                    if c and c["id"] in DRAGAPULT_LINE_EVOS:
                        self.stats["attack_last"] += 1
                        return [i]
        except Exception:
            self.stats["errors"] += 1
        return action

    def _act(self, obs):
        cur = obs["current"]
        if cur.get("round") != self.round:  # new game in the BO3: our deck knowledge restarts
            self.round = cur.get("round")
            self.tracker = self.InfoTracker(self.deck)
            self.forced_run = 0
        self._maybe_switch(obs)
        self._bind_net()
        net = self.net
        self.tracker.update(obs)
        sel = obs["select"]
        self.stats["decisions"] += 1
        fa = net._forced(sel)
        if fa is not None:
            self.forced_run += 1
            return fa
        fr, self.forced_run = self.forced_run, 0
        n = len(sel["option"])
        if self.mode == "none" or sel["maxCount"] != 1 or n < 2 or not obs.get("search_begin_input"):
            return net._decompose(obs, self.tracker, fr, sample=self.play_temp > 0, temp=self.play_temp)
        logits, v_root = net._logits(obs, [], False, fr, self.tracker)
        probs = self.torch.softmax(logits, dim=-1)[:n]
        order = sorted(range(n), key=lambda i: -float(probs[i]))
        cands = order[: self.k]
        if len(cands) < 2 or float(probs[cands[0]]) - float(probs[cands[1]]) >= self.gate:
            return [cands[0]]
        budget = self._decision_budget(obs)
        if budget <= 0:
            return [cands[0]]
        try:
            if self.mode == "gumbel":
                logp = self.torch.log_softmax(logits[:n], dim=-1)
                best = self._gumbel(obs, cands, [float(logp[a]) for a in cands])
            else:
                best = self._search(obs, cands, [float(probs[a]) for a in cands], float(v_root), budget)
        except Exception:
            self.stats["errors"] += 1
            best = cands[0]
        finally:
            try:
                self.send()
            except Exception:
                pass
        self.stats["searched"] += 1
        if best != cands[0]:
            self.stats["overrides"] += 1
        return [best]

    # -------------------------------------------------------- discard guard
    def _guard_discard(self, obs, action):
        sel = obs["select"]
        if (sel.get("context") != C_DISCARD or sel.get("type") != S_CARD or not action
                or sel.get("minCount") != sel.get("maxCount")):
            return action
        try:
            ctx = Ctx(obs)
            opts = sel["option"]
            ids = []
            for o in opts:
                if o.get("area") != HAND or o.get("playerIndex", ctx.i) != ctx.i:
                    return action  # only costs paid from our own hand
                c = card_at(obs, HAND, o["index"], ctx.i)
                ids.append(c["id"] if c else None)
            names = [ctx.info(i).name if i is not None and ctx.info(i) else None for i in ids]

            def protected(k):
                info = ctx.info(ids[k]) if ids[k] is not None else None
                return (info is not None and info.is_pokemon and info.stage > 0
                        and info.name not in ctx.my_names and names.count(info.name) == 1)

            bad = [k for k in action if protected(k)]
            if not bad:
                return action
            spare = sorted((k for k in range(len(opts)) if k not in action and not protected(k)),
                           key=lambda k: card_value(ctx, ids[k]) if ids[k] is not None else 0.0)
            out = list(action)
            for k in bad:
                if not spare:
                    break
                out[out.index(k)] = spare.pop(0)
            if out != list(action):
                self.stats["discard_guard"] += 1
            return out
        except Exception:
            self.stats["errors"] += 1
            return action

    # ------------------------------------------------------------- KO guard
    def _guard_ko(self, obs, action):
        sel = obs["select"]
        if (sel.get("type") != S_MAIN or len(action) != 1 or sel["option"][action[0]]["type"] != O_END
                or not obs.get("search_begin_input")):
            return action
        attacks = [i for i, o in enumerate(sel["option"]) if o["type"] == O_ATTACK]
        try:
            for a in attacks:
                if all(self._attack_kos(obs, a) for _ in range(self.ko_worlds)):
                    self.stats["ko_guard"] += 1
                    return [a]
        except Exception:
            self.stats["errors"] += 1
        finally:
            try:
                self.send()
            except Exception:
                pass
        return action

    def _attack_kos(self, obs, attack):
        """True if `attack` knocks out the opponent's Active Pokémon (or wins) in one determinization."""
        cur = obs["current"]
        me = cur["yourIndex"]
        target = cur["players"][1 - me]["active"]
        if not target or not target[0]:
            return False
        serial = target[0]["serial"]
        (det, _guess) = self._world(obs)
        root = self.sbegin(obs, *det)
        st = self.sstep(root["searchId"], [attack])
        sobs = st["observation"]
        if sobs["current"]["result"] != -1:
            return sobs["current"]["result"] == me
        return any(log.get("type") == LOG_MOVE and log.get("serial") == serial and log.get("fromArea") == ACTIVE
                   and log.get("toArea") == DISCARD for log in sobs.get("logs") or [])

    def _decision_budget(self, obs):
        rem = obs.get("remainingOverageTime")
        if rem is None:
            return self.budget
        rem = float(rem)
        if rem <= self.reserve:
            return 0.0
        return min(self.budget, self.time_frac * (rem - self.reserve))

    # --------------------------------------------------------------- search
    def _world(self, obs):
        """One determinization: (search_begin args, guessed opponent deck)."""
        if not self.pool:
            return self.net._determinize(obs)
        net = self.net
        gi = self.pool.match(self.tracker, self.rng)
        orig_match, orig_cfg = net._match_guess, net.cfg

        class _Cfg:
            guess_match = 1
        try:
            net._match_guess = lambda: gi
            net.cfg = _Cfg()
            return net._determinize(obs)
        finally:
            net._match_guess, net.cfg = orig_match, orig_cfg

    def _search(self, obs, cands, priors, v_root, budget):
        me = obs["current"]["yourIndex"]
        root_turn = obs["current"]["turn"]
        deadline = time.perf_counter() + budget
        z = sum(priors) or 1.0
        P = [p / z for p in priors]
        k = len(cands)
        N = [0] * k
        W = [0.0] * k
        worlds = [(self._world(obs), self.rng.randrange(1 << 31)) for _ in range(self.dets)]
        sims = 0
        while sims < self.max_sims:
            if sims >= k and time.perf_counter() >= deadline:
                break
            if self.mode == "uniform" or sims < k:
                j = min(range(k), key=lambda a: (N[a], a))
            else:
                sq = math.sqrt(sims)
                j = max(range(k), key=lambda a: (W[a] / N[a] if N[a] else v_root)
                        + self.c_puct * P[a] * sq / (1 + N[a]))
            (det, guess), wseed = worlds[N[j] % self.dets]
            v = self._simulate(obs, det, guess, cands[j], me, root_turn, wseed)
            N[j] += 1
            W[j] += v
            sims += 1
        self.stats["sims"] += sims
        mean = [W[a] / N[a] if N[a] else -2.0 for a in range(k)]
        if self.mode == "puct":
            best = max(range(k), key=lambda a: (N[a], mean[a]))
        else:
            best = max(range(k), key=lambda a: (mean[a], P[a]))
        if best != 0 and (N[best] < self.min_visits or not N[0] or mean[best] < mean[0] + self.margin):
            best = 0
        return cands[best]

    # ------------------------------------------------------- Gumbel root search
    def _gumbel(self, obs, cands, logp):
        """Root search over sampled worlds with sequential halving (Gumbel AlphaZero, noise-free).

        Every candidate is scored in the same worlds (common random numbers). Each simulation plays
        the candidate, continues with the policy argmax to the end of `depth` turns, and scores the
        leaf with the value head (`value`: "blind" = the head that sees what the policy sees,
        "oracle" = the default forward_eval head). Halving rounds keep the half with the best
        logp + sigma(q), sigma(q) = (c_visit + max N) * c_scale * (q + 1) / 2, so the prior wins
        unless the value evidence is clear; the survivor is played.
        """
        me = obs["current"]["yourIndex"]
        root_turn = obs["current"]["turn"]
        k = len(cands)
        worlds = [self._world(obs) for _ in range(max(1, self.dets))]
        N = [0] * k
        W = [0.0] * k
        alive = list(range(k))
        rounds = max(1, math.ceil(math.log2(k)))
        sims = 0

        def score(a, maxn):
            q = W[a] / N[a] if N[a] else 0.0
            return logp[a] + (self.c_visit + maxn) * self.c_scale * (q + 1.0) / 2.0

        while True:
            per = max(1, self.sims // (rounds * len(alive)))
            jobs = []
            for a in alive:
                for i in range(per):
                    det, guess = worlds[(N[a] + i) % len(worlds)]
                    jobs.append((a, det, guess))
            vals = self._simulate_batch(obs, [(det, guess, cands[a]) for a, det, guess in jobs], me, root_turn)
            for (a, _, _), v in zip(jobs, vals):
                N[a] += 1
                W[a] += v
            sims += len(jobs)
            maxn = max(N)
            alive = sorted(alive, key=lambda a: (-score(a, maxn), a))[: len(alive) // 2 or 1]
            if len(alive) == 1:
                break
        best = alive[0]
        if self.trace is not None:
            self.trace.append({"logp": logp, "n": N, "q": [W[a] / N[a] if N[a] else None for a in range(k)],
                               "best": best})
        self.stats["sims"] += sims
        return cands[best]

    def _batch_eval(self, items):
        """One forward pass for [(obs, picked, stop_ok, tracker)]: (logits [B, A], values [B])."""
        from dipam_ptcg.rl.buffers import OBS_SIZE
        from dipam_ptcg.rl.encoder import encode
        import numpy as np
        torch = self.torch
        rows = np.zeros((len(items), OBS_SIZE), dtype=np.float32)
        for r, (o, picked, stop_ok, tr) in zip(rows, items):
            encode(r, o, picked, stop_ok, 0, tracker=tr)
        pol = self.net.policy
        with torch.no_grad():
            x = torch.from_numpy(rows)
            if self.value == "blind":
                c = pol._core(x)
                logits = c["logits"]
                v = pol.value_mlp(torch.cat([c["r"], c["g"]], dim=-1))
            else:
                logits, v = pol.forward_eval(x)
        self.net.evals += 1
        return logits, v.reshape(-1)

    def _simulate_batch(self, obs, jobs, me, root_turn):
        """Values (our perspective) of [(det, guess, action)], stepped in lockstep with batched net calls."""
        from dipam_ptcg.rl.buffers import STOP
        net = self.net
        stop_turn = root_turn + self.depth - 1
        out = [None] * len(jobs)
        live = []  # [job index, sim state, trackers]
        for j, (det, guess, action) in enumerate(jobs):
            try:
                st = self.sstep(self.sbegin(obs, *det)["searchId"], [action])
            except RuntimeError:
                out[j] = -1.0
                continue
            live.append([j, st, net._sim_trackers(me, guess)])
        steps = 0
        while live:
            leaves, movers = [], []
            for job in live:
                cur = job[1]["observation"]["current"]
                if cur["result"] != -1:
                    out[job[0]] = 0.0 if cur["result"] == 2 else (1.0 if cur["result"] == me else -1.0)
                elif cur["turn"] > stop_turn or self.rollout == "none" or steps >= self.max_steps:
                    leaves.append(job)
                else:
                    movers.append(job)
            if leaves:
                items = []
                for job in leaves:
                    sobs = job[1]["observation"]
                    tr = job[2][sobs["current"]["yourIndex"]]
                    tr.update(sobs)
                    items.append((sobs, [], False, tr))
                _, v = self._batch_eval(items)
                for job, vj in zip(leaves, v.tolist()):
                    seat = job[1]["observation"]["current"]["yourIndex"]
                    out[job[0]] = vj if seat == me else -vj
            single, nxt = [], []
            for job in movers:
                sobs = job[1]["observation"]
                sel = sobs["select"]
                tr = job[2][sobs["current"]["yourIndex"]]
                tr.update(sobs)
                fa = net._forced(sel)
                if fa is not None:
                    job.append(fa)
                elif sel["maxCount"] == 1:
                    single.append(job)
                    continue
                else:
                    job.append(net._decompose(sobs, tr, 0, sample=False, temp=0.0))
                nxt.append(job)
            if single:
                items = []
                for job in single:
                    sobs = job[1]["observation"]
                    sel = sobs["select"]
                    stop_ok = sel["minCount"] == 0
                    items.append((sobs, [], stop_ok, job[2][sobs["current"]["yourIndex"]]))
                logits, _ = self._batch_eval(items)
                for r, (job, (sobs, _, stop_ok, _)) in enumerate(zip(single, items)):
                    n = len(sobs["select"]["option"])
                    a = int(logits[r].argmax())
                    if a == STOP and stop_ok:
                        job.append([])
                    else:
                        job.append([a if a < n else 0])
                    nxt.append(job)
            live = []
            for job in nxt:
                ans = job.pop()
                try:
                    job[1] = self.sstep(job[1]["searchId"], ans)
                except RuntimeError:
                    out[job[0]] = 0.0
                    continue
                live.append(job)
            steps += 1
        return out

    def _simulate(self, obs, det, guess, action, me, root_turn, wseed):
        net = self.net
        root = self.sbegin(obs, *det)
        try:
            st = self.sstep(root["searchId"], [action])
        except RuntimeError:
            return -1.0
        self.torch.manual_seed(wseed)
        trs = net._sim_trackers(me, guess)
        sobs = st["observation"]
        stop_turn = root_turn + self.depth - 1
        for _ in range(self.max_steps if self.rollout != "none" else 0):
            cur = sobs["current"]
            if cur["result"] != -1:
                break
            if cur["turn"] > stop_turn:
                break
            seat = cur["yourIndex"]
            sel = sobs["select"]
            if self.rollout == "heuristic":
                ans = pick(sel, score_all(sobs))
            else:
                trs[seat].update(sobs)
                fa = net._forced(sel)
                ans = fa if fa is not None else net._decompose(
                    sobs, trs[seat], 0, sample=self.rollout == "net", temp=1.0 if self.rollout == "net" else 0.0)
            try:
                st = self.sstep(st["searchId"], ans)
            except RuntimeError:
                return 0.0
            sobs = st["observation"]
        cur = sobs["current"]
        if cur["result"] != -1:
            return 0.0 if cur["result"] == 2 else (1.0 if cur["result"] == me else -1.0)
        seat = cur["yourIndex"]
        trs[seat].update(sobs)
        _, v = net._logits(sobs, [], False, 0, trs[seat])
        return float(v) if seat == me else -float(v)


def register():
    from . import REGISTRY
    REGISTRY["ps"] = PolicySearchAgent


register()
