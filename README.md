# Pokémon TCG AI Battle Challenge (Kaggle Playground) — agent, harness and meta analysis

An entry for Kaggle's [The Pokémon Company — PTCG AI Battle Challenge (Playground)](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground),
a simulation competition: agents play best-of-three matches of the Pokémon Trading Card Game
against each other on a ladder (Gaussian skill rating, final Bradley-Terry tournament).

**Links:** [GitHub repository](https://github.com/Makkkelyie/pokemon-tcg-ai) · [Kaggle notebook with the same code](https://www.kaggle.com/code/kellydannimao/ptcg-local-harness-meta-analysis-and-search) (published on Kaggle, as competition rule 3.6b requires for publicly shared code)

The project follows one rule throughout: **measure every change locally, with confidence
intervals, before trusting it.** That rule is what turned up the two main findings below.
First, deck choice moved local win rate far more than any search I added. Second, determinized
search on top of a strong policy network did not measurably beat the policy at the compute
budgets I tried.

> Card names, deck lists and engine files are deliberately absent from this repository. The
> competition rules (2.4, 3.6b) restrict the competition data to competition use and forbid
> publicly sharing "Pokémon Elements" (card data, deck recipes, simulator program). Decks are
> referred to by an 8-character hash of their sorted card-id list.

## What is in here

| Path | What |
|---|---|
| `ptcg/match.py` | Local best-of-N runner that mirrors the official `cabt` interpreter (seat rules, reverse start in game 2, error/timeout = match loss, per-game 600 s pool), multiprocessing, Wilson 95% intervals |
| `ptcg/agents/base.py` | Random and "first option" baselines |
| `ptcg/agents/heuristic.py` | Rule-based agent: scores every legal option (KO checks, energy needs, evolution, bench, retreat), then picks between `minCount` and `maxCount` of them |
| `ptcg/belief.py`, `ptcg/agents/search.py`, `ptcg/evaluate.py` | My first search agent: determinized flat Monte-Carlo with UCB1 over candidates, heuristic rollouts and a hand-written evaluation function, using the engine's forward model (`search_begin` / `search_step`) |
| `ptcg/agents/policy_search.py` | Search driver around a pretrained policy/value network (see Credits): gating on policy uncertainty, top-k candidates, PUCT, uniform or Gumbel root search (sequential halving over shared sampled worlds, batched network calls, blind value head at the leaves), rollout variants, an override margin rule, a time manager, and per-game tracker resets |
| `ptcg/meta.py` | Opponent-deck prior for determinization: ladder decklists weighted by usage, filtered by how many of the opponent's revealed cards each list contains |
| `scripts/meta_analysis.py` | Streams a day of Kaggle's ladder replays (1,665 matches, 21 GB unzipped) straight out of the zip and fits Bradley-Terry models |
| `ptcg/external_worker.py`, `ptcg/agents/external.py` | Runs any public Kaggle agent folder in its own process, loaded exactly the way `kaggle_environments` loads it, so it can be used as a local opponent |
| `scripts/our_ladder.py`, `scripts/deck_gauntlet.py` | Our ladder results by opponent archetype, the real opponent field, and candidate decks tested against it |
| `ptcg/seeding.py`, `native/seedrng.c`, `scripts/ab_test.py` | Reproducible local games: the engine draws all randomness from `std::random_device`, so a small macOS library loaded into the match workers swaps in seeded streams (one for the game, one for agents' searches). Matches run in seat-swapped pairs on shared deals, and `ab_test.py` compares a candidate with the baseline on the same deals and stops at a sequential test (SPRT) |
| `scripts/build_submission.py`, `submission/main.py` | Builds `submission.tar.gz` (main.py + deck.csv at top level) |
| `tests/` | 26 pytest tests: action legality for every agent, determinizations accepted by the engine, the tarball loading under Kaggle's `exec` loader, and a parity run in the official `kaggle_environments` `cabt` env |

## Setup

```bash
/opt/homebrew/bin/python3.13 -m venv .venv          # the env needs Python >= 3.11
.venv/bin/pip install numpy pytest torch requests jsonschema
.venv/bin/pip install --no-deps kaggle-environments==1.33.0   # only for the parity test
kaggle competitions download -c the-pokemon-company-ptcg-ai-battle-challenge-playground -p data/raw
(cd data/raw && unzip -q *.zip)
# optional: public baseline network, used by the `ps` agent
kaggle datasets download cristobaltudela/ptcg-playground-public-baseline -p data/external/bots/dipam_port --unzip
python scripts/setup_dipam.py
.venv/bin/python -m pytest
```

```bash
python scripts/run_match.py heuristic random -n 200                        # N BO3 matches, win rate + 95% CI
python scripts/run_match.py ps ext --a-kw mode=none --b-kw path=<agent dir> --deck-a decks/<deck>.csv
python scripts/meta_analysis.py data/external/episodes/*.zip                 # ladder meta tables
python scripts/ab_test.py --cand-kw '{"new_cards": "<weights>.pt"}' --field 1652a67e=.3,dcf787a1=.12 --dir data/derived/field_1206  # paired A/B + SPRT
python scripts/build_submission.py --deck decks/<deck>.csv --config '{"agent": "ps", "mode": "none"}' --name sub
```

## What the environment looks like

* An agent is a function `agent(obs) -> list[int]` of option indices. It must return its
  60-card deck when `obs["select"] is None`. The engine only ever offers legal options, so a
  "move" is choosing among them, sometimes several at once.
* The SDK exposes a **forward model**: from any observation you can start a simulation with
  your own guess of every hidden card, then step it. That makes determinized search possible.
* On the ladder each player has a 600 s thinking pool. **In the replays the pool resets at the
  start of every game** (2,406 of 2,406 games 2/3 started full). `kaggle-environments` 1.33.0
  on PyPI keeps one pool per match, and the runner supports both.
* `main.py` is `exec()`ed without `__file__`, and the *last callable* defined is taken as the
  agent. An illegal action or an exception loses the whole match. The tests check both.

## Results

All numbers come from `results/*.log`, regenerated by the commands above. Each line is a set of
independent best-of-three matches with seats alternated. **Match score** counts a won match as
1, a draw as ½ and a loss as 0; the brackets are Wilson 95% intervals. The engine's shuffles
cannot be seeded, so runs cannot be paired.

### 1. Baselines (both sides use the competition's sample deck)

| Agent A | Agent B | Matches | Match score [95% CI] | Game win rate |
|---|---|---:|---|---|
| heuristic | random | 200 | 0.985 [0.957, 0.995] | 0.925 |
| MC search (0.1 s/decision) | heuristic | 120 | 0.583 [0.494, 0.668] | 0.555 |

### 2. Against the strongest public bot

The best public agent on the ladder is a transformer policy trained with RL (Credits). With the
seat bug fix, it is referred to below as **public policy**. Same deck on both sides (the bot's own
"baseline deck"):

| Agent A | Agent B | Matches | Match score [95% CI] | Game win rate |
|---|---|---:|---|---|
| heuristic (sample deck) | public policy | 12 | 0.000 [0.000, 0.243] | 0.040 |
| MC search (0.1 s/decision) | public policy | 40 | 0.025 [0.004, 0.129] | 0.160 |

My hand-written heuristic and evaluation function are far behind a learned policy. Because of
this I switched to search *on top of* that policy.

### 3. Does search help a strong policy? (A = `ps` agent with the same network; baseline deck, 100 matches each)

| Search configuration | Match score [95% CI] | Game win rate | ms / decision |
|---|---|---|---:|
| none: policy argmax (sanity check, should be ≈ 0.5) | 0.550 [0.452, 0.644] | 0.533 | 14 |
| PUCT, 4 candidates × 4 worlds, greedy policy rollouts to end of turn, 0.3 s | 0.490 [0.394, 0.587] | 0.492 | 508 |
| uniform + margin 0.05 / ≥3 visits, same rollouts, 0.3 s | 0.480 [0.385, 0.577] | 0.490 | 497 |
| uniform, no rollout (value head after the action), 8 worlds, 0.15 s | 0.570 [0.472, 0.663] | 0.532 | 136 |

None of the four configurations is distinguishable from the policy it searches over. Rollouts
through the network cost ~5 ms per forward pass, so a 0.3 s budget allows only ~15 short
rollouts spread over 4 candidates and 4 hidden-card worlds. Their noise swamps the small
differences between the moves a well-trained policy is torn between. The PUCT version also
almost never overrides the prior (2 overrides in 159 searched decisions in one traced match). The
honest conclusion at this budget is that the search is not worth its cost, so the submission
plays the policy.

### 4. Deck choice (A = public policy network piloting each deck; B = public policy with the baseline deck; 100 matches each)

| Deck (hash) | Ladder share | Pilot-adjusted deck effect (Elo ± se) | Match score [95% CI] |
|---|---:|---:|---|
| Deck A (`fcc26c27` family) | 22.4% | −58 ± 41 | **0.880** [0.802, 0.930] |
| Deck B (`38a4f4b5`) | 19.7% | +18 ± 49 | **0.790** [0.700, 0.858] |
| baseline deck (the bot's own) | 7.7% | −134 ± 54 | 0.550 [0.452, 0.644] |
| Deck C (`0cfe5f2b`) | 11.3% | +61 ± 52 | 0.470 [0.375, 0.567] |
| Deck C' (`ba2c3f50`) | (same archetype) | | 0.440 [0.347, 0.538] |
| Deck D (`b246db99`) | 3.1% | +132 ± 57 | 0.090 [0.048, 0.162] |

A single opponent can hide rock-paper-scissors effects, so the two best decks also played a
five-opponent gauntlet: the same network piloting three ladder decks, plus two public
rule-based bots. 60 matches per cell:

| A \ opponent | Deck A | Deck B | Deck C' | rules bot 1 | rules bot 2 |
|---|---|---|---|---|---|
| Deck A | 0.53 [0.41, 0.65] | 0.37 [0.26, 0.49] | 0.60 [0.47, 0.71] | 1.00 [0.94, 1.00] | 1.00 [0.94, 1.00] |
| Deck B | 0.63 [0.51, 0.74] | 0.50 [0.38, 0.62] | 0.22 [0.13, 0.34] | 0.98 [0.91, 1.00] | 0.93 [0.84, 0.97] |

The matchups form a cycle: A beats C and the baseline deck, B beats A, C beats B. Weighted by
ladder share over the testable archetypes (A 22%, B 20%, C 11%, baseline 8%), both decks come
out at ≈ 0.535. The local test cannot separate them. The replay model prefers B by about 76 Elo,
with wide intervals. Kaggle keeps two active submissions per team, so I built one per deck.

### 5. Ladder meta (one day of replays, 2026-10-19, 1,665 BO3 matches between top-rated agents)

* **Agent strength:** Bradley-Terry (MM algorithm) over (team, deck) agents.
* **Deck strength separated from pilot skill:** a ridge-penalized logistic Bradley-Terry
  model, `logit P(i beats j) = (team_i + deck_i) − (team_j + deck_j)`, fitted by Newton's
  method. Standard errors come from the inverse penalized Hessian. Teams that play several
  decks identify the deck effects. Without this split, a deck played by one strong team simply
  inherits that team's rating.
* **First player** wins 56.9% of games [55.3%, 58.4%], and agents choose to go first in 98.7% of
  decisions.
* **Thinking time:** median pool use is 17 s per match (p90 69 s). Almost nobody searches deeply.

### 6. The meta moved (ladder replays 2026-10-28/29, 3,317 BO3 matches; re-run of sections 4–5)

Ten days after submission both decks had become the two weakest archetypes on the ladder
(pilot-adjusted deck effect −134 and −157 Elo), and the score drifted down with them. The
decks now on top mostly contain cards outside the network's vocabulary (6–21 cards map to the
UNK embedding), so the network cannot pilot them. I re-ran the deck test with
`scripts/deck_gauntlet.py`: each fully known candidate, piloted by the network with the KO guard,
against the four testable meta decks (Deck E 34% share, F 10%, G 8%, H 5%), 24 matches per pairing.

| Candidate | vs E | vs F | vs G | vs H | Share-weighted |
|---|---|---|---|---|---|
| Deck I (`5b3c6b0f`) | 0.58 | 0.71 | 0.96 | 0.96 | **0.69** |
| Deck E (`1652a67e`) | 0.50 | 0.67 | 0.67 | 0.79 | 0.58 |
| Deck F (`dc058243`) | 0.63 | 0.58 | 0.38 | 0.54 | 0.58 |
| Deck A (submitted) | 0.17 | 0.46 | 0.00 | 0.04 | 0.19 |
| Deck B (submitted) | 0.25 | 0.29 | 0.69 | 0.08 | 0.30 |

Every pairing has an interval of about ±0.2, but the gap between the new and old decks is far
larger than that. The two untestable top decks are left out, because a field piloted by a
network that doesn't know their cards loses to everything (1.00 for every candidate). The new
submissions are Deck I and Deck F. Deck F ties Deck E locally, and I chose it because its
pilot-adjusted ladder effect is higher (+75 vs +13 Elo).

**The ladder disagreed.** After about 190 episodes each, the new decks settled at 865 and 911, well
below the old decks' 1018 and 1054. Against opponents rated 900+ they won only 30–40%. The
gauntlet was misleading for two reasons. First, both sides were piloted by the same network, while
real ladder pilots play these decks differently. Second, the strongest meta decks could not be
tested at all. A deck model fitted to other teams' results does not predict how *this* network
does with a deck. The only reliable test was the ladder itself, so I resubmitted the old pair.

### 7. Testing against the opponents we actually meet (2026-11-09)

The section 6 field was wrong in a specific way: it came from deck shares among *top* agents.
At our rating (≈ 1050) 44% of opponents play Alakazam/Kadabra and 12% play Thwackey, mostly
the same public network, and neither archetype was in it. `scripts/our_ladder.py` pulls our own
episodes (731 matches since 11-05), tabulates results by opponent archetype and writes the most
common list of each opponent archetype as the new field: Deck J 44%, E 15%, B 12%, K 9%, F 5%, G 4%.

**Calibration first.** Against this field, the local match score of each submitted deck lands close
to its real ladder result in the same matchup:

| Deck \ opponent | J | E | B | K | F | G |
|---|---|---|---|---|---|---|
| Deck A, local / ladder | 0.58 / 0.55 | 0.12 / 0.26 | 0.29 / 0.36 | 0.62 / 0.55 | 0.33 / 0.43 | 0.00 / 0.00 |
| Deck B, local / ladder | 0.67 / 0.66 | 0.29 / 0.34 | 0.58 / 0.49 | 0.42 / 0.55 | 0.25 / 0.19 | 0.50 / 0.44 |

The local test also explains why Deck I stalled at 865. At 850–920 a third of its opponents
played one public list (Deck L). Deck I scored 0.21 against it locally and 0.28 on the ladder,
so it never got through that band. Decks A and B beat Deck L (0.96 / 0.75 locally, 0.82 / 0.83 on the ladder).

| Candidate | share-weighted vs the 1050 field | vs Deck L (the band below) |
|---|---|---|
| Deck E (`1652a67e`) | **0.71** (0.69 on a re-run with a new seed) | 0.63 |
| Deck I (`5b3c6b0f`) | 0.78 | 0.21 |
| Deck B (submitted) | 0.54 (0.45 on the re-run) | 0.75 |
| Deck A (submitted) | 0.43 | 0.96 |

Deck E is the only candidate that is strong both at our rating and in the band below it. It is
submitted in **one** slot. Deck B stays active, so the team score can't fall below it.

A search with five times the earlier budget (1.5 s, greedy rollouts to the end of the turn, Deck B
mirror, 40 matches) again tied the policy: 0.53 [0.37, 0.67].

### 8. Root search again, on paired and reproducible games (2026-12-07/08)

Section 3 could not separate search from the policy because its intervals were ±10 points. With
seeded, paired games (`scripts/ab_test.py`) I tried again with a Gumbel root search: sequential
halving over 4 candidates and 4 shared sampled worlds, 16 simulations, leaves scored by the blind
value head. On 5,672 local positions that head predicted the game result better than the oracle head
the old search used (AUC 0.883 vs 0.873; 0.724 vs 0.655 in turns 0–3). Opponents are weighted by
their share of our ladder field. Each test plays 600 (opponent, deal, seat) slots.

| Setting | Deals | Search | Policy | Difference [95% CI] |
|---|---|---|---:|---|
| c_scale 1.0 | seed 2 | 0.665 | 0.633 | +0.032 [−0.008, +0.072] |
| c_scale 3.0 | seed 2 | 0.670 | 0.633 | +0.037 [−0.007, +0.081] |
| c_scale 3.0 | seed 3 (420 slots, stopped) | 0.619 | 0.614 | +0.005 [−0.050, +0.060] |

The gain on the first deals did not repeat on new deals, so search stays off. The policy is very sure
of itself (top move above 0.9 in 59% of decisions) and the value head rarely separates its top two
moves (median gap 0).

Both seed-2 runs scored best in the Dragapult mirror (0.544 and 0.566 vs 0.500, 226 slots), so on
2026-12-14 I re-ran the search on the mirror alone with new deals (seed 4, 300 slots each, c_scale 3.0):
16 simulations 0.497 vs 0.500 (−0.003 [−0.070, +0.064]); 32 simulations 0.533 vs 0.500
(+0.033 [−0.036, +0.103]). Neither is a proven gain, so search stays off in the mirror too.

I also tried the public new-card rows of busyaprime's v3 agent (text-predicted card, attack and skill
rows; every other weight is identical to ours). Excadrill piloted by that network still lost 40 of 40
matches to Deck E locally, and it matched strong players' moves against Excadrill slightly less often
than our network (0.461 vs 0.466; our own trained rows: 0.482). It does not make the local Excadrill
opponent realistic, so the Excadrill matchup still has to be judged from ladder replays.

### 9. A realistic local Excadrill opponent (2026-12-08)

Every local test above scored Deck E's worst ladder matchup at 1.00, because our own network
pilots the opposing Excadrill deck and does not know how to play it. I trained a specialist
pilot by imitation: 283,059 decisions of the Excadrill seat in matches it won (1,896 export
episodes, `scripts/build_bc_data.py --seat-deck-has 1406`), starting from the trained new-card rows,
all weights, KL 0.1, 2 epochs (`scripts/train_bc.py --init ... --winners-only`). The 111 ladder
replays in which an Excadrill pilot played us were held out.

| Excadrill pilot | Agreement with real pilots (111 held-out games) | Deck E match score, 40 local BO3 |
|---|---:|---|
| our network | 0.410 | 1.000 |
| our network + trained new-card rows | 0.492 | |
| busyaprime's v3 new-card rows | | 1.000 |
| **Excadrill specialist** (`exc_pilot_e2.pt`) | **0.690** | **0.225** [0.123, 0.375] |
| real ladder pilots | | about 0.02-0.05 |

The specialist is still weaker than the ladder's pilots, but for the first time the Excadrill
matchup can be measured locally (`scripts/exc_pilot_check.py`).

**Fixes tried against the specialist** (same seeds, `results/fix_vs_excpilot.log`):

| Our side | Match score vs Excadrill specialist |
|---|---|
| Deck E, plain network (baseline) | 0.225 [0.123, 0.375], n 40 |
| Deck E + Gumbel root search | 0.125 [0.055, 0.261], n 40 |
| Deck E + trained new-card rows (`bc_rows_e1`) | 0.075 [0.026, 0.199], n 40 |

Neither change helps; if anything both hurt. A deck switch looked attractive locally (four field
decks scored 0.50-0.55 in 20-match screens), but the local deck ranking disagrees with the ladder:
`dc058243` scored 0.10 locally yet wins 207 of 332 ladder matches against Excadrill decks, because
locally every non-Excadrill deck is piloted by our general network. The specialist is a fair
opponent; our network is not a fair pilot for other decks, so this screen does not choose decks.

**A specialist pilot for our side** (2026-12-09). The same imitation recipe on the seats playing the
`dc058243` family (card 410; 1,921 export episodes, 509k decisions, winners only, from
`bc_rows_e1.pt`) gives `dc_pilot_e2.pt`: validation agreement 0.773 vs 0.671 for the start point.

| Matchup (40 local BO3, seed 11) | Match score |
|---|---|
| dc058243 + specialist vs Excadrill specialist | **0.925** [0.801, 0.974] |
| dc058243 + our network vs Excadrill specialist | 0.100 [0.040, 0.231] |
| Deck E + dc058243 specialist vs Excadrill specialist | 0.500 [0.352, 0.648] |
| dc058243 + specialist vs Deck E (our network) | 0.300 [0.181, 0.454] |
| dc058243 + specialist vs dc058243 (our network) | 0.450 [0.307, 0.602] |
| dc058243 + specialist vs 7b85ac47 / 5b3c6b0f / ddd8e246 / a83311a9 | 0.975 / 0.200 / 0.500 / 0.400 |

The specialist fixes the Excadrill matchup locally but is not better than our network elsewhere.

**Switching on sight** (`PolicySearchAgent(switch_net=..., switch_cards=EXCADRILL_IDS)`): Deck E plays
with our network until the opponent shows an Excadrill card, then with the specialist for the rest
of the match. Against any other deck the play is unchanged (identical results on the same seeds).

| Deck E vs Excadrill specialist (40 local BO3) | seed 11 | seed 23 |
|---|---|---|
| our network all match | 0.225 | 0.125 |
| **switch to `dc_pilot_e2.pt` on an Excadrill card** | **0.650** [0.495, 0.779] | **0.588** [0.434, 0.726] |

The built bundle (`build/sub_1652a67e_excswitch`, run as an external agent) scored 0.667 in 12
matches with no errors.

**Ladder check and more specialists** (2026-12-10 to 12-13). On the ladder the switching submission
won 12 of 71 matches against Excadrill (plain Deck E: about 0.03), but both of our submissions then
fell to about 1000 as they met more Excadrill. Two other matchups looked weak over two days
(Lopunny/Froslass 9/21, Lucario/Hariyama 4/14), but over a longer window they are close to even
(25/46 and 17/36). A Lopunny/Froslass pilot trained the same way (agreement 0.753 vs 0.686) agrees:
plain Deck E scores 0.500 against it, and neither a Dragapult-family generalist (0.475) nor a
specialist trained only on games against Lopunny (`build_bc_data.py --opp-deck-has`, 0.425) helps.

The remaining weakness is Excadrill, so I trained a narrower specialist: Dragapult-family seats
(card 119) in games against an Excadrill deck only, winners only, from `dc_pilot_e2.pt`
(1,089 episodes, 251k decisions, `dvexc_spec_e2.pt`).

| Deck E switch target vs Excadrill specialist (40 BO3 per seed) | 11 | 23 | 37 | 41 | mean |
|---|---|---|---|---|---|
| `dc_pilot_e2.pt` (submitted 59595097) | 0.650 | 0.588 | 0.500 | 0.475 | 0.553 |
| `dvexc_spec_e2.pt` | 0.700 | 0.650 | 0.625 | 0.525 | **0.625** |

Better on every seed. The agent now also accepts several specialists
(`switch_nets=[[weights, [card ids]], ...]`); none besides Excadrill earned a place.

The Dragapult mirror is the most common ladder matchup (a quarter of opponents, about 0.5). A mirror
specialist trained the same way (Dragapult-family seats against Dragapult, 1,117 episodes,
`dvmir_spec_e2.pt`, agreement 0.753 vs 0.740) does not help: switched in when the opponent shows a
Dreepy line card, it scores 0.500 against plain Deck E (0.600 / 0.500 / 0.400 / 0.500 over the four
seeds; plain vs itself is 0.500) and 0.525 against Deck E piloted by `dc_pilot_e2.pt` (plain 0.519).
Winners and losers in the mirror play the same cards, so imitation has little to separate them by.

All specialists above were trained on exports from Oct 19 – Nov 8. The Dec 12–14 exports (5,017 top-agent
matches) hold only 82 Dragapult-vs-Excadrill matches; fine-tuning `dvexc_spec_e2.pt` on them scored
0.550 / 0.575 / 0.475 / 0.550 (mean 0.538, below 0.625), so it is dropped. The same exports rate
Dragapult/Blaziken highest among the common archetypes (pilot-adjusted deck effect +100 ± 40 Elo vs
+5 ± 39 for Dragapult/Drakloak, Deck E's family); its lists beat Excadrill 14/25 (`dc058243`) and 19/26
(`85438ea4`) against Deck E's 5/14.

Self-play (`scripts/selfplay.py`): plain Deck E plays 8,000 Bo3 matches against a field weighted by
ladder share (Excadrill left out, since the specialist covers it), sampling its own moves at a set
temperature; only its winning games are kept and trained on with KL 0.1 to the base network. Round 1
(temperature 1.0, 54% raw win rate) gave `sp1_e2.pt`, which scored 0.504 vs 0.558 for the base in a
paired test (224 slots, rejected): the kept wins are full of random moves that happened not to lose.
Round 2 (temperature 0.3) gave `sp2_e2.pt`: 0.589 vs 0.585 over 728 paired slots (diff +0.004, CI
[-0.033, +0.041], rejected). Filtering its own wins teaches the network nothing it could not already
play, so self-play without search targets is dropped.

Search within the time limit: each player gets a 600 s pool per game, and the ladder agent uses about
7 s over ~100 decisions. `scripts/search_speed.py` times Gumbel root search locally: 16 / 32 / 64 / 128
simulations per move cost 21 / 47 / 90 / 262 s per game, so 64 fits even on a 3x slower server. In a
paired test against the plain agent on a ladder-weighted field (no Excadrill), 64-simulation search
scored 0.544 vs 0.575 over 252 slots (diff -0.032, CI [-0.082, +0.019], rejected). Only 17% of slots
differ at all: with a blind value estimate and guessed hidden cards, search mostly agrees with the
network and is not better when it disagrees. Making search pay would need a trained value network.
With `guess="meta"` (hidden cards guessed from the ladder's common lists) the same search scored
0.592 vs 0.572 and 0.575 vs 0.565 in two 600-slot runs (pooled +0.015, CI about [-0.011, +0.041]):
not significant, and not worth the time-out risk and the restart at 600.

Attack-last rule (`attack_last`, off by default): comparing our choices with 120 top-agent wins that
used Deck E, the clearest gap was attacking (which ends the turn) while Drakloak's draw ability or a
bench evolution was still available. Forcing those first scored 0.506 vs 0.571 with both parts (168
slots), 0.598 vs 0.592 with the ability only (336 slots, only 6% of slots differ) and 0.585 vs 0.576
with bench evolution only (644 slots); all rejected. Our agent rarely reaches those positions in its
own games, so the gap seen in top players' positions does not cost it matches.

### Leaderboard

| Submission | Local evidence | Leaderboard score |
|---|---|---|
| public-policy pilot, Deck A | sections 4 and 5 | 970.7 (provisional) |
| public-policy pilot, Deck B | sections 4 and 5 | 911.2 (provisional) |
| + KO guard, Deck A / Deck B | KO-guard replay study | 1022.0 / 1058.5 (2026-10-30) |
| + KO guard, Deck I / Deck F | section 6 | 865.2 / 910.7 (≈190 episodes each, 2026-10-31) |
| + KO guard, Deck A / Deck B, resubmitted | ladder result above | 1037.2 / 1041.2 (2026-11-09) |
| + KO guard, Deck E (one slot, with Deck B) | section 7 | 1104.2, rank 50/795 (2026-11-22) |
| + KO guard, Dragapult/Blaziken `85438ea4` (replaces Deck B) | Excadrill/Genesect is 19% of the field at 1050+ and Deck E wins 4/81 there; real pilots of this list win 0.84 vs it | 1031.7 (2026-11-29); still 2/37 vs Excadrill, so the deck swap didn't help: our pilot is the problem |
| + KO guard + imitation-trained new-card rows, Deck E (`bc_rows_e1.pt`; Kaggle deactivated the oldest active submission, Deck E itself, not `85438ea4`) | Playground cards had one shared UNK vector; 1 epoch of behaviour cloning on top-agent replays trains only their rows (old cards bit-identical). Held-out move accuracy 0.604→0.632 (new cards 0.509→0.556); agreement with strong players vs Excadrill 0.466→0.482 | 59233372: 1037.2 on 2026-12-06, 1018.2 on 2026-12-07; 1/61 vs Excadrill; plays the same as Deck E in 335 of 336 paired local slots, so no gain |
| Deck E resubmitted unchanged (Nov 9 bundle) | the Dec 1 submission had switched Deck E off; a new submission deactivates the oldest active one (`85438ea4`) | 59506865: 997.4 on 2026-12-08, 1024.5 on 2026-12-09, 1019.6 on 2026-12-13 (then deactivated) |
| Deck E + switch to the `dc058243`-family specialist once the opponent shows Excadrill (`dc_pilot_e2.pt`; replaces 59233372) | section 9: 0.650 / 0.588 vs the local Excadrill specialist (plain Deck E 0.225 / 0.125), unchanged elsewhere | 59595097: 1068.3 on 2026-12-10, 1001.3 on 2026-12-12, 1026.4 on 2026-12-13, 999.1 on 2026-12-15 (then deactivated) |
| Deck E + switch to the vs-Excadrill specialist (`dvexc_spec_e2.pt`, trained only on Dragapult-family wins against Excadrill; replaces 59506865) | section 9: 0.625 mean over 4 seeds vs the local Excadrill specialist (`dc_pilot_e2` 0.553) | 59830892: 1026.1 on 2026-12-13, 999.1 on 2026-12-15 |
| Dragapult/Blaziken `dc058243` + KO guard, piloted by `dc_pilot_e2.pt` (replaces 59595097) | ladder experiment: the Dec 12–14 exports rate Dragapult/Blaziken +100 ± 40 Elo over Deck E's family; locally it loses to Deck E (about 0.3), but local tests misjudged this deck before | 59937908: 993.5 on 2026-12-15, 984.6 on 2026-12-16; 11/22 vs Excadrill but 2/15 vs Lucario/Hariyama, so it failed |
| `dvexc_spec_e2` bundle resubmitted unchanged (replaces 59830892, the oldest active) | 59830892 had reached 1009.3, rank 117/1076, before Kaggle deactivated it | 59957984: 1000.4 on 2026-12-17, 1024.9 on 2026-12-18 (rank 101/1091; 125/208 since Dec 16, Excadrill 5/10) |
| same bundle, copy 2 (replaces Blaziken 59937908, 934.6) | keeps both slots on the best bundle | 59994434: 1016.1 on 2026-12-18 (78/114) |

Scores were read on 2026-10-20, 44 minutes after submission. Ratings start at μ0 = 600, and σ is still
large this early, so the gap between the two decks is not yet meaningful. For scale, the top of the
leaderboard was ≈ 1359 on the same day.

## What I learned

* **Build the evaluation harness first, and make it faithful.** Reading the official
  interpreter and the replays turned up rules that matter: seat 1 answers "go first?" in
  game 2, an exception loses the whole match, the loader has no `__file__`, the last callable
  wins, and the pool resets per game on the ladder (not in the PyPI package). Each one is a test.
* **Report intervals, not point estimates.** With 100 BO3 matches the 95% interval on match
  score is about ±0.1. Most "improvements" I tried were inside it.
* **A strong prior is hard to beat with a small search budget.** Determinized MC search clearly
  helped my weak heuristic (0.58 vs 0.50). On top of a learned policy, the same idea is noise
  unless rollouts are cheap enough to run hundreds of times per decision.
* **The meta matters more than micro-play here.** Changing the deck the same network pilots
  moved the local match score from 0.09 to 0.88 against one opponent. Separating deck effects
  from pilot skill needs a model, not raw win rates.
* **Negative results are results.** The search code is kept, tested and documented, and it is
  off in the submission because the measurements say so.

## Credits

* **Policy/value network, observation encoder and card tracker** (`dipam_ptcg`, vendored by
  `scripts/setup_dipam.py`, not committed): Dipam Chakraborty, [kaggle-ptcg-ai-battle](https://github.com/dipamc/kaggle-ptcg-ai-battle),
  MIT license. It was ported to the Playground card pool by Cristobal Tudela (Kaggle dataset
  `cristobaltudela/ptcg-playground-public-baseline`, MIT). The one-line seat fix was published by
  Akmal Xodarev (busyaprime). The license ships with the submission as `LICENSE-dipam`.
* **Local opponents:** public notebooks by Camilo Gonzalez and Briano (rule-based bots).
  Dariush Afshar's public "Bo3 Gauntlet" notebook documented the loader and seat rules. Darren
  Sheehan's "Daily Meta" notebook described the replay format.
* **Engine/SDK and card data:** The Pokémon Company / Kaggle (competition data, competition use only).
* Everything else (harness, heuristic and MC agents, search driver, meta model, tests): this repository.
