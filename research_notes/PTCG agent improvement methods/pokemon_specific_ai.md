# Pokémon-Specific Game AI: Techniques Transferable to the Kaggle PTCG Playground Ladder

Research date: 2026-12-04. Context: our agent is the vendored "dipam" transformer (Playground port) plus shallow search, ladder ~1037 vs top ~1543; an Excadrill archetype beats us nearly always; many Playground cards are new to the network.

Note on access: Kaggle competition, discussion and writeup pages render with JavaScript and returned only titles to the fetch tool, so Kaggle-hosted details below come from search snippets, GitHub READMEs and a Japanese slide deck (Speaker Deck) summarising the top solutions.

## Q1. Pokémon Showdown AI: what reached top human ladder levels, and what transfers to TCG?

### Takeaway
Two families reach strong human level on Showdown: (a) search plus explicit opponent-set inference (Foul Play: MCTS with a hand-written evaluation, top-100/top-1 ladder ranks depending on format), and (b) large sequence-model policies trained offline on reconstructed human replays, then on self-play (Metamon: top 10% of active users, Gen 1 OU GXE ~80%). LLM agents (PokéLLMon, PokéChamp) are weaker (top 10-30% at best). For TCG, the two ideas with the most leverage are Foul Play's "sample plausible hidden states from a prior narrowed by observations, then search" and Metamon's "training data diversity beats realistic self-play".

### Cited Findings
**Foul Play (search-based, pmariglia)**
- Uses root-parallelised MCTS over its own engine (poke-engine), guided by a custom evaluation function rather than rollouts; uses Decoupled UCT for simultaneous moves — [Foul Play write-up](https://pmariglia.github.io/posts/foul-play)
- Author says set prediction is "as important as, if not more important than" search in open formats; keeps a large list of possible sets per opposing Pokémon and filters it using observed damage, move order, item-ruling evidence; priors from Smogon usage stats, forum teams and public replays — [Foul Play write-up](https://pmariglia.github.io/posts/foul-play)
- When choosing a move, it samples several possible battle states by filling in unknown opponent attributes, weighting likelier ones more (number of samples not stated) — [Foul Play write-up](https://pmariglia.github.io/posts/foul-play)
- Groups non-fainting damage rolls into one branch (only "does it KO" matters), cutting chance-node branching; promising lines searched to depth 10+, others 2-3 — [Foul Play write-up](https://pmariglia.github.io/posts/foul-play)
- Lesson: exhaustive expectiminimax past ~5 turns timed out; performance is strongest when the opponent's team is known (random formats) — [Foul Play write-up](https://pmariglia.github.io/posts/foul-play)
- Results: GXE 88% gen9randombattle, 80% gen9ou (peak Elo 1879, top-100), 71% gen3ou; rank 1 in gen9battlefactory; gen9randombattle peak 2341 Elo. GXE recorded only after Glicko deviation < 50 — [Foul Play write-up](https://pmariglia.github.io/posts/foul-play)

**Metamon (offline RL, UT Austin, RLC 2025)**
- Converts spectator replays into two first-person trajectories each; hidden info (own/opp sets) backfilled from usage statistics and revealed teams of similar battles; ambiguous ones discarded; ~475k battles / 38M timesteps in the paper text version fetched (RLJ version cites 3.5M trajectories) — [arXiv 2504.04395](https://arxiv.org/html/2504.04395v2); [search summary of RLJ version](https://rlj.cs.umass.edu/2025/papers/Paper340.html)
- Black-box causal transformer over turns, no explicit search and no opponent-model module; memory is relied on to infer opponent team — [arXiv 2504.04395](https://arxiv.org/html/2504.04395v2)
- Offline RL clearly beats pure behaviour cloning; model size mattered more for BC than RL; sizes 15M/50M/200M — [arXiv 2504.04395](https://arxiv.org/html/2504.04395v2)
- Adding deliberately unrealistic "variety" self-play data raised win rates from ~41-58% to ~64-80%; self-play against realistic-team checkpoints did not consistently transfer to human play — [arXiv 2504.04395](https://arxiv.org/html/2504.04395v2)
- Best agent: Gen 1 OU GXE ~79.9% (Glicko-1 ~1761), peak #31 Gen 1 OU; drew Foul Play in Gens 3-4, beat it in Gens 1-2; authors estimate top 10% of active usernames — [arXiv 2504.04395](https://arxiv.org/html/2504.04395v2)
- Checkpoints and datasets released at metamon.tech — [arXiv abstract](https://arxiv.org/abs/2504.04395)

**PokéChamp (LLM + minimax, Princeton, ICML 2025)**
- LLM replaces three minimax components: player action sampling, opponent modelling, value estimation; no Pokémon fine-tuning — [arXiv 2503.04094](https://arxiv.org/abs/2503.04094)
- GPT-4o version: 76% vs best prior LLM bot, 84% vs strongest rule-based bot; Llama 3.1 8B beats PokéLLMon(GPT-4o) 64%; projected Elo 1300-1500 = top 30%-10% of humans — [arXiv 2503.04094](https://arxiv.org/abs/2503.04094); ICML poster gives ~80% — [ICML 2025](https://icml.cc/virtual/2025/poster/45207)

**PokéLLMon (Georgia Tech, 2024)**
- In-context RL (text feedback from battle), knowledge-augmented generation to cut hallucination, consistent-action strategy against "panic switching"; 49% ladder win rate, 56% in invited battles; vulnerable to expert attrition strategies — [arXiv 2402.01118](https://arxiv.org/abs/2402.01118v1); [Georgia Tech news](https://www.cc.gatech.edu/news/new-llm-based-ai-agent-achieves-human-performance-levels-pokemon)
- Metamon authors report PokéLLMon struggled with long battles — [arXiv 2504.04395](https://arxiv.org/html/2504.04395v2)

### Inferences
- The PTCG analogue of Foul Play's set prediction is opponent-decklist inference: the Playground meta is a small set of archetypes, so a posterior over known decklists (narrowed by revealed cards) is cheap and lets us determinise hidden hand/deck/prizes for search. Foul Play's evidence that inference matters as much as search fits our Excadrill problem: knowing it is Excadrill on turn 1-2 lets search use the correct opponent card pool.
- Foul Play's "group outcomes by what matters" maps to TCG: collapse coin-flip/draw outcomes into "KO / no KO / prize count" buckets to cut branching in our shallow search.
- Metamon's variety-data result suggests fine-tuning on self-play across a wide, partly unrealistic deck pool (including new Playground cards) is safer than narrow realistic self-play.
- LLM-in-the-loop (PokéChamp) is not viable on Kaggle's offline, per-move time-limited runtime; its value for us is offline (e.g. drafting heuristics), not at play time.

### Gaps
- Foul Play's number of sampled worlds and time per move are not stated in the write-up.
- PokéChamp per-decision latency/cost not retrieved.
- Metamon training compute was in the truncated appendix (not read).

## Q2. Pokémon TCG AI: papers, open-source engines/agents; hidden info, deck building, card effects

### Takeaway
Before 2026 there was little Pokémon-TCG-specific AI; the Kaggle challenge (June 2026) created a large public body of work. Almost all strong entries are small (2-11M param) transformers trained with self-play PPO on fast native simulators; explicit belief/particle filtering has not shown gameplay gains in public reports, and the one academic benchmark (PTCG-Bench) covers LLM agents only.

### Cited Findings
- PTCG-Bench (EMNLP 2026 Findings): custom Python engine with full 60-card TCG rules; 10 LLMs; Glicko-2 from 1237 (GPT-5.4 Nano) to 1854 (Gemini 3.1 Pro); no RL baselines — [arXiv 2605.29653](https://arxiv.org/html/2605.29653v1); [GitHub](https://github.com/zjunet/PTCG-Bench)
- lamanbo22 agent: 6.53M-param policy (6-layer state transformer + GRU history + 2-layer option transformer, width 192); Bayesian opponent classifier over 160 exact-deck hypotheses from publicly seen cards, routes to specialist policies for 8 target decks, hysteresis thresholds to avoid switching; information-set search only when triggered: 2 hidden-state samples, 6 s deadline, max 4 searches and max 1 override per game; no ladder results reported — [GitHub lamanbo22](https://github.com/lamanbo22/Kaggle-pokemon-tcg-agent)
- T4ras agent (built on dipam/"Unown"): particle filter with copy-aware latent state "did not outperform the baseline"; a Bayesian deck classifier hit 592/592 on a held-out set, but "better belief predictions do not imply better gameplay"; policy-conditioning on belief did not establish a BO3 gain — [GitHub T4ras](https://github.com/T4ras/Pokemon-TCG-AI-Agent)
- T4ras: PPO on Unown (768 BO3 matches, 144,612 decisions) and sparse adaptation targeting new-card/attack/skill parameters with frozen shared actor (502,384 decisions); reports leaderboard "AVG 900 -> 1000" and a historical top-10% peak, while a local fixed panel stayed at 52.34% — ~97 Kaggle GPU hours, ~72 T4 hours for final model — [GitHub T4ras](https://github.com/T4ras/Pokemon-TCG-AI-Agent)
- Slopémon (168th/6,807, silver): BC then KL-anchored PPO self-play with PFSP league; decks only from Limitless, weighted by observed play frequency; pointer action head because mean-pooled linear head "cannot condition on what an action does"; self-play win rate stays ~0.5 so progress is measured by separate evaluator; Bradley-Terry Elo across checkpoints to choose submission; Elo 980 — [GitHub squidistaken](https://github.com/squidistaken/pokemon-tcg-ai)
- 16th place (Simulation): no PPO; ~22.25M Monte Carlo rollouts with a fixed bot, distilled into XGBoost that scores candidate moves at submission time — [Speaker Deck (2nd-place author's summary)](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri)
- 42nd place: jointly trains a deck-editing actor-critic (edit one card or card set at a time) and a play model; LB Elo 968.3 -> 1079.3 — [Speaker Deck](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri)
- 7th place: ~10.7M encoder-decoder transformer with GRU belief core, conditioned on card text; author found text alone did not transfer — card effects needed the action's consequence as explicit input (search snippet) — [Kaggle 7th place writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng)
- 2nd place's model input includes "the simulated outcome of each action" alongside board and deck info — [Speaker Deck](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri)
- Rule-based entries exist (e.g. silver 267th with rule-based Ogerpon ex pilot and 400-game CI gate; a rule-based agent stabilising ~600 rating) — [GitHub kiyomiya-k](https://github.com/kiyomiya-k/pokemon-tcg-ai-battle); [Kaggle writeup listing](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/mastering-pokmon-tcg-ai-without-machine-learning)

### Inferences
- Unknown-card handling: the strongest evidence (2nd place, 7th place) is to feed per-action simulated outcomes (engine lookahead: damage dealt, KO, cards drawn, energy moved) as action features rather than relying on card-ID embeddings. That directly addresses our UNK-vector problem for Playground cards ≥1268: the network can judge an unknown card's action by its result even if the card embedding is meaningless.
- Opponent-deck identification is easy (near-perfect classifiers) but has not by itself produced ladder gains; its value is likely as a router (lamanbo22) or to determinise search, not as an extra policy input.
- Cheap search budgets used publicly (2 samples, few searches per game, rare overrides) suggest search is best used as a guarded override at critical turns, which matches our shallow-search setup.

### Gaps
- No peer-reviewed paper on RL for Pokémon TCG (as opposed to LLM benchmarking) was found.
- No public open-source engine for TCG Live / Pocket AI with documented agents found beyond the Kaggle cabt engine and PTCG-Bench's engine.
- lamanbo22 reports no ladder results, so its router/search value is unverified.

## Q3. Kaggle PTCG AI Battle Challenge: rules, top approaches, dipam origin, archetype strategies

### Takeaway
The Simulation round (closed Aug 2026, 6,807 teams) was won by small self-play PPO transformers (~2.2-4.4M params) trained for billions of steps on native C/C++/CUDA simulators, with deck selection driven by matchup matrices against the leaderboard meta and a second stage specialising on the chosen deck. The dipam model is the 3rd-place team "Unown Gradiant"'s released self-play PPO policy, ported to the Playground pool by Cristobal Tudela. The Playground (bo3 ladder) runs to a final submission deadline of Jan 8, 2027. No public Excadrill-specific counter-strategy was found.

### Cited Findings
**Competition structure and dates**
- Announced June 17, 2026; Simulation (win-rate ladder) and Strategy (report) categories; prize pool $240,000 via Strategy; Simulation entry deadline Aug 9, 2026 (Kaggle via search) vs submission period Jun 16-Aug 17 (HEROZ press release) — conflicting; finalists may be invited to Tokyo — [Kaggle on X](https://x.com/kaggle/status/2067233627583234073); [HEROZ release](https://heroz.co.jp/release/2026/06/16_press01-5/)
- Co-hosted by The Pokémon Company, HEROZ, Matsuo Institute; uses the cabt engine in kaggle-environments; teams up to 5 — [HEROZ release](https://heroz.co.jp/release/2026/06/16_press01-5/)
- Submission = 60-card deck.csv (card IDs) + main.py policy — [X post (Maki)](https://x.com/hAru_mAki_ch/status/2067152105799045209)
- Playground is a separate bo3 ladder competition — [Kaggle Playground](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground); 1st-place author says code will be released after the Playground and Second Round conclude, Playground final submission deadline Jan 8, 2027 — [GitHub yijieyuan](https://github.com/yijieyuan/kaggle-pokemon-tcg)

**Top approaches (per 2nd-place author's slides)**
- 1st (Luca): ~2.24M params; self-play PPO in 4 stages with progressively narrower decks (centred on Dragapult and Kamitsuorochi); local arena for checkpoint-deck pairs; C++ CPU simulator, JAX multi-GPU — [Speaker Deck](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri); [Kaggle 1st-place writeup listing](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000)
- 2nd (Ebi): ~2.4M-param transformer including simulated per-action outcomes; stage 1 self-play PPO ~12B steps, no BC, 3,341-deck pool, opponents 80% current / 20% past, meta-weighted deck sampling; then pick a deck that counters top leaderboard decks; stage 2 ~4B steps with fixed deck vs candidate opponents; stage 1 plateaued (tactics interference); bigger model no gain; 8x RTX 5090, ~300 games/s — [Speaker Deck](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri)
- 3rd (Unown Gradiant): ~4.4M params; single self-play RL agent; LLM proposed card-swap candidates evaluated by battles; native C/CUDA port (PufferLib) — [Speaker Deck](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri). Placement conflicts: Kaggle listing via search puts it under second place — [Kaggle winners](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/hackathon-winners)
- 7th: trained a separate RL opponent per deck, weighting matchups the main model lost most; 8th: GPU simulator, learned Dragapult counterplay vs stronger opponents — [Speaker Deck](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri)
- Of the top 50, 34 published solutions, 30 used PPO-family methods; common themes: features for complex card effects, stronger training opponents for the submitted deck — [Speaker Deck](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri)

**dipam origin**
- dipamc/kaggle-ptcg-ai-battle: "token-transformer policy trained by self-play PPO"; C env + CUDA policy linked into a patched PufferLib trainer; decks sampled from a pool of 616 competitive lists; league training; hidden-info tracker (tracker.py) and lingering-effect model (effects.py); writeup "Team Unown Gradiant solution: all decks on hand" — [GitHub dipamc](https://github.com/dipamc/kaggle-ptcg-ai-battle)
- Described by a third party as 4 transformer layers, width 256, no recurrent layer, MIT — [GitHub T4ras](https://github.com/T4ras/Pokemon-TCG-AI-Agent)
- Our vendored copy comes from Kaggle dataset cristobaltudela/ptcg-playground-public-baseline (Playground port by Cristobal Tudela) with a seat-feature fix by Akmal Xodarev — local repo README.md / scripts/setup_dipam.py (no URL)

### Inferences
- Since dipam was trained on the Simulation card pool, Playground cards outside it are out-of-distribution; that alone plausibly explains a large part of the ~500-point gap to the top, consistent with T4ras's ~+100 from new-card-targeted fine-tuning.
- The consistent top-team recipe for a specific bad matchup (Excadrill) is: fix our deck, then run targeted PPO against an Excadrill-piloting opponent (7th: per-deck opponents weighted to worst matchups; 2nd: stage-2 vs candidate decks). On a laptop this is only feasible at small scale (T4ras used ~72 T4-hours for +~100).
- Deck choice is a cheap lever: 2nd place picked a deck that counters top leaderboard decks using its general model's matchup estimates. Our existing Bradley-Terry harness can do this; per memory, local gauntlets have misjudged decks before, so validate on the ladder.

### Gaps
- No public Excadrill-specific analysis or counter-strategy found (English or Japanese searches). Kaggle discussion threads could not be read (JS-rendered).
- Playground rules (per-move time limit, compute limit, exact card pool) could not be extracted from Kaggle pages.
- Exact per-move latency of dipam not documented upstream.

## Q4. LLM agents for card games (zero-shot card-text reasoning): helpful, and at what cost?

### Takeaway
LLMs can play legal, moderately strong TCG with a careful harness, but are far too slow/expensive and network-dependent for Kaggle per-move play, and self-improvement loops do not reliably help. Their demonstrated competition value is offline: proposing deck edits (3rd place) and, potentially, writing effect features for new cards.

### Cited Findings
- PTCG-Bench harness ablation (full = 1726): removing legal-action masking -118 (invalid rate 15.9%), removing history -115, minimal harness 1575 (invalid rate 27.3%) — [arXiv 2605.29653](https://arxiv.org/html/2605.29653v1)
- PTCG-Bench: Reflexion, ExpeL, long-term memory, prompt evolution, skill-library evolution — none showed consistent monotonic improvement; "higher cost does not necessarily yield stronger play"; numeric cost per game only in a figure, latency not reported — [arXiv 2605.29653](https://arxiv.org/html/2605.29653v1)
- PokéChamp: even an 8B open model inside minimax beats GPT-4o PokéLLMon 64%, i.e. structure (search) matters more than raw LLM — [arXiv 2503.04094](https://arxiv.org/abs/2503.04094)
- Zero-shot LLM battle agents show substantial variation across models (Pokémon video-game battles) — [arXiv 2512.17308](https://arxiv.org/pdf/2512.17308)
- 3rd place used an LLM to generate card-swap candidates for deck building, verified by battles — [Speaker Deck](https://speakerdeck.com/ebinan92/2-kurai-kaihou-furikaeri)
- 7th place: card-text conditioning alone did not transfer to effects — [Kaggle 7th place](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/7th-place-solution-for-the-ptcg-ai-battle-challeng)

### Inferences
- For a laptop team: use an LLM offline to (1) propose deck tweaks against Excadrill for battle evaluation, and (2) hand-annotate new Playground cards into the existing feature schema (e.g. map each new card to its nearest known-card embedding or effect category), which addresses the UNK-vector issue without retraining from scratch. Do not put an LLM in the submission loop.

### Gaps
- No measured per-decision latency for LLM TCG agents; Kaggle runtime internet/time rules for Playground not confirmed.

## Actionable summary for a laptop-bound team (ranked by cost/benefit)
1. Fix the UNK card problem: map new Playground cards to nearest known-card embeddings (LLM-assisted or hand-made), and/or add engine-simulated per-action outcome features (2nd/7th place evidence). Sources above.
2. Deck choice: re-run matchup matrix with Excadrill as the main opponent and pick a counter deck (2nd-place method), validated on ladder.
3. Targeted small-scale PPO / sparse fine-tune vs Excadrill pilot, restricted to new-card parameters (T4ras: ~+100 ladder points, ~72 T4-hours).
4. Opponent deck posterior (cheap and accurate) used to determinise shallow search at critical turns; keep search as a guarded override (lamanbo22 limits); group chance outcomes by KO/no-KO (Foul Play).
5. Don't invest in particle filters or belief-conditioned policies first: public reports show no gameplay gain.
