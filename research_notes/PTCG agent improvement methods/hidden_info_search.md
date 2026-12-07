# Search and Planning Under Hidden Information for a Neural-Policy PTCG Agent

Scope: methods that could make a 4.9M-param transformer policy (+ value head) with shallow sampled-world search stronger on a Kaggle CPU per-move budget (~1 to a few seconds), developed on one laptop. Ladder ~1037 vs top ~1543; one opponent archetype beats us almost every game.

Quick verdict table (expected gain / implementation cost / runtime cost are my judgments from the evidence below; see Inferences in each section):

| Method | Expected gain for us | Impl. cost | Runtime cost per move |
|---|---|---|---|
| PIMC / determinized search with value-head leaves + policy prior (what we partly have, done properly) | Medium-high | Low-medium | K worlds x (sims) net calls |
| Belief model for opponent hand/deck (meta-deck priors + action-likelihood reweighting of sampled worlds) | High, especially vs. a known archetype | Medium | Small (reweighting is cheap; sampling is cheap) |
| Gumbel AlphaZero root (Gumbel-Top-k + Sequential Halving) over sampled worlds | Medium; makes 4-32 sims reliably >= raw policy | Low | Same as sims budget |
| SO-ISMCTS (single-observer) with neural prior/value | Medium; mainly fixes budget split + strategy fusion | Medium | Similar to PIMC |
| MO-ISMCTS / ReBeL / Student of Games / DeepStack-style subgame solving | Low within our budget; theoretically best | Very high | High; needs PBS value nets and retraining |
| Learning-only improvements (no search, e.g. DeepNash-style) | Out of scope here, but evidence shows search is not mandatory | — | 0 |

---

## 1. ISMCTS vs PIMC/determinization: strategy fusion, non-locality, and when PIMC works anyway

### Takeaway
PIMC (sample hidden state, solve each world as perfect info, aggregate) is theoretically flawed (strategy fusion, non-locality) but empirically strong in card games where hidden information gets revealed quickly ("disambiguation") and outcomes are not too knife-edge; it produced expert Bridge/Skat play and is the backbone of strong Hearthstone, Magic and Pokémon Showdown bots. ISMCTS fixes strategy fusion and uses budget more efficiently but in several card games is only marginally better than determinization; it wins clearly where deep search or bluffing/information-hiding matters.

### Cited Findings
- ISMCTS (Cowling, Powley, Whitehouse, IEEE TCIAIG 2012) searches a tree of information sets instead of game states; three variants (SO-ISMCTS, SO-ISMCTS+POM, MO-ISMCTS) handle different sources of hidden information; motivated by determinization's strategy fusion and its wasteful split of compute across many separate trees — [IEEE Xplore](https://ieeexplore.ieee.org/document/6203567/references); [White Rose eprint](https://eprints.whiterose.ac.uk/75048)
- Whitehouse's PhD thesis reports ISMCTS outperforms PIMC — [Whitehouse thesis](https://etheses.whiterose.ac.uk/id/eprint/8117/1/Feb%2016%20-%20FINAL.pdf)
- In Lord of the Rings: The Confrontation, deep search is required so ISMCTS wins via more efficient use of the budget; in Phantom (4,4,4) strategy fusion is particularly harmful, so ISMCTS beats determinization — (Cowling et al. results as summarized in search snippet of) [CowlingPowleyWhitehouse2012.pdf](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)
- PIMC has produced expert-caliber Bridge and Skat play and strong Hearts play despite Frank & Basin's criticisms (strategy fusion, non-locality). Long, Sturtevant, Buro & Furtak (AAAI 2010) measure game-tree properties: as **disambiguation** (how quickly hidden info is revealed) approaches 1, the game behaves like perfect info and PIMC does well; **low leaf correlation** also helps PIMC. — [AAAI 2010 paper](https://ojs.aaai.org/index.php/AAAI/article/view/7562); [PDF](https://cdn.aaai.org/ojs/7562/7562-13-11092-1-2-20201228.pdf)
- Furtak & Buro's recursive PIMC (IIMC) is described as the state of the art Skat player — [Rebstock et al. 2019, Policy Based Inference](https://ar5iv.labs.arxiv.org/html/1905.10911)
- Magic: The Gathering: Cowling, Ward & Powley use an *ensemble* of determinized MCTS trees (values summed across trees), with pruning and a binary yes/no decomposition of move generation; significant strength gains over basic MCTS, consistently beating an expert rule-based player in a simplified MTG — [EnsDetMagic.pdf](https://eprints.whiterose.ac.uk/75050/1/EnsDetMagic.pdf); [MCTS review arXiv 2103.04931](https://arxiv.org/pdf/2103.04931)
- Hearthstone (Świechowski et al. 2018): hybrid of PIMC and ISMCTS — hidden state is re-determinized at the start of every MCTS iteration (random legal sampling), and information sets are used as transposition-table keys — [arXiv 1808.04794](https://ar5iv.arxiv.org/html/1808.04794)
- Pokémon Showdown, Foul Play (one of the strongest public bots): samples several full battle states by filling unknown opponent attributes, runs root-parallelized MCTS (decoupled UCT for simultaneous moves) on each with an evaluation function instead of rollouts, and aggregates by averaging policies / picking the most-visited move. Reported ladder: gen9ou 80% GXE, peak 1879, top 100; gen9randombattleblitz 84% GXE, rank 1; gen9battlefactory rank 1 — [Foul Play write-up](https://pmariglia.github.io/posts/foul-play); [Smogon thread](https://www.smogon.com/forums/threads/3784980/)
- A Foul Play derivative (Safari, Gen 1) uses ISMCTS; its author argues averaging over determinized searches makes a bot categorically unable to bluff — [Smogon thread](https://www.smogon.com/forums/threads/3784980/)
- Foul Play's author moved from expectiminimax (limited to ~5 turns lookahead without heavy pruning, and wrong move-order modeling for simultaneous moves) to MCTS; promising lines reach depth 10+ — [Foul Play write-up](https://pmariglia.github.io/posts/foul-play)

### Inferences
- PTCG has high disambiguation along many axes (opponent's active/bench, discards, and most attacks are public; deck archetype is usually identifiable within 1-3 turns), but the opponent's hand and prize cards stay hidden long. That pattern resembles Hearthstone/Magic, where PIMC-style ensembles work well. So PIMC is a reasonable base; the larger errors probably come from *bad world sampling* (uniform hands) rather than strategy fusion.
- Strategy fusion bites most for *our own information-gathering moves* (e.g., draw/search supporters, choosing which Pokémon to bench before seeing a draw): PIMC assumes we will know the outcome of future draws. Cheap mitigation: re-sample our own future draws inside each world (stochastic chance nodes rather than fixing the deck order), and keep search depth to our own turn ("end-of-turn" horizon) with the value head at the leaf.
- Bluffing is a minor factor in PTCG compared with poker, so the main ISMCTS advantage (non-exploitable mixed play) matters less than in poker/Stratego.

### Gaps
- Could not extract the exact Dou Di Zhu / LOTR:C / Phantom win-rate tables from the ISMCTS paper (PDF not machine-readable via fetch). My memory is that in Dou Di Zhu ISMCTS was roughly on par with determinized UCT and that a cheating (perfect-info) player was not much stronger, but this is unverified.
- No direct PIMC-vs-ISMCTS comparison exists for Pokémon TCG specifically.

---

## 2. Neural-guided search in imperfect-information games

### Takeaway
The game-theoretically sound methods (ReBeL, Student of Games/GT-CFR, DeepStack, Obscuro) need public-belief-state value networks trained jointly with search and are far beyond a laptop/1-second budget for a game with PTCG's huge hidden state. The practical path is AlphaZero-style PUCT/Gumbel search inside sampled worlds using our existing policy as prior and value head at leaves; Gumbel AlphaZero is specifically designed so tiny simulation counts still improve on the raw policy.

### Cited Findings
- ReBeL (Brown et al., NeurIPS 2020): argues a state defined by action/observation history does not have a unique value in imperfect-info games, so AlphaZero-style search is not sound; uses public belief states (distributions over states given public observations + all policies), trains value and policy nets on PBSs via self-play with CFR search; converges to Nash in 2p zero-sum; superhuman heads-up no-limit hold'em; open-source Liar's Dice implementation — [arXiv 2007.13544](https://arxiv.org/abs/2007.13544v1); [Meta blog](https://ai.meta.com/blog/rebel-a-general-game-playing-ai-bot-that-excels-at-poker-and-more/)
- Student of Games (Schmid et al., Science Advances 2023; earlier "Player of Games" arXiv 2021): GT-CFR runs CFR on a public tree that grows over time (alternating regret updates and expansion), plus sound self-play; evaluated on chess, Go, poker, Scotland Yard; in imperfect-info games expands all child actions because mixing matters — [arXiv 2112.03178](https://arxiv.org/pdf/2112.03178); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118)
- DeepNash (Stratego): model-free, **no search**, R-NaD self-play converging to approximate Nash; >97% win rate vs existing Stratego bots — [arXiv 2206.15378](https://arxiv.org/pdf/2206.15378)
- Obscuro (Fog-of-War chess, Zhang & Sandholm 2025, ICLR 2026): first superhuman FoW chess AI, uses subgame solving without common-knowledge assumptions, nested solving with previous move's solution as blueprint, expands tree during solving — [arXiv 2506.01242](https://arxiv.org/pdf/2506.01242); [CMU lecture](https://www.cs.cmu.edu/~sandholm/cs15-888F25/Lecture_13_KLUSS_fow-chess.pdf)
- Gumbel AlphaZero/MuZero (Danihelka et al., ICLR 2022): at root, sample top m = min(n,16) actions by Gumbel noise + logits (without replacement), run Sequential Halving over them with n simulations, pick argmax of g + logits + σ(q̂); σ(q̂) = (c_visit + max_b N(b)) · c_scale · q̂ with c_visit = 50, c_scale = 1.0 (Go/chess) or 0.1 (Atari, normalized Q). Unvisited actions get a mixed value estimate (v_mix) for "completed Q-values"; improved policy = softmax(logits + σ(completed Q)). Non-root: deterministic selection argmax π'(a) − N(a)/(1+ΣN) — [ICLR 2022 paper text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICLR/2022/policy_improvement_by_planning_with_gumbel__15d5fc26.txt); [ICLR poster](https://iclr.cc/virtual/2022/poster/6418)
- Gumbel results: on 9x9 Go, MuZero fails to learn with ≤16 simulations while Gumbel MuZero learns reliably with 2; on Atari ms_pacman MuZero fails at ≤4 sims, Gumbel learns at n = 2; matches AlphaZero/MuZero at n = 400 on chess and 19x19 Go — [ICLR 2022 paper text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICLR/2022/policy_improvement_by_planning_with_gumbel__15d5fc26.txt). MiniZero replication reports Gumbel Zero performing well with as few as 2 simulations — [arXiv 2310.11305](https://arxiv.org/pdf/2310.11305.pdf)
- Hearthstone (Świechowski et al. 2018): a small value network (750-d input, 256-128-64 dense) used to cut off MCTS simulations after ≥20 steps; at 0.5 s/move vs plain MCTS, second player went 26.5% → 50.2% (value net) / 56.1% (value net + board solver); first player 73.5% → 82.0%; at 1.0 s/move second player 29.4% → 55.9% (500 games each) — [arXiv 1808.04794](https://ar5iv.arxiv.org/html/1808.04794)
- PokéChamp (ICML 2025): uses an LLM as prior to constrain minimax search to human-like strategies; projected Elo 1300-1500 on Showdown ladder — [arXiv 2503.04094](https://arxiv.org/abs/2503.04094)

### Inferences
- "Policy-guided sampled worlds" for us = for each of K sampled worlds, run PUCT/Gumbel search with our transformer's policy as prior and value head at leaves; aggregate root Q/visits across worlds (sum of visits or mean of completed-Q). This is exactly the Foul Play / Hearthstone recipe with a learned net instead of a heuristic, and needs no retraining.
- With a 4.9M-param transformer on CPU, each forward pass is likely on the order of a few ms to tens of ms (depends on sequence length; must be benchmarked). At ~1-3 s/move that is perhaps 50-300 net evaluations total. That budget is far too small for MO-ISMCTS/ReBeL, but fits Gumbel root search: e.g., 4-8 worlds x 8-16 sims with m = 4-8 candidate actions.
- Gumbel is the right root rule for us because (a) with n << number of legal actions, PUCT may not even try the second-best move; (b) Sequential Halving is a principled anytime budget allocator; (c) it guarantees policy improvement in expectation when Q estimates are right, so search should rarely be worse than the raw policy.
- Batching: evaluate leaves of all K worlds in one batched forward pass (virtual-loss style or by stepping all worlds' Sequential Halving phases in lockstep). Batching is often the biggest constant-factor CPU win for transformer inference.
- The value head's reliability is decisive: Hearthstone's value-net gains came from cutting off random rollouts. If our value head is poorly calibrated, depth helps less; consider a quick calibration check (value vs. eventual outcome on held-out replays) before investing in deeper search.

### Gaps
- No published neural-guided search results for Pokémon TCG specifically found.
- No exact Elo-per-simulation numbers for Gumbel at inference time only (results are mostly about training-time search); inference-time gain for a pretrained policy must be measured locally.
- Did not find a source quantifying "raw policy vs policy+N sims" Elo in AlphaZero for small N; left as inference.

---

## 3. Belief / opponent-hand modeling

### Takeaway
In card games, better world sampling is often worth more than better search. Skat's policy-based inference (reweight sampled worlds by the probability the opponent's learned policy would have made the observed moves) gave large, significant gains over both no inference and hand-crafted tables; Hearthstone bots gain from predicting opponent cards via co-occurrence statistics of meta decks. For PTCG, meta decklists provide very strong priors, and our own policy net can serve as the opponent model for likelihood reweighting.

### Cited Findings
- Skat, Policy-Based Inference (Rebstock et al. 2019): weight each sampled world by Π (opponent policy probabilities of the observed opponent actions in that world), normalize; policies are deep nets trained on human games. Samples 20k (PI20) or 100k (PI100) card configurations. Tournament points/game: PI vs Kermit's table-based inference +5.13 (suit), +3.12 (grand), +2.37 (null); PI vs no inference +10.43 / +3.55 / +6.33; PI vs previous SOTA card-location inference +2.32 / +0.64 (n.s.) / +1.57. PI20 is ~5x slower per move than CLI — [arXiv 1905.10911](https://ar5iv.labs.arxiv.org/html/1905.10911)
- Earlier Skat work used DNN card-location predictions trained on human games to sample likely worlds inside PIMC — [arXiv 1903.09604](https://ar5iv.arxiv.org/html/1903.09604)
- Kermit's table-based inference only used bids/declarations and ignored inference from cards played; Solinas et al. used a policy net to bias MCTS but not to infer hidden info — [arXiv 1905.10911](https://ar5iv.labs.arxiv.org/html/1905.10911)
- Hearthstone (Dockhorn et al., IPMU 2018): bigram co-occurrence rates from a human replay database predict multiple possible opponent hands; run MCTS on each sampled hand and pick by weighted majority vote; reported to outperform other agents including various MCTS types — [DOI 10.1007/978-3-319-91476-3_51](https://dx.doi.org/10.1007/978-3-319-91476-3_51); [slides](https://adockhorn.github.io/files/slides/Predicting%20Opponent%20Moves%20for%20Improving%20Hearthstone%20AI.pdf)
- Bursztein's Hearthstone deck predictor (bag of bigrams/trigrams from replays) predicted an unplayed card in the opponent's deck with 66.3% accuracy for the first card and 44.1% for the second — [elie.net](https://elie.net/blog/hearthstone/predicting-hearthstone-opponent-deck-using-machine-learning/)
- Hearthstone AI competition: agents must play 6 decks (3 known in advance, 3 hidden); most frequent agent type is simulation-based search (MCTS) — [2019 results slides](https://hearthstoneai.github.io/files/slides/2019-Results-Hearthstone-AI-Competition.pdf). Enriching MCTS with heuristics and a deck database gave significant gains vs vanilla MCTS — [survey arXiv 2411.18892](https://arxiv.org/pdf/2411.18892)
- Foul Play narrows each opponent Pokémon's candidate set from usage stats, scraped teams and public replays, then prunes using in-game evidence (damage rolls, move order, revealed items) before sampling worlds weighted by likelihood — [Foul Play write-up](https://pmariglia.github.io/posts/foul-play)
- A Hearts study found improving sample quality improves player performance — [Utrecht thesis](https://studenttheses.uu.nl/handle/20.500.12932/37736)

### Inferences
- Concrete PTCG belief pipeline (cheap, no new training):
  1. **Archetype prior**: from Kaggle ladder replays (we already have episode/replay endpoints), build a library of observed opponent decklists; P(deck | revealed cards) by counting consistency (a decklist is ruled out if a revealed card isn't in it or exceeds its count).
  2. **Sample hidden zones** (hand, prizes, deck order) from the chosen decklist minus all revealed/known cards, respecting counts.
  3. **Likelihood reweighting** (Skat PI): for each sampled world, multiply our policy's probability of each opponent action seen this game (or last few turns) under that world; resample/importance-weight. Our own transformer can be the opponent model. Particle-filter variant: keep N particles across turns, reweight each opponent action, resample when ESS drops.
  4. Strong evidence-based pruning (Foul Play style): e.g., opponent did not attach/evolve when they obviously would have → lowers probability of hands containing those cards; opponent searched for a specific card → its location is known.
- This directly targets the "one archetype beats us every game" problem: if the archetype is known, sampled worlds become far more accurate (its key combo pieces, counts of disruption cards), and search can plan around its threats (e.g., KO thresholds, prize trade).
- Caution for PTCG: the network maps some Playground cards to an UNK vector (see project memory), so policy likelihoods for unknown cards will be uninformative; restrict reweighting to known-card actions or the reweighting may be noise.

### Gaps
- Exact Dockhorn et al. win-rate numbers not retrieved.
- No source on learned belief networks specifically for TCGs (Pokémon/Magic); Hanabi/Bridge belief-net literature not fetched within budget.

---

## 4. Small-budget decision-time planning: how many worlds/sims are needed; depth vs strength

### Takeaway
Evidence from card-game competitions says shallow search (often depth 1 to end-of-turn) with a good evaluator wins; tight budgets (0.5-1 s) still give large gains when a learned value function replaces rollouts. There is no general rule for splitting budget between number of worlds and sims per world; it is tuned empirically, with adaptive schemes (add worlds when the vote is fragile) emerging.

### Cited Findings
- Hearthstone at 0.5 s vs 1.0 s per move: adding the value net raised second-player win rate 26.5%→50.2% (0.5 s) and 29.4%→55.9% (1.0 s); at 1.0 s the value net alone was about as good as value net + solver — [arXiv 1808.04794](https://ar5iv.arxiv.org/html/1808.04794)
- LOCM competitions: winning agents mostly search-based (RHEA, MCTS, pruned BFS, dynamic lookahead) with state evaluation; the 2019 winner used ISMCTS + sparse sampling; one top bot used depth-1 simulations with high branching factor, and shallow depth left plenty of time — [LOCM 5-year summary arXiv 2305.11814](https://arxiv.org/pdf/2305.11814.pdf); [Coac/locm](https://github.com/Coac/locm); [post-mortem](https://royerk.github.io/PM-LegendCodeMagic)
- ByteRL (SOTA LOCM RL agent) was shown to be highly exploitable — [arXiv 2404.16689](https://arxiv.org/html/2404.16689v1)
- Hearthstone AI competition winners: pruned BFS with heuristics (2019 top score ~57.66% in premade track, rank mapping unclear in slides), MCTS and EA-tuned evaluators (2020) — [2019 slides](https://hearthstoneai.github.io/files/slides/2019-Results-Hearthstone-AI-Competition.pdf); [2020 slides](https://hearthstoneai.github.io/files/slides/2020-Results-Hearthstone-AI-Competition.pdf)
- Number of determinization trees is usually a tuned constant; a 2026 preprint proposes adaptive allocation (add a tree when the winning margin is fragile, drop trees when the vote is stable) — [arXiv 2607.13007](https://arxiv.org/abs/2607.13007) (v1 preprint)
- Cowling et al.: where deep search is required (LOTR:C), ISMCTS's single shared tree uses budget more efficiently than many separate determinized trees — [CowlingPowleyWhitehouse2012.pdf](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf)
- Gumbel: policy improvement achievable with 2-16 simulations — [ICLR 2022](https://iclr.cc/virtual/2022/poster/6418)

### Inferences
- For our budget, a good starting point: K = 4-8 worlds, each with Gumbel root over m = 4-8 candidates and a total of 8-32 leaf evaluations, search horizon = end of our turn (plus opponent's immediate attack response for KO checks), value head at leaves. Then tune K vs sims by local A/B self-play against the problem archetype.
- Much of a PTCG turn is a *sequence* of our own sub-actions (attach, evolve, trainer, retreat, attack). Search over our own turn is nearly perfect-information except for draws/search outcomes, so most of the value comes from turn-level planning (does this sequence enable a KO / avoid being KO'd next turn?) — exactly where a value head + end-of-turn search shines and where strategy fusion is minimal.
- Use adaptive stopping: if the policy's top action has very high probability and the first Sequential Halving phase agrees, return early and bank time for critical turns.

### Gaps
- No public Pokémon TCG search-bot results; Forge (Magic) AI is mostly rule-based with limited simulation and I found no quantitative evaluation of it within budget.
- No source gives a worlds x sims optimum for any TCG.

---

## 5. Practical engineering tips

### Takeaway
Reuse the value head as leaf evaluator (no rollouts), batch net calls across worlds, cache/transposition by information-set key, budget time adaptively, and validate gains with paired local matches against the problem archetype before shipping.

### Cited Findings
- Replace rollouts with an evaluator: Foul Play uses an evaluation function instead of rollouts; Hearthstone value net used to terminate simulations early (≥20 steps) for large gains — [Foul Play](https://pmariglia.github.io/posts/foul-play); [arXiv 1808.04794](https://ar5iv.arxiv.org/html/1808.04794)
- Information sets as transposition keys while re-determinizing each iteration (Hearthstone hybrid) — [arXiv 1808.04794](https://ar5iv.arxiv.org/html/1808.04794)
- Root parallelization across sampled worlds and aggregation by summed visits / averaged policy (Foul Play); ensemble voting across determinizations (Magic, Hearthstone) — [Foul Play](https://pmariglia.github.io/posts/foul-play); [EnsDetMagic.pdf](https://eprints.whiterose.ac.uk/75050/1/EnsDetMagic.pdf); [Dockhorn slides](https://adockhorn.github.io/files/slides/Predicting%20Opponent%20Moves%20for%20Improving%20Hearthstone%20AI.pdf)
- Decompose huge compound moves into a sequence of binary/smaller decisions so MCTS can share statistics (Magic) — [EnsDetMagic.pdf](https://eprints.whiterose.ac.uk/75050/1/EnsDetMagic.pdf)
- Gumbel completed-Q gives a usable improved policy even for unvisited actions (v_mix fallback) — [ICLR 2022 text](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICLR/2022/policy_improvement_by_planning_with_gumbel__15d5fc26.txt)
- Search outputs can be distilled back into the policy (all AlphaZero-family methods; ReBeL, SoG) — [arXiv 2007.13544](https://arxiv.org/abs/2007.13544v1); [arXiv 2112.03178](https://arxiv.org/pdf/2112.03178)

### Inferences (recommended implementation order)
1. **Belief sampler upgrade** (meta decklist prior from ladder replays + evidence pruning + optional policy-likelihood reweighting). Lowest risk, likely the biggest gain vs the known archetype.
2. **Gumbel root search over K sampled worlds** with policy prior, value-head leaves, end-of-turn horizon, batched evaluation, Sequential Halving as time manager. Ensures search ≥ raw policy even at tiny budgets.
3. **Information-set-keyed shared tree (SO-ISMCTS-lite)**: re-determinize per simulation instead of separate trees per world, if profiling shows world-level trees waste budget.
4. Later/optional: distill search results into the policy (expert iteration) on the laptop, focusing self-play on the problem matchup.
- Time management: keep a hard per-move cap well below Kaggle's limit; spend more on turns with attack/KO decisions or many legal sub-actions, near zero on forced moves.
- Evaluate each change with paired games (same seeds / mirrored decks) against the problem archetype and the rest of the meta; per the project's earlier lesson, local gauntlets can misjudge ladder strength, so confirm with ladder results before replacing the proven submission.

### Gaps
- CPU latency of our 4.9M transformer per forward pass (and batched throughput) is unknown; must benchmark to set K and sims.
- Value-head calibration quality unknown; affects how much depth helps.
