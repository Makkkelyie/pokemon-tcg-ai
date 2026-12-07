# Improving a Pretrained Game Policy with Replay Data and Budget Self-Play

Setup being advised: 4.9M-param transformer PTCG policy, ~8k top-player Kaggle ladder replays (both seats, win/loss labels), one Mac (MPS), fast local C engine, Excadrill matchup lost almost every game. Full-weight BC raised move agreement from 0.455 to 0.599 but play got worse; embedding-only BC did not move the ladder rating.

## Q1. Why can higher imitation accuracy fail to raise win rate?

### Takeaway
Per-move agreement is a weak and sometimes misleading proxy for strength. Small errors compound into states the replays never cover (covariate shift), and naive sequence-model imitation in hidden-information games can learn "delusions". Games papers show high agreement alongside low win rates, and show that search or RL on top of an imitation prior raises strength while keeping agreement about the same.

### Cited Findings
- A card-game master's thesis (AAU, 2026) reports about 59% offline accuracy for a behaviour-cloned network, but only 12% win rate against the MCTS teacher it imitated. The authors attribute this to compounding errors: each imperfect decision pushes the game into states not seen in training. DAgger gave no consistent improvement in accuracy or win rate. — [AAU thesis](https://projekter.aau.dk/projekter/files/822057972/MasterThesis_LT_02_2026.pdf)
- Spencer et al. (2021) argue that covariate shift (the policy's own mistakes changing which states it sees) explains the gap between held-out error and on-policy performance. They describe regimes where naive BC works and regimes where it fails. — [Feedback in Imitation Learning: Three Regimes of Covariate Shift](https://arxiv.org/abs/2102.02872)
- Ortega et al. (DeepMind, 2021) show that naively sampling actions from a sequence model of expert trajectories creates "self-delusions" whenever latent confounders exist, i.e. hidden information the demonstrator could see or infer. The agent treats its own actions as evidence about the hidden state. The fix is to treat actions as interventions, which needs counterfactual training or RL. — [Shaking the foundations](https://arxiv.org/abs/2110.10819)
  - In PTCG this applies to the opponent's hand and deck order, the player's own prize cards, and the player's planned sequence.
- In Metamon (Pokémon Showdown), replays are spectator logs, so the authors had to infer each player's hidden team and rebuild a first-person view before training. Missing or unrevealed action labels hurt imitation learning more than RL: refilling the labels helped small IL models, while RL policies were largely unaffected. — [Metamon paper](https://arxiv.org/html/2504.04395v2)
- In chess and Go, piKL-style search regularized toward the imitation policy gave slightly higher human-move accuracy and much stronger play.
  - Maia1900: 53.2% raw vs 54.3% with 50-playout MCTS.
  - Go: 57.8% vs 58.5%, and the raw IL model lost more than 85% of games to the search-enhanced version.
  - So strength and agreement can be nearly independent of each other. — [piKL paper](https://arxiv.org/html/2112.07544v2)
- ByteRL behaviour clone (Legends of Code and Magic, a Hearthstone-like game): trained on 3.5M state-action pairs from 125k games, it reached only 42.4% vs the agent it cloned. Removing "pass" actions from the training data alone raised win rate by about 7 points. — [ByteRL exploitation paper](https://arxiv.org/html/2404.16689v1)

### Inferences
- The 0.455→0.599 agreement jump with worse play matches the compounding-error and confounding pattern above. Likely contributing factors:
  - The model imitates a mixture of players and decks, including the losing seat. The training set includes both seats, so half the moves are from the loser.
  - The model imitates moves that depend on information it cannot see.
  - Full-weight training overwrote value-relevant features the RL-pretrained net relied on.
- Do not use agreement as the model-selection metric. Select on engine win rate against a fixed opponent pool, the Excadrill matchup especially, with enough games for tight confidence intervals. That means hundreds of games per matchup; 20 games gives a ±20-point CI.
- The ByteRL pass-filtering result suggests checking whether the replay data is dominated by low-information or default actions (pass, end turn, forced choices). Those inflate agreement without teaching decisions.

### Gaps
- I found no study measuring agreement vs win rate specifically in Pokémon TCG.
- I found no quantitative study separating "mixture of players" effects from covariate shift in card games.

## Q2. Offline RL and advantage-weighted methods on game replays: which ones showed real gains?

### Takeaway
The strongest evidence comes from Metamon, the closest analogue (Pokémon, partial information, transformers). Advantage-filtered BC with a learned critic (AWAC exponential weights or CRR binary weights) beat pure BC at every model size. The RL variants differed little from each other. Self-play data then added a further 59–64% head-to-head win rate. AlphaStar Unplugged also reports offline RL beating BC (90% vs the BC agent). Fine-tuning on a smaller high-skill replay subset also helped AlphaStar.

### Cited Findings
- **Metamon setup:** about 475k human battles, giving about 950k point-of-view trajectories and about 38M timesteps. Transformers of 15M, 50M and 200M parameters. — [Metamon](https://arxiv.org/html/2504.04395v2)
- **Metamon training objective:**
  - Actor is BC weighted by advantage, using either AWAC exponential weights (β=0.5, clipped to [1e-5, 50]) or CRR-style binary weights.
  - Critic is an ensemble of 4, optionally with two-hot value classification over 96 bins.
  - Reward is mostly the win/loss signal (100·r_win) plus small shaping terms (HP, status, faint).
  - Trained on 8× A5000 for about 1M gradient steps. — [Metamon](https://arxiv.org/html/2504.04395v2)
- **Metamon results:**
  - RL updates outperformed BC at every model size, while the RL variants (Exp, Binary, Binary+MaxQ) differed little from each other.
  - The final version used binary weights with a two-hot critic. The authors say this makes the filter more pessimistic, which suits data that is mostly beginner and intermediate play. — [Metamon](https://arxiv.org/html/2504.04395v2)
- **Metamon self-play fine-tuning:**
  - Offline fine-tuning on 2M self-play trajectories: SynRL-V1+SelfPlay beat SynRL-V1 in 59–64% of games across Gen 1–4. A control that kept training on the original data for the same steps scored only 48–54%.
  - Synthetic-data agents won up to 95% (Gen1OU) and 85% (Gen3OU) against the BC-RNN baseline.
  - On the human ladder they reached the top 10% of active players, with a peak rank of #31 in Gen1OU. — [Metamon](https://arxiv.org/html/2504.04395v2)
- **AlphaStar Unplugged:** offline-only agents reached a 90% win rate against the previously published AlphaStar BC agent. Baselines compared: BC, offline actor-critic, and offline MuZero variants. — [AlphaStar Unplugged](https://arxiv.org/abs/2308.03526)
- **AlphaStar fine-tuning on high-skill replays:** after supervised training, AlphaStar fine-tuned on a smaller set of high-skill replays. One summary reports this raised win rate vs the built-in Elite bot from 87% to 96% (PvP). This is a secondary source and should be verified against Vinyals et al. 2019. — [AlphaStar summary](https://xlnwel.github.io/blog/reinforcement%20learning/AlphaStar)

### Inferences
- With 8k replays (about 16k seat-trajectories), the dataset is roughly 60× smaller than Metamon's. A full offline-RL critic trained only on 8k games will be noisy.
- The cheapest version that follows Metamon's evidence:
  1. Weight BC by outcome: win-only, or reward-to-go = ±1 at game end.
  2. Use the existing net's value head, or a small critic, to compute advantages A = Q − V or A ≈ G − V(s).
  3. Train with CRR/AWAC-style binary or exp(A/β) weights.
  4. Keep a KL term to the reference net, and train only the policy head or last layers to avoid destroying features.
- This is low cost (minutes to hours on MPS). The expected effect is modest positive, and it is much more likely to help than plain BC on both seats.
- Simplest first test: winner-seat-only BC with KL to the reference. Measure engine win rate, not agreement.
- Decision transformers and return-conditioning: I found no game result showing them beating advantage-weighted BC at this data scale. Metamon chose critic-weighted BC.
- IQL and CQL were not specifically evaluated in the card-game sources I found.

### Gaps
- I found no published card-game result for IQL, CQL or decision transformers.
- I found no exact BC vs RL win-rate numbers in Metamon's text; they are in figures that were not extracted.
- I could not access primary Hearthstone or Gran Turismo BC→RL numbers within the tool budget.
- I found no Kaggle simulation-competition write-up confirming a BC→offline-RL pipeline. The Lux S2, Halite and Kore winners were rule-based according to [Goodfriend 2024](https://arxiv.org/html/2402.08112v1).

## Q3. KL-regularized RL fine-tuning from BC, self-play vs fixed pools, league training on a budget

### Takeaway
"BC init + RL (PPO/V-trace) + KL to the BC/reference policy" is the standard recipe (AlphaStar, piKL/Cicero). BC initialization makes RL succeed where training from scratch struggles: ByteRL reached 54–90% vs its target with BC pretraining, against 42–81% from scratch. Single-machine self-play has worked when the game engine is fast: DouZero on 4 GPUs beat its supervised agents in 2 days.

### Cited Findings
- **AlphaStar RL stage:**
  - Starts from the supervised policy and adds a KL penalty toward the supervised agent, to aid exploration and preserve strategic diversity.
  - Uses V-trace and importance-ratio corrections.
  - The supervised agent was around 3000 MMR; final league agents were near 7000 MMR, Grandmaster level. — [AlphaStar summary](https://xlnwel.github.io/blog/reinforcement%20learning/AlphaStar); [DeepMind blog](https://deepmind.google/discover/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii/)
- **piKL in Diplomacy:**
  - KL-regularized search toward the imitation anchor with λ=10⁻¹ kept the same human-prediction accuracy and scored about 1.4× the IL anchor.
  - In the pool test, piKL-HedgeBot scored 32.9% vs 7.9% for the IL policy. — [piKL](https://arxiv.org/html/2112.07544v2)
- **ByteRL PPO fine-tuning from BC weights:**
  - Final win rate vs the fixed target agent, BC init vs random init: 0.904 vs 0.812 (32 decks), 0.801 vs 0.720 (256 decks), 0.542 vs 0.418 (1024 decks).
  - Some runs passed 50% in under 100 training episodes.
  - The value net was randomly initialized and separate from the policy. — [ByteRL paper](https://arxiv.org/html/2404.16689v1)
- **DouZero:** Deep Monte-Carlo self-play on one server (48 cores, 4× 1080Ti). It beat its internal supervised agents in about 2 days and the prior SOTA in about 10 days. — [DouZero](https://arxiv.org/abs/2106.06135)
- **Self-play vs extra replay training (Metamon):** under equal gradient steps, 2M self-play trajectories gave a 59–64% head-to-head edge, vs 48–54% from continuing on the original data. — [Metamon](https://arxiv.org/html/2504.04395v2)
- **Open-source PTCG PPO agent (pkm-cabt-ppo):**
  - PPO self-play on the cabt engine with a checkpoint-pool opponent and potential-based reward shaping on prize differential.
  - About 0.5M params; checkpoints are deck-specific.
  - Only evaluated vs random over 20 games, so this is weak evidence of strength.
  - The authors say the action space, not network capacity, is the main difficulty. — [HF model card](https://huggingface.co/TomatoCream/pkm-cabt-ppo)

### Inferences
- **Recommended budget recipe:**
  - PPO (or REINFORCE with a value baseline) starting from the current ladder policy.
  - Add a KL penalty to the frozen reference net: start at roughly 0.01–0.1 per step and anneal.
  - Use a randomly initialized or separate value head if the existing one is unreliable.
  - Opponent pool: a mix of (a) frozen past checkpoints including the current submission, (b) meta decks from the replays, and (c) heavy weighting on Excadrill.
- **Pool vs pure self-play:** a pool of fixed opponents is more stable than pure self-play on a budget, and avoids cycling. Keep the proven submission as an anchor opponent for gating.
- **Game volume (rough, unverified estimate):** ByteRL passed 50% in under 100 episodes against one fixed opponent, but that game is smaller. A few thousand to tens of thousands of games per matchup is a realistic target.
  - With a fast C engine, CPU-batched rollouts, and a 4.9M-param net, inference is the bottleneck. Batch many concurrent games per forward pass on MPS.
  - This throughput estimate is mine, not from a source.
- **Gating rule:** only replace the ladder submission when the candidate wins at least 55% over 400+ games against the current submission and does not regress against other meta decks. This follows the user's own lesson that new submissions restart at 600 rating.

### Gaps
- I found no published games/hour or steps-to-improvement figures for laptop/MPS fine-tuning of transformer card-game policies.
- I did not fetch Cicero's RL fine-tuning numbers.
- I found no direct evidence on the best KL coefficient for card games.

## Q4. Search distillation / expert iteration on small compute

### Takeaway
Search on top of the prior improves play cheaply: piKL with 50 playouts strongly beat the raw policy in chess and Go. Gumbel AlphaZero makes policy improvement work with as few as 2–16 simulations, which suits a laptop. For hidden information (PTCG), use determinized or information-set MCTS (IS-MCTS) or sample-based search over plausible opponent hands, then distill the search policy into the net (expert iteration).

### Cited Findings
- piKL-style MCTS with 50 playouts anchored on the imitation policy beat the raw policy, in some settings at more than 90% win rate, while slightly increasing human-move accuracy (chess, Go). — [piKL](https://arxiv.org/html/2112.07544v2)
- Gumbel AlphaZero/MuZero:
  - Samples root actions without replacement using Gumbel-Top-k and allocates simulations with sequential halving.
  - Guarantees policy improvement (given accurate Q-values) and significantly improves performance with few simulations; results are shown down to n=2. — [Gumbel paper, ICLR 2022](https://iclr.cc/virtual/2022/poster/6418); [MiniZero](https://arxiv.org/pdf/2310.11305.pdf)
  - Implemented in DeepMind's mctx library. — [ICLR slides](https://www.iclr.cc/media/iclr-2022/Slides/6418.pdf)
- The pkm-cabt-ppo project includes an expert-iteration checkpoint for PTCG. It uses IS-MCTS with determinization to make training targets that are distilled back into the network, but reports no results. — [HF model card](https://huggingface.co/TomatoCream/pkm-cabt-ppo)

### Inferences
- **Highest-leverage step at test time:** if the Kaggle per-move time limit allows, run a shallow determinized search at decision time, using the policy as prior and the value head or rollouts as evaluation. In chess and Go, search over an imitation prior beat the raw policy by large margins.
- **Training-time step:** run expert iteration offline on the laptop and distill the search's visit distribution into the net, with KL to the reference. This is worthwhile because the C engine is fast.
- **Expected cost:** hours to days, depending on simulations per move. Use Gumbel-style few-simulation search to keep it tractable.
- **Caveat:** the value head must be reasonably calibrated, because the Gumbel improvement guarantee depends on accurate Q-values.

### Gaps
- I found no published IS-MCTS expert-iteration results for PTCG.
- The search budget allowed by Kaggle's per-turn time limit was not checked in this research.

## Q5. Fixing a single bad matchup (Excadrill)

### Takeaway
Training against a fixed target opponent from a BC-initialized policy converges fast. ByteRL's exploiter beat its target 80–90% on small deck pools. The risk is overfitting and regressing elsewhere, so mix the target matchup with the general pool and keep a KL anchor.

### Cited Findings
- ByteRL's best-response training: BC init, then PPO against a fixed opponent. It reached about 0.80–0.90 win rate on 32–256 deck pools, and the benefit of BC pretraining grew with task difficulty. — [ByteRL paper](https://arxiv.org/html/2404.16689v1)
- AlphaStar uses exploiter agents that train against main agents to find weaknesses, then feeds them back into the league. — [DeepMind blog](https://deepmind.google/discover/blog/alphastar-mastering-the-real-time-strategy-game-starcraft-ii/)

### Inferences
- **Recipe:**
  1. Fine-tune the current net with PPO plus KL to the reference, where about 50% of games are vs Excadrill (piloted by the strongest available policy, ideally one that imitates winning Excadrill replays) and 50% vs the rest of the pool.
  2. Optionally run winner-only BC on the replays where Excadrill lost, from the losing side's opponent perspective, as a warm start.
  3. Gate on a non-regression check across all decks.
- **Do this second:** the user's memory notes that the model maps cards ≥1268 to one UNK vector, which is the root cause of the Excadrill losses. No RL or BC will fully fix a policy that cannot tell the relevant cards apart. Give those cards their own embeddings (or feature-based card encodings) first, then do targeted RL.

### Gaps
- I found no published curriculum results for single-matchup fixing in card games beyond ByteRL.

## Q6. Practical laptop recipe, cost and expected impact (synthesis)

### Takeaway
Ranked by expected strength per unit cost:
1. Fix the input representation (UNK cards) and evaluate by engine win rate.
2. Outcome or advantage-filtered BC with a KL anchor.
3. Decision-time determinized search over the policy.
4. PPO plus KL fine-tuning against a pool weighted toward Excadrill.
5. Expert iteration / search distillation.

Plain BC on all moves, scored by agreement, is the least promising, consistent with what the user has already observed.

### Cited Findings
- Critic-filtered BC beat BC at every scale in a Pokémon game. — [Metamon](https://arxiv.org/html/2504.04395v2)
- Self-play data beat extra human-replay training at equal steps. — [Metamon](https://arxiv.org/html/2504.04395v2)
- BC init plus PPO vs a fixed target is effective. — [ByteRL](https://arxiv.org/html/2404.16689v1)
- Search over an imitation prior gives large strength gains. — [piKL](https://arxiv.org/html/2112.07544v2)
- Gumbel few-simulation search works. — [Gumbel](https://iclr.cc/virtual/2022/poster/6418)
- Single-server self-play beat supervised agents in about 2 days. — [DouZero](https://arxiv.org/abs/2106.06135)

### Inferences
- **Cost and impact estimates** (my judgment, not sourced numbers):

| Method | Cost | Expected impact |
|---|---|---|
| Winner-only / advantage-weighted BC + KL | Under 1 hour of training | Small–moderate |
| Decision-time search | Engineering effort plus a per-move time budget | Potentially large, per piKL/Gumbel |
| PPO + KL vs pool | Overnight runs, thousands to tens of thousands of games | Moderate–large on targeted matchups |
| Expert iteration | Multi-day | Large but slowest |

- **Evaluation discipline matters more than the choice of algorithm:**
  - Use a fixed opponent pool and 400+ games per comparison.
  - Track per-deck win rates.
  - Never promote a model on agreement alone.

### Gaps
- There is no sourced benchmark for MPS throughput on transformer policy rollouts.
- Games/hour depends on the user's engine and batching; measure locally.
