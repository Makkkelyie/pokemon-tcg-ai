# Evaluation Methodology and Meta/Matchup Strategy for Agents on Noisy Competitive Ladders (Kaggle PTCG focus)

Research date: 2026-12-04. About 15 searches and fetches. Kaggle discussion and docs pages render with JavaScript and could not be read directly, so several Kaggle-specific numbers come from search snippets of those pages or from third-party write-ups. Each one is flagged below.

## Q1. How do Kaggle simulation winners evaluate candidate agents offline? (games, SPRT, paired seeds, gauntlets, replay pools)

### Takeaway
I found no first-place write-up that gives an exact offline-evaluation protocol. The reliable evidence comes from two places. Chess-engine testing (Stockfish fishtest) uses sequential tests (SPRT/GSPRT) on paired games with sides swapped, and needs thousands of games to resolve small gains. Kaggle top teams lean heavily on ladder replays from top agents, both as training data and as an opponent or validation pool. For a nondeterministic PTCG harness, the cheapest reliable recipe is: paired, seed-matched games (both agents get the same shuffles/coin flips, with seats swapped), an SPRT stopping rule, and a gauntlet of top-field decks weighted by their ladder share.

### Cited Findings
- **Fishtest uses SPRT/GSPRT.** Unknown parameters are replaced by maximum-likelihood estimates, and the test behaves asymptotically like the SPRT as error probabilities go to zero — [Fishtest Mathematics](https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html)
- **Fishtest scores game pairs (pentanomial model).** Results are scored over five pair outcomes (ll, ld, dd/wl, wd, ww). The wiki calls this "a more accurate representation than the traditional trinomial model" and says it gives a "substantial saving of testing resources" — [Fishtest Mathematics](https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html)
- **Fishtest bounds use "normalized Elo".** The stated reason is that expected test duration then depends only on the chosen bounds, not on the draw ratio or opening book — [Fishtest Mathematics](https://official-stockfish.github.io/docs/fishtest-wiki/Fishtest-Mathematics.html)
- **How paired games work.** Each pair plays the same opening twice with colors reversed, and a pair scores 0, 1/2, 1, 3/2 or 2 — [Engine testing guide: SPRT](https://dannyhammer.github.io/engine-testing-guide/sprt.html)
- **SPRT stopping bounds.** With α=β=0.05, the log-likelihood-ratio bounds are (-2.94, 2.94). SPRT only says which hypothesis is more likely; it does "not tell you the exact Elo difference" — [Engine testing guide](https://dannyhammer.github.io/engine-testing-guide/sprt.html)
- **Typical hypothesis bounds.**
  - Gainer tests: [0, 10] Elo for weaker engines or large expected gains, [0, 5] for small gains.
  - Non-regression tests: [-10, 0] or [-5, 0].
  - Source: [Engine testing guide](https://dannyhammer.github.io/engine-testing-guide/sprt.html); community advice is gainer elo0=0 and non-regression elo1=0 — [talkchess](https://talkchess.com/viewtopic.php?p=621215)
- **Example test length.** A passed gainer test took 4,186 games (W1197/L1030/D1959) — [Engine testing guide](https://dannyhammer.github.io/engine-testing-guide/sprt.html)
- **Predicting test length is hard.** Patches whose true Elo falls between the bounds take more games, and simulation is the recommended way to estimate length. The `LLRsimulate.py` script takes elo0, elo1, α, β and a true Elo — [talkchess](https://talkchess.com/viewtopic.php?p=621209); [vdbergh/pentanomial](https://github-redirect.dependabot.com/vdbergh/pentanomial)
- **Lux AI 2021 imitation agent (top team).**
  - Trained on every leaderboard agent scoring above 1700: 82 agents and about 16k matches.
  - Validated on 10% of the best agent's matches.
  - Ranked its own submissions by the conservative score μ−3σ; entries had 448–927 ladder matches each.
  - Concluded that 300 matches were not enough to imitate a strong agent.
  - Imitating several teachers generalized better than imitating one.
  - Source: [ironbar/luxai solution summary](https://github.com/ironbar/luxai/blob/main/reports/05_Solution_Summary.md); [repo README](https://github.com/ironbar/luxai)
- **Lux AI S3, 9th place.** Used imitation learning based on match results of top teams — [kuto Speaker Deck (search snippet)](https://speakerdeck.com/kuto5046/lux-ai-34th-place-solution)
- **Lux AI 2021 official CLI.** Runs local TrueSkill-ranked tournaments: `lux-ai-2021 --rankSystem="trueskill" --tournament` — [search snippet, Lux AI 2021 kit](https://www.skypack.dev/view/@lux-ai/2021-challenge)
- **Kaggle's own local runner.** `kaggle_environments` provides `evaluate` (`--episodes N`) — [kaggle-environments](https://github.com/kaggle/kaggle-environments)
- **PTCG organizers' replay logs.** They published about 20 GB of gameplay logs covering roughly the top 200 players' decks and every decision their agents made — [Cosmic's PTCG competition post](https://cosmiccreature.mataroa.blog/blog/cosmics-ptcg-competition-1/)
- **PTCG beginner guide.** Recommends self-play comparison by win rate, average turn count and score, and not spending submissions on untested versions — [andyyou guide](https://andyyou.github.io/2026/06/21/pokemon-ai-battle/)

### Inferences
- **Sample sizes for plain win-rate A/B tests.**
  - The standard error of a win rate p over n independent games is sqrt(p(1−p)/n), which is about 0.5/sqrt(n) near 50%.
  - 100 games gives ±10 percentage points (95% CI).
  - 400 games gives ±5 pp.
  - 1,600 games gives ±2.5 pp.
  - Detecting a 3 pp improvement with an unpaired test needs on the order of 2,000+ games per arm.
  - This matches the chess experience that small gains need thousands of games.
- **Paired, seed-matched games are the key cheap variance reducer.**
  - Fishtest's pair method (same opening, sides swapped) translates to PTCG as follows: fix the RNG seed for deck shuffles, coin flips and prize cards.
  - Play agent A and agent B from identical seeds against the same opponent deck, and in both seats.
  - Then analyze per-seed win differences, which works like a McNemar or paired test.
  - Seeds where both agents win or both lose cancel out. Only discordant seeds carry information, which can cut the games needed several-fold when most outcomes are decided by the draw.
  - If the CABT engine cannot be seeded, this is the highest-leverage harness fix. The cost of nondeterminism is exactly the variance that pairing removes.
- **Use SPRT for decisions, not fixed-n tests.**
  - Use Wald bounds ln((1−β)/α) = 2.94 for α=β=0.05.
  - Frame the hypotheses in win-rate points: H0 = +0 pp, H1 = +5 pp against the gauntlet for big changes; use non-regression bounds [−3, 0] pp for refactors.
  - Clearly good or bad changes stop early, often within a few hundred paired games.
- **The gauntlet should mirror the ladder at your rating band, not the global field.**
  - Build it from the published logs and ladder replays: decks and, where possible, policies.
  - Weight win rate by archetype share at about 1,000–1,300 (where you get matched) plus the band above (where you want to go).
  - An Excadrill share of about 19% above 1050 means its matchup is about one-fifth of the score.
- **Tune policy and deck jointly.** The "proven counter-deck performed worse" finding matches the HSReplay caveat on pilot skill (see Q3). Evaluate each candidate (deck, agent) pair on the same seeded gauntlet; don't assume a deck's human win rates carry over.

### Gaps
- I could not read first-place write-ups for Lux S1–S3, Kore 2022, Hungry Geese, Halite, ConnectX or RPS; Kaggle discussion pages did not render. So the number of local games winners used is not sourced here.
- I found no Kaggle card-game precedent other than this PTCG competition, and no public PTCG top-solution write-up.
- I found no fishtest-published expected-games table. Use `LLRsimulate.py` to compute it for your own bounds.

## Q2. How does Kaggle's ladder rating work, and how do top teams manage slots and read noise?

### Takeaway
Each submission's skill is a Gaussian N(μ,σ²), and μ and σ are updated after each episode in a TrueSkill-like way. Opponents are chosen mostly by μ. New agents start at μ≈600 with a large σ, so they need many episodes before their rating means anything. PTCG specifics: 5 submissions per day, only the latest 2 count, and about 20–50 games per submission per day. Your μ after 1 day is therefore based on only about 20–50 games and should be treated as very noisy.

### Cited Findings
- **Kaggle's rating model.** The docs say "Each Submission has an estimated Skill Rating which is modeled by a Gaussian N(μ,σ²)". The winner's μ rises and the loser's falls, draws pull the two μ values toward each other, and update size scales with σ — [Kaggle competitions docs, via search snippet](https://www.kaggle.com/docs/competitions) (the page itself did not render for direct verification)
- **Starting values and matchmaking (Halite forum).**
  - Starting σ was raised from 150 to 200 for new agents, with a cap of 15 on σ drop per episode.
  - Matchmaking is "mostly dependent on mu, although sigma has a minor impact".
  - New agents start at μ=600 (community-reported).
  - Source: [Halite discussion 177072, via search snippet](https://www.kaggle.com/c/halite/discussion/177072); not verified from an official current doc.
- **TrueSkill background.** σ shrinks as evidence accumulates, and the conservative ranking score is μ−3σ — [trueskill docs](https://trueskill.readthedocs.io/); [Microsoft TrueSkill](https://www.microsoft.com/en-us/research/project/trueskill-ranking-system/)
- **Kaggle-style rating takes dozens of games to settle.** A third-party ConnectX README describes it as "a TrueSkill-style score that starts uncertain and converges over dozens of real games" — [HF WorldModel-ConnectX](https://huggingface.co/alextoti1/WorldModel-ConnectX) (anecdotal)
- **PTCG submission rules.** Up to 5 submissions per day; final scoring uses the latest 2 submissions — [andyyou guide](https://andyyou.github.io/2026/06/21/pokemon-ai-battle/)
- **PTCG ladder pace.** Each submission plays about 20–50 games per 24 hours and enters the league immediately — [Cosmic's post](https://cosmiccreature.mataroa.blog/blog/cosmics-ptcg-competition-1/)
- **Lux 2021 convergence.** The top imitation team noted that the score gap to the leader "may go down" because the newest agents "did not have time to converge" — [ironbar solution summary](https://github.com/ironbar/luxai/blob/main/reports/05_Solution_Summary.md)

### Inferences
- **Starting at 600 wastes the first day's games.** A new submission plays upward through weaker opponents, and with 20–50 games per day it reaches the ~1000 band only after roughly a day. This matches what you observe.
- **The ladder is a weak A/B tool.**
  - At 1-day resolution, ~30 games means a win-rate SE of about ±9 pp.
  - Two submissions differing by under ~50 rating points after one or two days are not distinguishable.
  - Use the ladder only to confirm changes that already passed local SPRT.
- **Slot management.**
  - Keep the proven best submission as one of the 2 active slots. Rotate experiments only in the second slot.
  - Since only the latest 2 count, every new upload evicts the oldest, so never upload two experiments back-to-back.
  - Compare submissions only after σ has dropped (several days or about 100+ episodes).
- **Read rating differences as matchup win rates.**
  - The win probability implied by a μ gap depends on Kaggle's β (performance noise), which I could not find for PTCG.
  - Empirically, fit it from your own episode outcomes against opponents of known μ.
- **Mine your own episodes.** The episode-list API already lets you pull your games. Tabulate win rate by opponent archetype and rating band. This turns ladder noise into a matchup matrix, which is more useful than the scalar μ.

### Gaps
- I could not confirm from an official page:
  - PTCG's exact initial μ/σ, β, or τ (dynamics);
  - per-episode σ-drop rules;
  - whether the final ranking uses μ or μ−kσ;
  - how many post-deadline episodes are run.
- I found no top-team write-up describing explicit slot-management policies.

## Q3. Meta-game reasoning: choosing a deck/agent to maximize expected rating against a field

### Takeaway
The standard method:
1. Build an archetype-by-archetype win-rate matrix W.
2. Compute expected win rate against the actual field distribution f: EV(deck) = Σ f_j · W[deck, j].
3. Pick the best response.

Use a Nash/equilibrium mix only to see which decks are robust as the field shifts. Popular decks are often not the best, and pilot skill, i.e. your agent's skill with that deck, overrides population matchup data.

### Cited Findings
- **HSReplay's "Game Theory and Deck Choice".**
  - Built a 15×15 archetype head-to-head matrix from over 4.8M ladder games, computed the mixed-strategy Nash equilibrium, and compared it with actual play rates. Some decks were overplayed and some underplayed relative to equilibrium.
  - Leaving out an "Other" column (about 30% of the field) put the wrong deck on top, so the matrix must include the long tail.
  - Caveats: the averages are across all pilots, and a player much stronger with one deck may do better staying on it. The equilibrium also shifts day to day.
  - Source: [HSReplay](https://articles.hsreplay.net/2020/05/22/game-theory-and-deck-choice/)
- **Pokémon TCG Nash analysis (arXiv 2607.08692).**
  - Built a 14×14 archetype matrix from Trainer Hill events (≥50 players, Jan–Feb 2026).
  - Dragapult was the most played deck (15.5% share) but had only a 46.7% expected win rate; Grimmsnarl (5.1% share) reached 52.7%.
  - The symmetric equilibrium is a 7-deck mix with Dragapult at 0%.
  - Results were stable in 10,000 resamples: core decks appeared in over 96% of them.
  - Source: [arXiv 2607.08692](https://arxiv.org/abs/2607.08692)
- **Metagame definition.** "Evolving the Hearthstone Meta" defines a metagame by the set of buildable decks, their popularity, and pairwise expected win rates, and uses evolutionary search over decks — [arXiv 1907.01623](https://arxiv.org/abs/1907.01623v1)
- **Win-rate-matrix Nash tool.** An R package computes the mixed Nash equilibrium and expected win rate from a win-rate matrix — [LHS_nash](https://rdrr.io/github/naturewillconfess/hearthstone/man/LHS_nash.html)
- **PTCG Kaggle meta observations.**
  - Dragapult-EX was about 50% of the paper-tournament meta, yet for the first three weeks nobody succeeded with it on the Kaggle ladder.
  - A Lopunny deck was praised because it "had a plan to beat Dragapult" and was well piloted.
  - Starter agents: Abomasnow, Dragapult, Lucario, Iono.
  - Source: [Cosmic's post](https://cosmiccreature.mataroa.blog/blog/cosmics-ptcg-competition-1/)
- **Starter-agent behavior and pitfalls.** The starter agents are priority-scoring rule-based agents. Common pitfalls are confusing priority with value (attacking ends the turn) and not planning across multiple actions — [Cosmic's post](https://cosmiccreature.mataroa.blog/blog/cosmics-ptcg-competition-1/)
- **Imitating multiple top agents.** In Lux 2021, imitating several top agents generalized better than imitating one — [ironbar](https://github.com/ironbar/luxai/blob/main/reports/05_Solution_Summary.md). This supports building an "opponent pool" by imitating several top decks and agents from replays.

### Inferences
- **The Kaggle meta is a different metagame from the human one.**
  - Both sources show that human-meta strength (Dragapult; counter-decks to Excadrill) does not transfer to agent ladders.
  - The matrix W must be measured with your agent piloting each candidate deck. That is the (deck, agent) pair, not the deck.
  - This explains why the Excadrill counter-deck underperformed.
- **Rating gain comes from the field you are actually matched against.** With μ-based matchmaking, your opponents at about 1037 differ from the top-50 field. Use ladder replays to estimate f in the 950–1150 band (where you play now) and in the 1150–1400 band (where you need to win).
  - With Excadrill at about 19% of the field above 1050 and a near-0% matchup, your EV ceiling is capped at about 81% of the remaining field's win rate.
  - Example: winning 60% of the other 81% gives about 49% overall, which is roughly where the climb stalls.
  - Small Excadrill improvements (0% to 25% for about 5 pp overall) may be worth as much as large improvements elsewhere.
- **Cheap tactical options, ordered by cost:**
  1. Tech cards in your current deck that specifically help vs Excadrill, while keeping your pilot quality.
  2. Opponent-archetype detection (from revealed cards) that switches the agent into an Excadrill-specific game plan.
  3. Measure W for 2–4 candidate decks with your agent on a seeded gauntlet, then pick argmax f·W.
  4. Only then consider a deck switch.
- **Use Nash mostly as a robustness check.** You submit a single deck per slot, but 2 active slots allow a crude 2-deck mix. Ideally that is a stable deck plus a counter to the dominant archetype, if the ladder's per-submission scores both count toward your team.

### Gaps
- I found no public PTCG Kaggle matchup matrix, archetype-share data, or top-team deck write-ups beyond Cosmic's high-level post.
- Excadrill was not mentioned in any source I could access.
- I found no peer-reviewed metagame paper about AI-agent ladders, as opposed to human ladders.
