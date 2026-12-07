# How card-game AI agents generalize to new or unseen cards

Context: a PTCG policy transformer (4.9M params) with card id embedding + 58 static features + 128-d text PCA + pooled attack/ability vectors. About 165 new cards (and about 200 attacks) were mapped to UNK. Two zero-shot fixes (real features, nearest-old-card alias) made agreement with strong players worse. Behaviour-cloning (BC) fine-tuning of only the new id rows on about 8k replays raised new-card-position accuracy from 0.509 to 0.556, but the ladder score did not move. All training runs on one Mac (MPS).

## Q1. How do card-game agents represent cards so they transfer to unseen cards, and what results are reported?

### Takeaway
Published card-game work that transfers to unseen cards drops card identity and builds the card from content: text embeddings, engineered attributes, and sometimes images or meta statistics. On cards the model has seen, the representation barely matters. On unseen cards it decides the result, and even the best content features recover only part of seen-card accuracy. The best-documented case is Magic: The Gathering (MTG) drafting: 68% top-1 on seen cards versus about 43% on unseen sets.

### Cited Findings
- **MTG drafting, "Learning With Generalised Card Representations" (arXiv 2407.05879, CoG 2024).**
  - Representations compared: one-hot, random vectors, image autoencoder latents, 16 "meta" usage statistics (pick and win rates), and "Features". Features are numerical and categorical card attributes plus a sentence-transformer embedding of the card text. — [arXiv 2407.05879](https://arxiv.org/html/2407.05879v1)
  - Model: a Siamese triplet-loss network with a 4×1024 card encoder. Data: about 100M picks from 14 datasets. — [arXiv 2407.05879](https://arxiv.org/html/2407.05879v1)
  - Top-1 accuracy on the seen set (NEO), by representation: one-hot 67.80%, random 67.87%, Features 67.76%, Features+Meta+Image 68.00%. With enough data, the representation makes almost no difference on seen cards. — [arXiv 2407.05879](https://arxiv.org/html/2407.05879v1)
  - Top-1 accuracy on unseen sets: random 23.79%, Image-1024 31.10%, Features 33.57%, Features+Image 35.59%, Meta 42.14%, Features+Meta+Image 42.87%. Text plus attribute features alone give only about +10 points over random vectors. Meta statistics, which reflect how the card actually performs, help most. — [arXiv 2407.05879](https://arxiv.org/html/2407.05879v1)
  - Pre-training on many sets and testing on the unseen BRO set gave 55.44%. Fine-tuning on BRO gave 62.27%. Pre-training "mainly speeds up adaptation" rather than raising peak accuracy, and fine-tuning on one set made the model forget the others. — [arXiv 2407.05879](https://arxiv.org/html/2407.05879v1)
  - The paper does not ablate a hybrid of id embedding plus features. Its generalising models simply have no id input. — [arXiv 2407.05879](https://arxiv.org/html/2407.05879v1)
- **Hearthstone, Cardsformer (ECAI 2023, FAIA 372).**
  - Cardsformer grounds card descriptions in a pretrained language model. A Prediction Model is trained on offline trajectories to predict state transitions from card text, and a Policy Model built on it generalises to cards it was not trained on. The authors report beating prior methods on both training and untrained cards and better data efficiency. — [IOS Press abstract](https://ebooks.iospress.nl/doi/10.3233/FAIA230581)
  - Code: github.com/WannianXia/Cardsformer. Card text is pre-embedded with a language model into `card_embeddings.pt`. The README does not name the language model or give unseen-card numbers. — [GitHub](https://github.com/WannianXia/Cardsformer)
  - A secondary summary reports "minor degradation" when the method is moved to decks with unseen cards. I did not see this verified in the primary text. — [search summary citing the Cardsformer PDF](https://ebooks.iospress.nl/pdf/doi/10.3233/FAIA230581)
- **Hearthstone, follow-up by the same group (AAMAS 2025 extended abstract, "Integrating LLMs with RL for Generalization in Strategic Card Games", Xia et al.).**
  - A fine-tuned T5-base model encodes card text and feeds a "language-guided value function". An auxiliary latent transition-prediction loss is added. Test decks contain up to 50% unseen cards. — [GeneralizableHS repo](https://github.com/WannianXia/GeneralizableHS); [AAMAS PDF](https://aamas.csc.liv.ac.uk/Proceedings/aamas2025/pdfs/p2795.pdf)
  - Win rates against tree-search bots at levels 0/1/2, as read from a search-result summary: their agent about 96/76/68%, Cardsformer about 82/68/48%, GPT-4o about 60/24/12%. The table layout was ambiguous in the snippet and I could not extract the PDF text, so treat these figures as unverified. — [AAMAS PDF](https://aamas.csc.liv.ac.uk/Proceedings/aamas2025/pdfs/p2795.pdf)
- **Earlier Hearthstone work** used word2vec skip-gram embeddings of card descriptions (dimension 10) for supervised learning combined with MCTS. This is a fixed vocabulary and does not target unseen cards. — [arXiv 1808.04794](https://arxiv.org/pdf/1808.04794); a card2vec project also exists — [peter1591/hearthstone-card2vec](https://github.com/peter1591/hearthstone-card2vec)
- **LLM drafting, UrzaGPT (arXiv 2508.08382, MTG).**
  - Results:
    - GPT-4o zero-shot pick accuracy: 43%.
    - Llama-3-8B zero-shot: about 13%.
    - After LoRA (rank 8, about 1k steps): above 60%.
    - Llama-3-8B best: 66.2% after 10k steps.
    - Domain-specific state of the art: about 68%.

    — [UrzaGPT](https://arxiv.org/html/2508.08382v1)
  - Prompts that list card names scored higher than prompts with full card text (43% vs 38% for GPT-4o). The authors attribute this to long text diluting the prompt. Transfer to new sets was not tested. — [UrzaGPT](https://arxiv.org/html/2508.08382v1)

### Inferences
- The MTG result looks like this PTCG case: features help on unseen cards but are far from enough (34% vs 68%). The largest single gain came from statistics that reflect real performance (meta). The PTCG equivalent is per-card play, attach, and win-rate statistics computed from the 8k top-player replays, used as extra card features. This is cheap (pandas plus a few new feature columns) and is the most evidence-backed zero-shot signal.
- Cardsformer and its successor generalise because card text reaches the policy through a model trained to predict what the card does to the game state, not as a static descriptor. The laptop-scale analogue is an auxiliary head that predicts the next-state delta (damage dealt, cards drawn, energy moved, HP change) from the card representation, trained on replay transitions. Cost is moderate (a new head and a transition-label extractor). The expected gain is plausible but has not been measured at this scale.
- No published card-game agent I found used a hybrid of id embedding and features at inference on unseen cards. All the generalising systems are content-only. This supports the diagnosis in Q2.

### Gaps
- No primary-source unseen-card numbers for Cardsformer. I could not read the PDF text, and the AAMAS 2025 table mapping is unverified.
- I found no published Pokémon TCG, Yu-Gi-Oh, Legends of Code and Magic, or Slay the Spire agent that reports unseen-card generalisation. LOCM work (ByteRL, OSFP) uses a fixed card pool with numeric features. I found no card DSL or graph-representation transfer results for these games.
- 17lands and Forge internals: searches returned nothing usable.

## Q2. Why does feature-based zero-shot fail when the network relied on id embeddings, and how is that avoided?

### Takeaway
This is the classic recommender-system cold-start problem. When an id embedding is always present during training, the network routes most card-specific information through it and learns to ignore the content features. At test time, feeding real features with a blank or UNK id puts the network out of distribution. The fixes recommender systems use are:
- Randomly drop the id embedding during training (DropoutNet).
- Learn a generator that maps content features to an id embedding (meta-embedding).

### Cited Findings
- **DropoutNet (Volkovs et al., NeurIPS 2017).** Cold start is treated as missing input. During training, preference (id or latent) inputs in mini-batches are dropped and replaced with zeros, so the network learns to predict from content alone. It applies on top of any latent model and reports state-of-the-art cold-start results. Code: layer6ai-labs. — [NeurIPS paper](https://proceedings.neurips.cc/paper/2017/file/dbd22ba3bd0df8f385bdac3e9f8be207-Paper.pdf); [poster page](https://neurips.cc/virtual/2017/poster/9272)
- Reviewers noted that DropoutNet does not clearly state the dropout probability, so it is a tuning parameter. — [NeurIPS reviews](https://papers.nips.cc/paper_files/paper/2017/file/dbd22ba3bd0df8f385bdac3e9f8be207-Reviews.html)
- A survey describes DropoutNet as dropping interaction-history embeddings during training. A related method, AFS, randomly drops context attributes to simulate missing values. — [Dropout survey, arXiv 2204.02027](https://arxiv.org/pdf/2204.02027)
- **Meta-Embedding (Pan et al., SIGIR 2019).** A generator is meta-learned to output the initial id embedding of a new ad from the ad's content features. Training simulates a cold-start phase (no data) and a warm-up phase (a few examples), and the loss balances both. — [arXiv 1904.11547](https://arxiv.org/abs/1904.11547v1)
- **MWUF (Zhu et al., SIGIR 2021)** instead learns meta scaling and shifting networks that "warm up" cold id embeddings. — [search summary of follow-ups](https://arxiv.org/pdf/2105.04790v1.pdf)
- A survey classes these as "optimization-based item embedding initialization" methods. — [Deep meta-learning in RecSys survey](https://arxiv.org/pdf/2206.04415)
- In MTG, the one-hot (identity) model and the features model score the same on seen cards (67.80% vs 67.76%). Identity is enough to fit seen data, so nothing forces the network to use features unless identity is removed. — [arXiv 2407.05879](https://arxiv.org/html/2407.05879v1)

### Inferences
These are applied to this PTCG setup.
- **Why it failed.** The UNK vector was trained on cards that were all mapped to UNK, so the network learned a specific meaning for it. Swapping in real features while the id is UNK, or aliasing to an old card's id, creates combinations it never saw. The nearest old card by text PCA can differ strategically (for example a different energy type or rule box), so the id embedding injects the wrong learned value.
- **Recommended fix, id-dropout retraining.** Retrain (or continue training) the full model with the card id embedding replaced by a learned `[MASKED_ID]` vector with probability p of about 0.3–0.5 per card instance. The features path then has to carry the meaning.
  - Evaluate with p=1 on held-out old cards. This is a direct proxy for new-card behaviour, which cannot be tested any other way.
  - Then serve new cards with `[MASKED_ID]` plus real features. Old cards keep their ids.
  - Cost: one retraining run on existing data, with no new data needed.
  - Expected impact: the best-grounded fix for the zero-shot failure. The size of the gain is unknown. The MTG numbers suggest content-only accuracy stays well below seen-card accuracy.
- **Cheaper alternative, feature-to-embedding generator.** Train a small MLP g(features, text PCA, attack vectors) → id embedding on the about 1,200 old cards, with an MSE or cosine target equal to the trained id embeddings. Use it to initialise the 165 new rows, then run the BC fine-tune already in place. This is Meta-Embedding without the meta-learning part.
  - Cost: hours.
  - Gain: likely a better starting point than UNK or alias. The prior BC run suggests the ceiling is limited by data, not by initialisation.
- **On the ladder result.** The ladder did not move even though BC accuracy rose 0.509→0.556. Either the new-card decisions are not the bottleneck, or a 4.7-point move-agreement gain does not convert into wins. Ladder noise at small sample sizes may also hide it. A second memory note says new submissions restart at 600, which adds noise.

### Gaps
- I found no paper that measures id dropout specifically in a game-playing policy network. All the evidence comes from recommender systems.
- I found no guidance on the best dropout rate beyond "tunable".

## Q3. Few-shot and parameter-efficient fine-tuning for new tokens or entities

### Takeaway
The NLP vocabulary-expansion literature shows that initialisation matters mainly so the model is not disrupted at the start. Initialise new embeddings at the mean of existing embeddings, or within their convex hull, rather than at random. Simple mean initialisation is about as good as sophisticated schemes. Pre-training mainly speeds adaptation rather than raising the ceiling.

### Cited Findings
- Hewitt argues for initialising new word embeddings at the average of all existing embeddings. This bounds the KL divergence between the model's outputs before and after expansion. Default small random initialisation can distort the pretrained model's outputs. — [Hewitt, "Initializing New Word Embeddings"](https://nlp.stanford.edu/~johnhew/vocab-expansion.html)
- A CoNLL 2024 paper proves that initialising inside the convex hull of existing embeddings is sound. It finds simple mean or multivariate-normal initialisation "comparable" to more advanced methods. — [CoNLL 2024](https://aclanthology.org/2024.conll-1.8.pdf)
- SambaLingo found that averaging the embeddings of a new token's subword pieces converges faster than the global average. — [SambaLingo, arXiv 2404.05829](https://arxiv.org/pdf/2404.05829)
- Mundra et al. treat the mean of embeddings as an established baseline. — [arXiv 2407.05841](https://arxiv.org/html/2407.05841v2)
- MTG transfer: fine-tuning a pre-trained drafter on the new set (BRO) reached about the same peak as training from scratch (62.27%) but converged much faster. It also caused forgetting on the old set (NEO fell from 67.20% to 58.26%). — [arXiv 2407.05879](https://arxiv.org/html/2407.05879v1)
- UrzaGPT: LoRA rank 8 (alpha 16) on a 7–8B LLM was enough to go from about 13% to above 60%. Gains shrank above rank 16. This is LLM scale, not a 5M model. — [UrzaGPT](https://arxiv.org/html/2508.08382v1)

### Inferences
- For a 5M model, LoRA brings little: full fine-tuning is already cheap on MPS. The useful lesson is which parameters to unfreeze. Tuning only the embeddings can learn what a new card is, but not how the policy should respond to new mechanics, such as new attack effects that the attack vectors encode with PCA but the policy never learned to act on. The suggested ladder of options:
  1. Embedding rows plus new-attack rows.
  2. Add the card-encoder MLP.
  3. Full model with low learning rate and replay of old data, to avoid forgetting as in MTG.
- Initialise the new rows at the mean of old card embeddings (the Hewitt baseline), or with the feature-to-embedding generator from Q2. Do not use the UNK vector or a single alias. Starting from a single alias imports that card's learned value, which matches the failure observed.
- With only about 8k replays, BC on the new rows can overfit. Hold out by game, not by position, and watch for move-accuracy gains that come from easy forced moves.

### Gaps
- I found no evidence on parameter-efficient fine-tuning for small (<10M) game-policy transformers. All the PEFT evidence is at LLM scale.

## Q4. Using LLMs to turn card text into structured features, or as evaluators for unfamiliar cards

### Takeaway
General LLMs are mediocre card evaluators zero-shot: GPT-4o reached 43% MTG pick accuracy against about 68% for specialist models and about 22% for random. Fine-tuned LLMs come close to the specialists. They are better used offline as feature extractors, or as a frozen or fine-tuned text encoder (Cardsformer, T5), than as a policy in the loop.

### Cited Findings
- GPT-4o zero-shot MTG drafting: 43% (names only) and 38% (full text). 7–8B models zero-shot: about 13%, because they often fail to follow the format. LoRA-tuned 8B: 66.2%. — [UrzaGPT](https://arxiv.org/html/2508.08382v1)
- In the AAMAS 2025 Hearthstone table, GPT-4o as an agent reached about 60/24/12% win rates against the 0/1/2 tree-search bots, well below the RL agents. This figure is unverified (see Q1). — [AAMAS PDF](https://aamas.csc.liv.ac.uk/Proceedings/aamas2025/pdfs/p2795.pdf)
- The Xia et al. AAMAS agent fine-tunes T5-base to encode and interpret card text before RL. — [GeneralizableHS](https://github.com/WannianXia/GeneralizableHS)
- LLMs generating MTG cards often break the game's underlying rules. This is a caution about LLM understanding of card mechanics. — [arXiv 2502.07128](https://arxiv.org/pdf/2502.07128v2)

### Inferences
- A cheap, high-value use of an LLM: have it parse each new card's and attack's text into the existing 58-feature schema and the attack-vector schema. Examples of fields: damage, energy cost, draw count, search, switch, special conditions, bench damage, self-damage, discard, and conditional multipliers. Hand-check the 165 cards against the schema. This makes the features path in Q2 meaningful.
  - Cost: about a day. Accuracy matters more than embeddings here.
  - It only helps if the network actually uses features, which brings back id dropout from Q2.
- Replacing the 128-d text PCA with a stronger frozen sentence-encoder embedding (as in MTG) is cheap. The MTG data suggests text embeddings add only a few points on unseen cards, so this is lower priority.
- Using an LLM as an in-game evaluator is not practical under Kaggle time limits and is weaker than the specialist network.

### Gaps
- No published Pokémon TCG LLM card-parsing work found.

## Q5. Data augmentation and synthetic self-play with new cards

### Takeaway
The strongest documented route to value new cards is data in which they are played. That means real replays (meta statistics in MTG, fine-tuning on the new set) or simulated trajectories (Cardsformer's offline transition data). No study found isolates self-play augmentation for new cards specifically.

### Cited Findings
- Cardsformer's prediction model is trained on offline trajectories generated in their simulator (PyStone, released as a benchmark) to learn card effects from text. — [IOS Press](https://ebooks.iospress.nl/doi/10.3233/FAIA230581); [GitHub](https://github.com/WannianXia/Cardsformer)
- Meta statistics (performance data) were the strongest single unseen-card signal in MTG (42.14% alone). — [arXiv 2407.05879](https://arxiv.org/html/2407.05879v1)
- In-set fine-tuning beat zero-shot transfer: 62.27% versus 55.44% on BRO. — [arXiv 2407.05879](https://arxiv.org/html/2407.05879v1)

### Inferences
Each idea below is matched to this setup.
- **Transition prediction on the simulator.** If the Kaggle environment can simulate games, generate states where new cards and attacks are used, possibly with random or heuristic play. Train an auxiliary head to predict the effect of each action, Cardsformer style. Cost: moderate. This teaches mechanics, not strategy.
- **Self-play for value.** Use self-play with decks rich in new cards, plus a value head, to learn whether a new card's play wins games. On one laptop the throughput is low. Earlier memory notes record that local gauntlets misjudged deck strength, so treat self-play value estimates with caution.
- **Card-level augmentation.** Randomly swap old cards in replays with feature-similar cards, or perturb feature values, so the network relies less on exact ids. This complements id dropout. It is untested in the literature found here.
- **Priority by expected impact per laptop-hour:**
  1. Replay-derived per-card statistics as features. Low cost.
  2. LLM-parsed structured features for new cards. Low to medium cost.
  3. Id-dropout retraining. Medium cost, the most principled fix.
  4. Feature-to-embedding generator initialisation followed by BC. Low cost.
  5. Auxiliary transition-prediction head. Medium to high cost.
  6. Self-play. High cost.

  Validate each by masking held-out old cards' ids (a proxy for new cards) before spending ladder submissions.

### Gaps
- I found no quantitative study on self-play or synthetic-data augmentation aimed specifically at learning unseen-card value in a CCG agent.
- I could not verify whether the Kaggle PTCG environment supports the forward simulation needed for transition-data generation. Check this locally.
