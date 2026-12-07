"""Give the Playground's new cards real features in the pretrained network, without training.

The vendored network (dipam_ptcg) was trained on the first-edition pool: card ids < 1268 and
attack ids < 1557. Its compatibility patch maps every newer card onto one UNK vector and every
newer attack onto the empty attack row, so it can't tell Mega Excadrill ex from Special Red Card.

A card's vector is card_mlp(id embedding, static features, text embedding, pooled attack and
skill vectors). The static features (HP, type, stage, weakness, retreat, prize value, attack
damage and cost) can be computed for any card from the engine data, exactly as cards.py does
for the old ones. Learned id embeddings and the frozen text embeddings exist only for old cards,
so each new card, attack and skill borrows those from a proxy:

  * card: an older printing with the same name, else the nearest old card by static features
    (cosine), restricted to the same card type;
  * attack: the proxy card's attack with the same name, else the nearest old attack by
    (damage, cost) features;
  * skill: the same (name, text) skill if an old card has it, else the proxy card's skill,
    else the mean skill row.

    from ptcg.newcards import extend_model
    extend_model(search_agent.policy)   # in place; re-freezes the card table
"""
import numpy as np

TRAINED_CARDS = 1268    # ids below this were in the training vocabulary
TRAINED_ATTACKS = 1557


def _card_static_row(c, n_f):
    f = np.zeros(n_f, dtype=np.float32)
    f[c.cardType] = 1.0
    f[7 + c.energyType] = 1.0
    f[19:27] = [c.basic, c.stage1, c.stage2, c.ex, c.megaEx, c.tera, c.aceSpec, c.evolvesFrom is not None]
    f[27] = c.hp / 300.0
    f[28] = c.retreatCost / 5.0
    f[29] = (3 if c.megaEx else 2 if c.ex else 1) / 3.0
    f[30 + (c.weakness if c.weakness is not None else 12)] = 1.0
    f[43 + (c.resistance if c.resistance is not None else 12)] = 1.0
    f[56] = len(c.attacks) / 4.0
    f[57] = len(c.skills) / 2.0
    return f


def _att_static_row(a, n_f):
    f = np.zeros(n_f, dtype=np.float32)
    f[0] = a.damage / 300.0
    for e in a.energies:
        if 0 <= e < 12:
            f[1 + e] += 1 / 4.0
    f[13] = len(a.energies) / 5.0
    f[14] = float(bool(a.text))
    return f


def build_plan():
    """Proxy assignment for every new card / attack / skill (no torch). Returns a dict."""
    from cg.api import all_attack, all_card_data
    cards = {c.cardId: c for c in all_card_data()}
    attacks = {a.attackId: a for a in all_attack()}

    # skill vocab exactly as dipam's cards.build_tables builds it (old cards, engine order)
    vocab = {}
    for c in all_card_data():
        if c.cardId >= TRAINED_CARDS:
            continue
        for s in c.skills[:2]:
            vocab.setdefault((s.name, s.text), len(vocab) + 1)

    old_ids = [i for i in cards if i < TRAINED_CARDS]
    stat = {i: _card_static_row(cards[i], 58) for i in cards}
    old_mat = np.stack([stat[i] for i in old_ids])
    old_norm = old_mat / (np.linalg.norm(old_mat, axis=1, keepdims=True) + 1e-9)
    by_name = {}
    for i in sorted(old_ids):
        by_name.setdefault(cards[i].name, i)
    old_att_ids = [a for a in attacks if a < TRAINED_ATTACKS]
    att_mat = np.stack([_att_static_row(attacks[a], 15) for a in old_att_ids])

    card_proxy, why = {}, {}
    for i, c in cards.items():
        if i < TRAINED_CARDS:
            continue
        if c.name in by_name:
            card_proxy[i], why[i] = by_name[c.name], "same name"
            continue
        v = stat[i] / (np.linalg.norm(stat[i]) + 1e-9)
        sims = old_norm @ v
        same_type = np.array([cards[j].cardType == c.cardType for j in old_ids])
        flags = lambda x: (x.basic, x.stage1, x.stage2, x.ex, x.megaEx)  # noqa: E731
        same_kind = np.array([flags(cards[j]) == flags(c) for j in old_ids]) & same_type
        sims = np.where(same_kind if same_kind.any() else same_type, sims, -2.0)
        card_proxy[i], why[i] = old_ids[int(np.argmax(sims))], "nearest features"

    att_proxy = {}
    for i, c in cards.items():
        p = cards[card_proxy[i]] if i in card_proxy else None
        for aid in c.attacks:
            if aid < TRAINED_ATTACKS or aid in att_proxy or aid not in attacks:
                continue
            same = [b for b in (p.attacks if p else []) if b in attacks and attacks[b].name == attacks[aid].name
                    and b < TRAINED_ATTACKS]
            if same:
                att_proxy[aid] = same[0]
            else:
                d = np.linalg.norm(att_mat - _att_static_row(attacks[aid], 15), axis=1)
                att_proxy[aid] = old_att_ids[int(np.argmin(d))]

    new_skills = {}  # (name, text) -> proxy skill id in the old vocab (0 = mean row)
    card_skill_keys = {}
    for i, c in cards.items():
        if i < TRAINED_CARDS:
            continue
        keys = [(s.name, s.text) for s in c.skills[:2]]
        card_skill_keys[i] = keys
        p = cards[card_proxy[i]]
        pkeys = [(s.name, s.text) for s in p.skills[:2]]
        for j, k in enumerate(keys):
            if k in vocab or k in new_skills:
                continue
            new_skills[k] = vocab.get(pkeys[j] if j < len(pkeys) else (pkeys[0] if pkeys else None), 0)
    return dict(cards=cards, attacks=attacks, vocab=vocab, stat=stat, card_proxy=card_proxy, why=why,
                att_proxy=att_proxy, new_skills=new_skills, card_skill_keys=card_skill_keys)


def extend_model(policy, plan=None):
    """Grow the model's card/attack/skill tables to the engine's id space, in place."""
    import torch
    import dipam_ptcg.rl.model as M

    plan = plan or build_plan()
    cards, attacks = plan["cards"], plan["attacks"]
    n_c = max(max(cards) + 1, policy.card_static.shape[0])
    n_a = max(max(attacks) + 1, policy.att_static.shape[0])
    dev = policy.card_static.device

    def grow(buf, n, fill_rows):
        out = torch.zeros((n,) + tuple(buf.shape[1:]), dtype=buf.dtype, device=dev)
        out[: min(buf.shape[0], TRAINED_CARDS if n == n_c else TRAINED_ATTACKS)] = \
            buf[: min(buf.shape[0], TRAINED_CARDS if n == n_c else TRAINED_ATTACKS)]
        for i, row in fill_rows.items():
            out[i] = row
        return out

    with torch.no_grad():
        cp, ap = plan["card_proxy"], plan["att_proxy"]
        # attacks
        att_static = grow(policy.att_static, n_a, {a: torch.from_numpy(_att_static_row(attacks[a], 15))
                                                   for a in ap})
        att_text = grow(policy.att_text, n_a, {a: policy.att_text[p] for a, p in ap.items()})
        w = policy.attack_id_emb.weight
        att_emb = grow(w.data, n_a, {a: w.data[p] for a, p in ap.items()})
        # skills: append rows for unseen (name, text) pairs
        vocab = dict(plan["vocab"])
        n_s_old = policy.skill_id_emb.weight.shape[0]
        sk_w, sk_t = policy.skill_id_emb.weight.data, policy.skill_text
        mean_w, mean_t = sk_w[1:len(vocab) + 1].mean(0), sk_t[1:len(vocab) + 1].mean(0)
        extra_w, extra_t = [], []
        next_id = n_s_old
        for k, p in plan["new_skills"].items():
            vocab[k] = next_id
            next_id += 1
            extra_w.append(sk_w[p] if p else mean_w)
            extra_t.append(sk_t[p] if p else mean_t)
        skill_w = torch.cat([sk_w] + ([torch.stack(extra_w)] if extra_w else []))
        skill_t = torch.cat([sk_t] + ([torch.stack(extra_t)] if extra_t else []))
        # cards
        card_static = grow(policy.card_static, n_c, {i: torch.from_numpy(plan["stat"][i]) for i in cp})
        card_text = grow(policy.card_text, n_c, {i: policy.card_text[p] for i, p in cp.items()})
        cw = policy.card_id_emb.weight
        card_emb = grow(cw.data, n_c, {i: cw.data[p] for i, p in cp.items()})
        card_attacks = grow(policy.card_attacks, n_c, {})
        card_skills = grow(policy.card_skills, n_c, {})
        for i in cp:
            for j, aid in enumerate(cards[i].attacks[:card_attacks.shape[1]]):
                card_attacks[i, j] = aid
            for j, k in enumerate(plan["card_skill_keys"][i][:card_skills.shape[1]]):
                card_skills[i, j] = vocab[k]

    policy.att_static, policy.att_text = att_static, att_text
    policy.card_static, policy.card_text = card_static, card_text
    policy.card_attacks, policy.card_skills = card_attacks, card_skills
    policy.skill_text = skill_t
    policy.attack_id_emb = torch.nn.Embedding.from_pretrained(att_emb, freeze=False)
    policy.skill_id_emb = torch.nn.Embedding.from_pretrained(skill_w, freeze=False)
    policy.card_id_emb = torch.nn.Embedding.from_pretrained(card_emb, freeze=False)
    # The model clamps ids with module-level limits; widen them. An unpatched model in the same
    # process still maps new ids onto its UNK row, so its behaviour does not change.
    M.N_CARDS, M.N_ATTACKS = n_c, n_a

    def card_table(self):
        ft = getattr(self, "_frozen_tables", None)
        if ft is not None:
            return ft
        att = self.attack_mlp(torch.cat([self.attack_id_emb.weight, self.att_static, self.att_text], dim=-1))
        a = att[self.card_attacks]
        a_mask = (self.card_attacks > 0).unsqueeze(-1)
        a_mean = (a * a_mask).sum(1) / a_mask.sum(1).clamp(min=1)
        a_max = (a * a_mask).amax(1)
        sk = self.skill_mlp(torch.cat([self.skill_id_emb.weight, self.skill_text], dim=-1))[self.card_skills]
        s_mask = (self.card_skills > 0).unsqueeze(-1)
        s_mean = (sk * s_mask).sum(1) / s_mask.sum(1).clamp(min=1)
        s_max = (sk * s_mask).amax(1)
        card_vec = self.card_mlp(torch.cat([self.card_id_emb.weight, self.card_static, self.card_text,
                                            a_mean, a_max, s_mean, s_max], dim=-1))
        return card_vec, att

    import types
    policy._card_table = types.MethodType(card_table, policy)
    policy.__dict__.pop("_frozen_tables", None)
    policy.freeze_tables()
    policy.new_cards = True
    return plan


def widen_unpatched(policy):
    """Make an unpatched model safe once the module-level id limits are widened.

    Pads its frozen tables with copies of its UNK card row and empty attack row up to the
    engine's id space, which is exactly what the clamp did before, so its outputs are unchanged.
    """
    import torch
    import dipam_ptcg.rl.model as M
    from cg.api import all_attack, all_card_data

    n_c = max(max(c.cardId for c in all_card_data()) + 1, M.N_CARDS)
    n_a = max(max(a.attackId for a in all_attack()) + 1, M.N_ATTACKS)
    card_vec, att = policy._card_table()
    if card_vec.shape[0] < n_c:
        card_vec = torch.cat([card_vec, card_vec[-1:].expand(n_c - card_vec.shape[0], -1)])
    if att.shape[0] < n_a:
        att = torch.cat([att, att[:1].expand(n_a - att.shape[0], -1)])
    policy._frozen_tables = (card_vec, att)
    M.N_CARDS, M.N_ATTACKS = n_c, n_a


class original_limits:
    """Context: construct a model with the checkpoint's id limits (they may have been widened)."""

    def __enter__(self):
        import dipam_ptcg.rl.buffers as B
        import dipam_ptcg.rl.model as M
        self.saved = (M.N_CARDS, M.N_ATTACKS)
        M.N_CARDS, M.N_ATTACKS = B.N_CARDS, B.N_ATTACKS
        return self

    def __exit__(self, *exc):
        import dipam_ptcg.rl.model as M
        M.N_CARDS = max(M.N_CARDS, self.saved[0])
        M.N_ATTACKS = max(M.N_ATTACKS, self.saved[1])
        return False


def alias_model(policy, same_name_only=False, plan=None):
    """Conservative variant: a new card *is* its proxy old card (vector copied), a new attack is
    its proxy attack. No unseen feature combinations reach card_mlp. With same_name_only, only
    reprints of an old card are aliased; other new cards keep the UNK row."""
    plan = plan or build_plan()
    widen_unpatched(policy)
    card_vec, att = (t.clone() for t in policy._frozen_tables)
    for i, p in plan["card_proxy"].items():
        if not same_name_only or plan["why"][i] == "same name":
            card_vec[i] = card_vec[p]
    for a, p in plan["att_proxy"].items():
        att[a] = att[p]
    policy._frozen_tables = (card_vec, att)
    policy.new_cards = "alias_same" if same_name_only else "alias"
    return plan


def load_finetuned(policy, path):
    """Extended tables + fine-tuned weights saved by scripts/train_bc.py."""
    import torch
    extend_model(policy)
    policy.load_state_dict(torch.load(path, map_location="cpu"))
    policy.__dict__.pop("_frozen_tables", None)
    policy.freeze_tables()
    policy.new_cards = path
