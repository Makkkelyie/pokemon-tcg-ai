"""Fine-tune the pretrained policy by imitation on ladder decisions (scripts/build_bc_data.py).

    python scripts/train_bc.py --data data/derived/bc --out data/derived/models/bc_rows.pt \
        --mode rows --epochs 1

The network starts as the vendored checkpoint with its card/attack/skill tables grown to the
engine's id space (ptcg/newcards.extend_model), so Playground cards get rows of their own.

  --mode rows  train only the new rows (card/attack/skill id embeddings past the first-edition
               vocabulary); everything an old card produces stays bit-identical
  --mode all   also fine-tune every other weight at --lr-body

Loss = cross-entropy on the recorded pick + --kl * KL(reference || model), the reference being
the starting network, which keeps the policy close to what already works. Episodes are split
by hash into train and a held-out validation set (--val-frac).
"""
import argparse
import glob
import hashlib
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load_policy(state_path=None):
    """Extended network (new-card rows); optionally load fine-tuned weights."""
    import torch
    from ptcg.agents.policy_search import _import_dipam
    from ptcg.newcards import extend_model, original_limits
    _import_dipam()
    from dipam_ptcg.rl.model import PTCGTransformer, arch_from_state_dict
    from dipam_ptcg.rl.search_agent import SearchAgent  # noqa: F401  (imports cg)
    base = os.path.join(ROOT, "data", "vendor", "dipam", "model.pt")
    sd = torch.load(base, map_location="cpu")
    with original_limits():
        pol = PTCGTransformer(**arch_from_state_dict(sd, heads=8))
        pol.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()})
    pol.freeze_tables()
    extend_model(pol)
    if state_path:
        pol.load_state_dict(torch.load(state_path, map_location="cpu"))
        pol.__dict__.pop("_frozen_tables", None)
        pol.freeze_tables()
    pol.eval()
    return pol


def is_val(path, frac):
    h = int(hashlib.md5(os.path.basename(path).encode()).hexdigest()[:8], 16)
    return (h % 10000) < frac * 10000


def remap_targets(rows, target):
    """The encoder masks duplicate options (e.g. two identical cards); a recorded pick of a
    duplicate is remapped to the visible option with identical features. Returns (target, keep)."""
    from dipam_ptcg.rl.buffers import OFFSETS
    from dipam_ptcg.rl.search_agent import STOP
    m0, m1 = OFFSETS["opt_mask"]
    i0, i1 = OFFSETS["opt_int"]
    f0, f1 = OFFSETS["opt_float"]
    n = len(target)
    mask = rows[:, m0:m1] > 0
    t = target.astype(np.int64).copy()
    keep = mask[np.arange(n), t]
    for r in np.where(~keep)[0]:
        if t[r] == STOP:
            continue
        oi = rows[r, i0:i1].reshape(m1 - m0, -1)
        of = rows[r, f0:f1].reshape(m1 - m0, -1)
        same = np.where(mask[r] & (oi == oi[t[r]]).all(1) & (of == of[t[r]]).all(1))[0]
        if len(same):
            t[r], keep[r] = same[0], True
    return t, keep


def stream(files, batch, buf_files, rng, keys=("rows", "target", "newv", "ctx"), winners_only=False):
    """Shuffled batches from a buffer of buf_files episodes at a time."""
    files = list(files)
    rng.shuffle(files)
    for i in range(0, len(files), buf_files):
        parts = [np.load(f) for f in files[i:i + buf_files]]
        data = {k: np.concatenate([p[k] for p in parts]) for k in keys + (("win",) if winners_only else ())}
        if winners_only:
            w = data.pop("win")
            data = {k: v[w] for k, v in data.items()}
        t, keep = remap_targets(data["rows"], data["target"])
        data["target"] = t
        data = {k: v[keep] for k, v in data.items()}
        idx = np.arange(len(data["target"]))
        rng.shuffle(idx)
        for j in range(0, len(idx), batch):
            b = idx[j:j + batch]
            yield {k: data[k][b] for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "derived", "bc"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["rows", "all"], default="rows")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr-rows", type=float, default=3e-3)
    ap.add_argument("--lr-body", type=float, default=2e-5)
    ap.add_argument("--kl", type=float, default=0.5)
    ap.add_argument("--val-frac", type=float, default=0.04)
    ap.add_argument("--buf-files", type=int, default=120)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--init", help="start from these fine-tuned weights (also the KL reference)")
    ap.add_argument("--winners-only", action="store_true", help="train only on decisions of the seat that won")
    a = ap.parse_args()

    import copy
    import torch
    import torch.nn.functional as F
    from ptcg.newcards import TRAINED_ATTACKS, TRAINED_CARDS

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device(a.device if a.device != "mps" or torch.backends.mps.is_available() else "cpu")
    files = sorted(glob.glob(os.path.join(a.data, "*.npz")))
    val = [f for f in files if is_val(f, a.val_frac)]
    train = [f for f in files if not is_val(f, a.val_frac)]
    print(f"{len(train)} train / {len(val)} val episodes, device {dev}", flush=True)

    pol = load_policy(a.init).to(dev)
    ref = copy.deepcopy(pol).to(dev).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    ref.__dict__.pop("_frozen_tables", None)  # a plain attribute: .to(dev) does not move it
    ref.freeze_tables()
    pol.__dict__.pop("_frozen_tables", None)  # rebuild card vectors every forward, with grad
    n_skill_old = 421 + 27

    row_params = [pol.card_id_emb.weight, pol.attack_id_emb.weight, pol.skill_id_emb.weight]
    first_new = {id(pol.card_id_emb.weight): TRAINED_CARDS, id(pol.attack_id_emb.weight): TRAINED_ATTACKS,
                 id(pol.skill_id_emb.weight): n_skill_old}

    def mask_old_rows(grad, start):
        g = grad.clone()
        g[:start] = 0
        return g

    for p in row_params:
        p.register_hook(lambda g, s=first_new[id(p)]: mask_old_rows(g, s))
    body = [p for p in pol.parameters() if all(p is not q for q in row_params)]
    for p in body:
        p.requires_grad_(a.mode == "all")
    groups = [{"params": row_params, "lr": a.lr_rows, "weight_decay": 0.0}]
    if a.mode == "all":
        groups.append({"params": body, "lr": a.lr_body, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)

    def step_loss(b, train_mode):
        x = torch.from_numpy(b["rows"].astype(np.float32)).to(dev)
        y = torch.from_numpy(b["target"].astype(np.int64)).to(dev)
        logits = pol.forward_eval(x)[0] if not train_mode else pol._core(x)["logits"]
        ce = F.cross_entropy(logits, y, reduction="none")
        with torch.no_grad():
            rl = ref._core(x)["logits"]
        lp, rp = F.log_softmax(logits, -1), F.softmax(rl, -1)
        kl = (rp * (torch.log(rp.clamp(min=1e-12)) - lp)).masked_fill(rp < 1e-12, 0).sum(-1)
        acc = (logits.argmax(-1) == y).float()
        ref_acc = (rl.argmax(-1) == y).float()
        return ce, kl, acc, ref_acc

    def evaluate():
        pol.eval()
        tot = {"n": 0, "ce": 0.0, "acc": 0.0, "ref": 0.0, "kl": 0.0, "n_new": 0, "acc_new": 0.0, "ref_new": 0.0}
        with torch.no_grad():
            for b in stream(val, 512, 200, random.Random(1), winners_only=a.winners_only):
                ce, kl, acc, ref_acc = step_loss(b, False)
                nv = torch.from_numpy(b["newv"]).to(dev)
                tot["n"] += len(acc)
                tot["ce"] += float(ce.sum())
                tot["kl"] += float(kl.sum())
                tot["acc"] += float(acc.sum())
                tot["ref"] += float(ref_acc.sum())
                tot["n_new"] += int(nv.sum())
                tot["acc_new"] += float(acc[nv].sum())
                tot["ref_new"] += float(ref_acc[nv].sum())
        n, nn = max(1, tot["n"]), max(1, tot["n_new"])
        return {"val_ce": tot["ce"] / n, "val_kl": tot["kl"] / n, "val_acc": tot["acc"] / n,
                "ref_acc": tot["ref"] / n, "val_acc_new": tot["acc_new"] / nn, "ref_acc_new": tot["ref_new"] / nn,
                "n": tot["n"]}

    print("start", json.dumps(evaluate()), flush=True)
    step, t0 = 0, time.time()
    full_epochs = int(np.ceil(a.epochs))
    for ep in range(full_epochs):
        use = train if ep < int(a.epochs) or a.epochs == int(a.epochs) else \
            train[: int(len(train) * (a.epochs - int(a.epochs)))]
        pol.train()
        for b in stream(use, a.batch, a.buf_files, rng, winners_only=a.winners_only):
            ce, kl, acc, _ = step_loss(b, True)
            loss = ce.mean() + a.kl * kl.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
            opt.step()
            step += 1
            if step % 200 == 0:
                print(f"step {step} loss {float(loss):.3f} ce {float(ce.mean()):.3f} kl {float(kl.mean()):.3f} "
                      f"acc {float(acc.mean()):.3f} {time.time() - t0:.0f}s", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        r = evaluate()
        print(f"epoch {ep + 1}", json.dumps(r), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in pol.state_dict().items()}, a.out)
        if a.max_steps and step >= a.max_steps:
            break
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
