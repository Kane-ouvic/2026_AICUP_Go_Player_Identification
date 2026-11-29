"""Stage 2: fine-tune KataGo HumanSL b18c384nbt-humanv0 with in-domain 10-class rank conditioning.

Class c is fed to the (fine-tuned) metadata encoder as the KataGo rank profile mapping[c] (data/mapping.json).
Loss: played-move cross entropy of the main policy head (channel 0) over legal moves; target-side rows
weight 1, opponent-side rows (HD0 games only) weight ``w_opp``. Norm layers stay in eval mode.
Random dihedral symmetry per row. AdamW, linear warmup, cosine to ``lr_floor`` x peak.
Every ``eval_every`` epochs (and at step 0 = Z0 baseline): val 600 questions (T2-4 150 players) MLE utility.

torchrun --standalone --nproc_per_node=G train_ft.py --config CFG --out RUN_DIR [--smoke]
Resumes from RUN_DIR/last.pt.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401,E402  (puts the repository's src/* folders on sys.path)
import gopaths as GP  # noqa: E402
import kgfeat as K  # noqa: E402
import hsl_model as H  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

WORK = GP.path("rank_work")
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
E1 = math.exp(-1)
FP16_FALLBACKS = [0]


# ------------------------------------------------------------------ helpers
def sym_tables():
    """For k in 0..7: plane transform and move remap so that (T_k(planes), MOVE[k][m]) is consistent."""
    grid = np.arange(361).reshape(19, 19)
    out = np.zeros((8, 362), np.int64)
    for k in range(8):
        g = np.rot90(grid, k % 4)
        if k >= 4:
            g = g[:, ::-1]
        g = np.ascontiguousarray(g).ravel()          # new pos p holds old pos g[p]
        inv = np.empty(362, np.int64)
        inv[g] = np.arange(361)
        inv[361] = 361
        out[k] = inv
    return out


def apply_sym(x: torch.Tensor, k: int) -> torch.Tensor:
    x = torch.rot90(x, k % 4, dims=(2, 3))
    if k >= 4:
        x = torch.flip(x, dims=(3,))
    return x


def utility(t, p):
    d = abs(int(t) - int(p))
    return 1.0 if d == 0 else E1 if d == 1 else 0.0


def bayes_pred(logpost):
    z = np.asarray(logpost, np.float64)
    p = np.exp(z - z.max())
    p /= p.sum()
    s = p.copy()
    s[1:] += E1 * p[:-1]
    s[:-1] += E1 * p[1:]
    return int(s.argmax())


def lr_at(step, total, cfg):
    warm = max(1, int(cfg["warmup_frac"] * total))
    if step < warm:
        return cfg["lr"] * (step + 1) / warm
    t = (step - warm) / max(total - warm, 1)
    floor = cfg["lr_floor_frac"]
    return cfg["lr"] * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def load_rows(paths, allowed=None):
    """Concatenate shard rows; with ``allowed`` (bool per games.npz row) keep only rows of allowed games."""
    keys = ("bin", "glob", "move", "cls", "is_target", "hd")
    parts = {k: [] for k in keys}
    for p in paths:
        with np.load(p) as z:
            sel = None if allowed is None else allowed[z["game"]]
            for k in keys:
                parts[k].append(z[k] if sel is None else z[k][sel])
    return {k: np.concatenate(v) for k, v in parts.items()}


# ------------------------------------------------------------------ eval
class ValSet:
    def __init__(self, rank, world, limit=0):
        z = np.load(WORK / "val" / "val_rows.npz")
        sel = np.arange(rank, limit or len(z["move"]), world)
        self.bin = z["bin"][sel]
        self.glob = z["glob"][sel]
        self.move = z["move"][sel].astype(np.int64)
        self.slot = z["slot"][sel].astype(np.int64)
        self.n_games = int(z["n_games"])
        q = json.loads((WORK / "data" / "val_questions.json").read_text())
        self.questions = q["questions"]


@torch.no_grad()
def evaluate(model, val: ValSet, meta_tab: torch.Tensor, dev, batch=1024):
    model.eval()
    sums = torch.zeros(val.n_games, 10, dtype=torch.float64, device=dev)
    counts = torch.zeros(val.n_games, dtype=torch.float64, device=dev)
    for s in range(0, len(val.move), batch):
        xb = H.unpack_bits_torch(torch.from_numpy(val.bin[s:s + batch]).to(dev))
        gb = torch.from_numpy(val.glob[s:s + batch]).to(dev)
        mv = torch.from_numpy(val.move[s:s + batch]).to(dev)
        sl = torch.from_numpy(val.slot[s:s + batch]).to(dev)
        legal = H.legal_mask_torch(xb)
        cols = []
        for c in range(10):
            meta = meta_tab[c].expand(xb.shape[0], -1)
            with torch.autocast("cuda", dtype=torch.float16):  # eval in fp16 (gate: max 0.0097 vs engine)
                logits = H.policy_forward(model, xb, gb, meta)[:, H.POLICY_MAIN]
            lp = H.masked_log_softmax(logits, legal).gather(1, mv.view(-1, 1)).squeeze(1)
            if not torch.isfinite(lp).all():  # fp16 overflow guard -> bf16 for this batch
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = H.policy_forward(model, xb, gb, meta)[:, H.POLICY_MAIN]
                lp = H.masked_log_softmax(logits, legal).gather(1, mv.view(-1, 1)).squeeze(1)
                FP16_FALLBACKS[0] += 1
            cols.append(lp.double())
        sums.index_add_(0, sl, torch.stack(cols, 1))
        counts.index_add_(0, sl, torch.ones_like(sl, dtype=torch.float64))
    if dist.is_initialized():
        dist.all_reduce(sums)
        dist.all_reduce(counts)
    sums = sums.cpu().numpy()
    counts = counts.cpu().numpy()
    res = {"mle": [], "bayes": [], "by_stratum": {}, "nll": []}
    for q in val.questions:
        ll = sums[q["game_slots"]].sum(0)
        true = RANKS.index(q["rank"])
        u_mle = utility(true, int(np.argmax(ll)))
        u_bayes = utility(true, bayes_pred(ll))
        res["mle"].append(u_mle)
        res["bayes"].append(u_bayes)
        res["by_stratum"].setdefault(q["stratum"], []).append(u_mle)
        res["nll"].append(-ll[true] / max(counts[q["game_slots"]].sum(), 1.0))
    return {"target_nll_true_rank": float(np.mean(res["nll"])), "mle_utility": float(np.mean(res["mle"])), "bayes_utility_uniform_prior": float(np.mean(res["bayes"])),
            "mle_by_stratum": {k: float(np.mean(v)) for k, v in sorted(res["by_stratum"].items())},
            "questions": len(val.questions), "fp16_fallback_batches_rank0": FP16_FALLBACKS[0],
            "nonfinite_game_sums": int((~np.isfinite(sums)).sum())}, sums


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        import datetime as _dt
        dist.init_process_group("nccl", timeout=_dt.timedelta(hours=3))
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.manual_seed(cfg["seed"] + rank)
    torch.backends.cudnn.benchmark = True
    args.out.mkdir(parents=True, exist_ok=True)

    mapping = json.loads((WORK / "data" / "mapping.json").read_text())["mapping"]
    meta_tab = torch.from_numpy(H.meta_table(mapping)).to(dev)          # (10,192)
    files = sorted(glob.glob(str(WORK / "train_rows" / "shard_*.npz")))
    if not files:
        raise SystemExit("no training rows")
    mine = files[rank::world]
    if args.smoke:
        mine = mine[:1]
    allowed = None
    if cfg.get("allowed_npz"):
        with np.load(WORK / cfg["allowed_npz"]) as z:  # relative to the rank-feature work folder
            allowed = z[cfg["allowed_key"]].astype(bool)
    data = load_rows(mine, allowed)
    n_local = len(data["move"])
    weight_np = np.where(data["is_target"], 1.0, cfg["w_opp"]).astype(np.float32)
    keep = weight_np > 0
    if not keep.all():
        data = {k: v[keep] for k, v in data.items()}
        weight_np = weight_np[keep]
        n_local = len(data["move"])
    bsz = cfg["batch_per_gpu"]
    steps_local = torch.tensor([n_local // bsz], device=dev)
    if world > 1:
        dist.all_reduce(steps_local, op=dist.ReduceOp.MIN)
    steps_per_epoch = int(steps_local.item())
    if args.smoke:
        steps_per_epoch = 2
    total = int(steps_per_epoch * cfg["epochs"])
    eval_every = max(1, int(round(steps_per_epoch * cfg["eval_every_epochs"])))

    state, mode = H.read_checkpoint(verify=(rank == 0))
    model = H.build_model(state, cfg["which"]).to(dev)
    del state
    used = ("conv_spatial.", "linear_global.", "metadata_encoder.", "blocks.", "norm_trunkfinal.", "policy_head.")
    for name, p in model.named_parameters():
        if not name.startswith(used):  # value head / intermediate heads: not in policy_forward
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], betas=(0.9, 0.999), weight_decay=cfg["weight_decay"])
    start_step = 0
    resume = args.out / "last.pt"
    if resume.exists() and not args.smoke:
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start_step = int(ck["step"])
    model.eval()  # norm layers use running statistics throughout
    net = PolicyNet(model)
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else net
    sym_move = torch.from_numpy(sym_tables()).to(dev)
    val = ValSet(rank, world, limit=4000 if args.smoke else 0)
    if rank == 0:
        (args.out / "config.json").write_text(json.dumps(dict(cfg, mapping=mapping, rows_rank0=n_local,
                                                              steps_per_epoch=steps_per_epoch, total_steps=total,
                                                              world=world, ckpt_load_mode=mode), indent=2) + "\n")
        print(json.dumps({"rows_rank0": n_local, "steps_per_epoch": steps_per_epoch, "total": total,
                          "eval_every": eval_every, "start_step": start_step}), flush=True)

    def do_eval(step):
        res, sums = evaluate(model, val, meta_tab, dev)
        if rank == 0:
            res["step"] = step
            res["epoch"] = step / steps_per_epoch
            (args.out / f"eval_step{step:06d}.json").write_text(json.dumps(res) + "\n")
            np.save(args.out / f"val_game_sums_step{step:06d}.npy", sums)
            print(json.dumps({"eval": res}), flush=True)
        return res

    if start_step == 0:
        do_eval(0)

    rng = np.random.default_rng([cfg["seed"], rank])
    t0 = time.time()
    step = start_step
    loss_acc = torch.zeros((), device=dev, dtype=torch.float64)
    wacc = torch.zeros((), device=dev, dtype=torch.float64)
    while step < total:
        epoch = step // steps_per_epoch
        perm = np.random.default_rng([cfg["seed"], rank, epoch]).permutation(len(data["move"]))
        for i in range(step % steps_per_epoch, steps_per_epoch):
            if step >= total:
                break
            idx = np.sort(perm[i * bsz:(i + 1) * bsz])
            xb = H.unpack_bits_torch(torch.from_numpy(data["bin"][idx]).to(dev, non_blocking=True))
            gb = torch.from_numpy(data["glob"][idx]).to(dev, non_blocking=True)
            mv = torch.from_numpy(data["move"][idx].astype(np.int64)).to(dev, non_blocking=True)
            cl = torch.from_numpy(data["cls"][idx].astype(np.int64)).to(dev, non_blocking=True)
            wt = torch.from_numpy(weight_np[idx]).to(dev, non_blocking=True)
            if cfg.get("symmetry", True):
                ks = torch.from_numpy(rng.integers(0, 8, size=len(idx))).to(dev)
                xs = torch.empty_like(xb)
                for k in range(8):
                    sel = (ks == k).nonzero().squeeze(1)
                    if sel.numel():
                        xs[sel] = apply_sym(xb[sel], k)
                mv = sym_move[ks, mv]
                xb = xs
            legal = H.legal_mask_torch(xb)
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, cfg)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp(xb, gb, meta_tab[cl])
            lp = H.masked_log_softmax(logits[:, H.POLICY_MAIN], legal).gather(1, mv.view(-1, 1)).squeeze(1)
            loss = -(lp * wt).sum() / wt.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            opt.step()
            step += 1
            loss_acc += loss.detach().double() * wt.sum().double()
            wacc += wt.sum().double()
            if rank == 0 and (step % cfg.get("log_every", 100) == 0 or args.smoke):
                print(json.dumps({"step": step, "epoch": round(step / steps_per_epoch, 3),
                                  "loss": round(float(loss_acc / wacc), 5), "lr": lr_at(step, total, cfg),
                                  "sec": round(time.time() - t0, 1)}), flush=True)
                loss_acc.zero_()
                wacc.zero_()
            if not args.smoke and (step % eval_every == 0 or step == total):
                if rank == 0:
                    ck = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step}
                    tmp = args.out / "last.pt.partial"
                    torch.save(ck, tmp)
                    tmp.replace(args.out / "last.pt")
                    torch.save({"model": model.state_dict(), "step": step, "mapping": mapping},
                               args.out / f"model_step{step:06d}.pt")
                if world > 1:
                    dist.barrier()
                do_eval(step)
    if args.smoke and rank == 0:
        print(json.dumps({"smoke": True, "steps": step, "world": world}), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


class PolicyNet(torch.nn.Module):
    """Policy-only forward of a KataGo Model, so DDP sees exactly the parameters that get gradients."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, g, meta):
        return H.policy_forward(self.m, x, g, meta)


if __name__ == "__main__":
    main()
