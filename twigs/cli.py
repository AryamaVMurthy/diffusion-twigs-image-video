"""Cluster (Turing/Slurm) entry points mirroring the Modal functions, over configurable roots.

Roots: --data (holds cache/, coco/, edit/), --runs (outputs). HF_HOME must be set by the caller (scratch).
Each command uses exactly one GPU (CUDA_VISIBLE_DEVICES chooses it); run two commands to use two GPUs.
"""
import argparse
import glob
import json
import os

import torch


def _tf32():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def cmd_train(a):
    from twigs.config import TrainConfig
    from twigs.train.loop import Trainer
    _tf32()
    over = json.loads(a.overrides) if a.overrides else {}
    cfg = TrainConfig.load(a.config, **over)
    out = os.path.join(a.runs, "train", a.out)
    tr = Trainer(cfg, sorted(glob.glob(f"{a.data}/cache/train_*")), [f"{a.data}/cache/val"], out)
    if a.resume:
        tr.load(a.resume if a.resume.startswith("/") else os.path.join(out, a.resume))
    elif a.init:   # weights-only warm start (fresh optimizer/streams), e.g. from a slim checkpoint
        sd = torch.load(a.init, map_location="cpu", weights_only=True)
        tr.model.load_trainable_state_dict(sd["model"])
        print(f"[init] weights from {a.init} (step {sd.get('step')})", flush=True)
    tr.run(a.steps or cfg.steps, samples=not a.no_samples)


def cmd_experiment_eval(a):
    from twigs.eval import manifest as M
    from twigs.eval.run import Runner
    from twigs.eval.rescore_v2 import ref_m2f_maps, rescore
    from twigs.eval.evaluators import Evaluators
    from twigs.eval.v2 import Judge
    _tf32()
    splits = json.load(open(f"{a.data}/coco/splits.json"))
    ids = splits["splits"][a.split][:a.n_ids]
    ck = json.loads(a.ckpts)
    rows, sha = M.finalize(M.compare_rows(ids, list(ck), json.loads(a.subsets), a.cfg))
    base = os.path.join(a.runs, "eval", a.name)
    os.makedirs(base, exist_ok=True)
    json.dump(dict(rows=rows, sha256=sha, kind="compare", cfg=a.cfg, ckpts=ck), open(f"{base}/manifest.json", "w"))
    c = f"{a.data}/cache"
    r = Runner([f"{c}/val"], f"{c}/ref512", f"{c}/kid", base, splits, ck)
    r.run(rows)
    r.save(f"{base}/scores/shard_00")
    del r
    torch.cuda.empty_cache()
    ev = Evaluators(splits["seg_names"], splits["box_names"], "cuda", need=("seg", "clip"))
    ref_m2f_maps(ev, f"{c}/ref512", f"{c}/ref_m2f", ids)
    judge = Judge("cuda") if not a.no_vlm else None
    rescore([(base, tuple(ck))], f"{c}/ref512", f"{c}/ref_m2f", json.load(open(f"{c}/val/meta.json")),
            splits["seg_names"], ids, f"{base}/v2.csv", vlm_subsets=json.loads(a.vlm_subsets or a.subsets), judge=judge, ev=ev)


EDIT_CFG = dict(twig=False, lora_rank=32, lr_lora=1e-4, lr_new=3e-4, batch=32, steps=8000, warmup=200, p_empty=0.1,
                p_drop_src=0.05, twig_w=0.25, feedback_after=0.6, seed=0, ckpt_steps=[2000, 4000, 8000])


def cmd_edit_train(a):
    from twigs.edit.train import EditTrainer
    _tf32()
    cfg = dict(EDIT_CFG, **(json.loads(a.overrides) if a.overrides else {}))
    tr = EditTrainer(cfg, sorted(glob.glob(f"{a.data}/edit/train_*")), f"{a.data}/edit/test", os.path.join(a.runs, "edit", a.out))
    if a.init:
        tr.init_from(a.init)
        print(f"[init] weights from {a.init} (step {tr.step})", flush=True)
    tr.run()


def cmd_edit_eval(a):
    from twigs.edit.evaluate import run_edit_eval
    _tf32()
    splits = json.load(open(f"{a.data}/coco/splits.json"))
    run_edit_eval(json.loads(a.ckpts), f"{a.data}/edit/{a.test}", os.path.join(a.runs, "edit_eval", a.name), splits,
                  subsets=tuple(json.loads(a.subsets)), cfg_scale=a.cfg, n_pairs=a.n_pairs or None, baselines=not a.no_baselines)


def cmd_wan_data(a):
    """R4 data: raw videos -> 512 px train PNGs (verified pixel-identical on test pairs) + Wan VACE weights."""
    import numpy as np
    from PIL import Image
    from twigs.wan.data import fetch_videos, export_pngs, download_wan, key_of
    pairs = json.load(open(f"{a.data}/edit/pairs.json"))
    vroot = f"{a.data}/video"
    fetch_videos(vroot)
    chk = f"{a.data}/edit/_check_png"
    export_pngs(pairs["test"][:5] + pairs["davis"][:3], vroot, chk)
    for p in pairs["test"][:5] + pairs["davis"][:3]:
        k, ref = key_of(p), f"{a.data}/edit/{p['split']}/png"
        for suf in ("src", "tgt"):
            x, y = np.asarray(Image.open(f"{chk}/{k}_{suf}.png")), np.asarray(Image.open(f"{ref}/{k}_{suf}.png"))
            if not np.array_equal(x, y):
                raise SystemExit(f"re-export mismatch {k}_{suf}: max abs diff {np.abs(x.astype(int) - y).max()}")
        m0, m1 = np.load(f"{chk}/{k}_masks.npz"), np.load(f"{ref}/{k}_masks.npz")
        if not (np.array_equal(m0["src"], m1["src"]) and np.array_equal(m0["tgt"], m1["tgt"])):
            raise SystemExit(f"mask mismatch {k}")
    print("[wan-data] re-export of 8 test/davis pairs is pixel-identical", flush=True)
    export_pngs(pairs["train"], vroot, f"{a.data}/edit/train_png", workers=a.workers)
    n = len([f for f in os.listdir(f"{a.data}/edit/train_png") if f.endswith("_masks.npz")])
    print(f"[wan-data] train pngs: {n} / {len(pairs['train'])}", flush=True)
    if n != len(pairs["train"]):
        raise SystemExit("train export incomplete")
    print(f"[wan-data] wan weights at {download_wan()}", flush=True)


def cmd_wan_text(a):
    from twigs.wan.data import encode_texts
    pairs = json.load(open(f"{a.data}/edit/pairs.json"))
    print("[wan-text]", encode_texts(pairs["texts"], f"{a.data}/edit/wan_text.safetensors"), flush=True)


WAN_CFG = dict(lora_rank=32, lr=1e-4, batch=8, micro_batch=4, steps=3000, warmup=100, p_empty=0.1, p_drop_src=0.1, seed=0,
               ckpt_steps=[1000, 2000, 3000], workers=6, grad_ckpt=False, vae_bf16=True)


def cmd_kid_eval(a):
    from twigs.eval.run import sweep_kid
    splits = json.load(open(f"{a.data}/coco/splits.json"))
    sweep_kid(os.path.join(a.runs, "eval", a.name), f"{a.data}/cache/kid", splits, key=a.key)


def cmd_judge_real(a):
    import sys
    sys.argv = ["judge_real", a.scores, f"{a.data}/edit/{a.test}/png", a.out]
    import runpy
    runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "scripts", "judge_real.py"), run_name="__main__")


def cmd_presence_train(a):
    from twigs.train.presence import train_presence
    _tf32()
    train_presence(a.ckpt, a.data, os.path.join(a.runs, "train", a.out), steps=a.steps)


def cmd_twig_theory(a):
    from twigs.eval.twig_theory import measure
    _tf32()
    splits = json.load(open(f"{a.data}/coco/splits.json"))
    out = os.path.join(a.runs, "eval", a.name)
    os.makedirs(out, exist_ok=True)
    print(measure(a.ckpt, f"{a.data}/cache/val", splits["splits"][a.split][:a.n_ids], f"{out}/theory.csv"))


TWIG_CFG = dict(lora_rank=32, editor="", lr=1e-3, batch=8, steps=1000, val_every=250, p_empty=0.1, seed=0, workers=6, ch=96)


def cmd_wan_twig_train(a):
    from twigs.wan.twig import TwigTrainer
    _tf32()
    cfg = dict(TWIG_CFG, **(json.loads(a.overrides) if a.overrides else {}))
    assert cfg["editor"], "--overrides must set the frozen editor checkpoint ('editor')"
    TwigTrainer(cfg, a.data, os.path.join(a.runs, "wan", a.out)).run()


def cmd_wan_train(a):
    from twigs.wan.train import WanTrainer
    _tf32()
    cfg = dict(WAN_CFG, **(json.loads(a.overrides) if a.overrides else {}))
    tr = WanTrainer(cfg, a.data, os.path.join(a.runs, "wan", a.out))
    if a.smoke:   # memory / speed / gradient-flow check on a few steps
        import time
        tr._train = False   # smoke uses the test-pair PNGs (train PNGs may not be exported yet); gradients still flow
        tr.ed.tr.train()
        from torch.utils.data import DataLoader
        from twigs.edit.train import sample_present
        from twigs.train.loss import sample_t
        batch = next(iter(DataLoader(tr.vds, batch_size=cfg["micro_batch"], shuffle=False, num_workers=2)))
        n = len(batch[4])
        for k in range(3):
            torch.cuda.synchronize(); t0 = time.time()
            pres = sample_present(tr.val.t["has_pose"][batch[4]], tr.streams["mask"], 0.0)
            loss = tr.batch_loss(batch, pres, sample_t(n, tr.streams["t"]), torch.randn(n, 16, 2, 64, 64))
            loss.backward()
            gsum = sum(float(p.grad.abs().sum()) for p in tr.params if p.grad is not None)
            nz = sum(1 for p in tr.params if p.grad is not None and p.grad.abs().sum() > 0)
            torch.cuda.synchronize()
            print(f"[smoke] it={k} loss={loss.item():.4f} s={time.time() - t0:.2f} lora_grad_sum={gsum:.3e} "
                  f"nonzero={nz}/{len(tr.params)} vram={torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
            tr.opt.zero_grad(set_to_none=True)
        if nz == 0:
            raise SystemExit("no LoRA gradient")
        return
    tr.run()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--steps", type=int, default=0)
    t.add_argument("--overrides", default="")
    t.add_argument("--resume", default="")
    t.add_argument("--init", default="")
    t.add_argument("--no-samples", action="store_true")
    e = sub.add_parser("experiment_eval")
    e.add_argument("--name", required=True)
    e.add_argument("--ckpts", required=True)
    e.add_argument("--split", default="pilot")
    e.add_argument("--n-ids", type=int, default=50)
    e.add_argument("--subsets", default="[1, 2, 4, 8, 3, 5, 15]")
    e.add_argument("--cfg", type=float, default=3.0)
    e.add_argument("--no-vlm", action="store_true")
    e.add_argument("--vlm-subsets", default="")
    et = sub.add_parser("edit_train")
    et.add_argument("--out", required=True)
    et.add_argument("--overrides", default="")
    et.add_argument("--init", default="")
    ee = sub.add_parser("edit_eval")
    ee.add_argument("--name", required=True)
    ee.add_argument("--ckpts", required=True)
    ee.add_argument("--test", default="test")
    ee.add_argument("--subsets", default="[1, 2, 4, 8, 9, 15]")
    ee.add_argument("--cfg", type=float, default=2.0)
    ee.add_argument("--n-pairs", type=int, default=0)
    ee.add_argument("--no-baselines", action="store_true")
    sub.add_parser("wan_text")
    kd = sub.add_parser("kid_eval")
    kd.add_argument("--name", required=True)
    kd.add_argument("--key", default="variant", choices=["variant", "variant+subset"])
    jr = sub.add_parser("judge_real")
    jr.add_argument("--scores", required=True)
    jr.add_argument("--out", required=True)
    jr.add_argument("--test", default="test")
    pt = sub.add_parser("presence_train")
    pt.add_argument("--ckpt", required=True)
    pt.add_argument("--out", required=True)
    pt.add_argument("--steps", type=int, default=2000)
    th = sub.add_parser("twig_theory")
    th.add_argument("--ckpt", required=True)
    th.add_argument("--name", required=True)
    th.add_argument("--split", default="reserve")
    th.add_argument("--n-ids", type=int, default=96)
    wtw = sub.add_parser("wan_twig_train")
    wtw.add_argument("--out", required=True)
    wtw.add_argument("--overrides", default="")
    wt = sub.add_parser("wan_train")
    wt.add_argument("--out", required=True)
    wt.add_argument("--overrides", default="")
    wt.add_argument("--smoke", action="store_true")
    wd = sub.add_parser("wan_data")
    wd.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    {"train": cmd_train, "experiment_eval": cmd_experiment_eval, "edit_train": cmd_edit_train, "edit_eval": cmd_edit_eval,
     "wan_data": cmd_wan_data, "wan_text": cmd_wan_text, "wan_train": cmd_wan_train,
     "wan_twig_train": cmd_wan_twig_train, "twig_theory": cmd_twig_theory,
     "presence_train": cmd_presence_train, "kid_eval": cmd_kid_eval, "judge_real": cmd_judge_real}[a.cmd](a)


if __name__ == "__main__":
    main()
