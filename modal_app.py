"""Modal entrypoints for every stage of the Image Twigs Stage-1 plan."""
import json
import os

import modal

app = modal.App("image-twigs")
hf_vol = modal.Volume.from_name("twigs-hf-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("twigs-data", create_if_missing=True)
runs_vol = modal.Volume.from_name("twigs-runs", create_if_missing=True)
VOLS = {"/hf": hf_vol, "/data": data_vol, "/runs": runs_vol}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("wget", "unzip", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.15.0", "torchvision==0.29.2", "diffusers==0.43.0", "transformers==5.24.1", "peft==0.22.0",
        "accelerate==1.16.0", "safetensors==0.8.0", "scipy==1.18.1", "numpy==2.5.4", "pandas==3.1.1",
        "pillow==13.0.0", "pyyaml==6.0.4", "sentencepiece==0.2.3", "huggingface-hub==2.4.0", "torch-fidelity",
        "matplotlib", "pytest", "protobuf",
    )
    .pip_install("lpips==0.1.4", "torchmetrics")
    .env({"HF_HOME": "/hf", "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("configs", "/root/configs")
    .add_local_dir("tests", "/root/tests")
    .add_local_python_source("twigs")
)

DEV = dict(image=image, gpu="A10G", cpu=4, memory=24576, volumes=VOLS)
PROD = dict(image=image, gpu="H100!", cpu=4, memory=24576, volumes=VOLS)
CPU = dict(image=image, cpu=4, memory=16384, volumes=VOLS)

COCO = "/data/coco"
CACHE = "/data/cache"


def _commit():
    runs_vol.commit()


# ---------------------------------------------------------------------------------------------- env
def _env_report():
    import inspect
    import subprocess
    import torch, diffusers, transformers, peft
    from diffusers import SanaTransformer2DModel
    out = dict(torch=torch.__version__, cuda=torch.version.cuda, diffusers=diffusers.__version__,
               transformers=transformers.__version__, peft=peft.__version__,
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else None,
               cbs="controlnet_block_samples" in inspect.signature(SanaTransformer2DModel.forward).parameters)
    out["smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip()
    return out


@app.function(**DEV, timeout=3600)
def env_check(download=True):
    out = _env_report()
    assert out["cbs"], "diffusers lacks controlnet_block_samples"
    if download:
        from huggingface_hub import snapshot_download
        from twigs.constants import SANA_REPO
        from twigs.eval.evaluators import M2F, DETR, DEPTHPRO, CLIP
        snapshot_download(SANA_REPO, allow_patterns=["*.json", "tokenizer/*", "*/diffusion_pytorch_model.safetensors",
                                                     "text_encoder/model-0000*-of-00002.safetensors", "text_encoder/*.json"])
        for r in (M2F, DEPTHPRO, CLIP, "depth-anything/Depth-Anything-V2-Small-hf"):
            snapshot_download(r, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
        snapshot_download(DETR, revision="no_timm", allow_patterns=["*.json", "*.safetensors", "*.bin"])
        hf_vol.commit()
    print(json.dumps(out, indent=1))
    return out


@app.function(**PROD, timeout=600)
def env_check_prod():
    out = _env_report()
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------------------------- data
@app.function(image=image, cpu=2, memory=32768, volumes=VOLS, timeout=4 * 3600)
def prepare_coco(n_train=15000, n_val=700, n_kid=1000):
    from twigs.data.coco import prepare
    out = prepare(COCO, n_train, n_val, n_kid)
    data_vol.commit()
    print(out)
    return out


@app.function(**DEV, timeout=3 * 3600)
def preprocess(split: str, start: int, end: int, shard: str, n_caps: int):
    import torch
    from twigs.data.preprocess import run_shard
    data_vol.reload()
    recs = json.load(open(f"{COCO}/meta_{split}.json"))[start:end]
    ref = f"{CACHE}/ref512" if split == "val" else None
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    out = run_shard(COCO, f"{CACHE}/{shard}", split, recs, n_caps, ref512_dir=ref)
    data_vol.commit()
    print(out)
    return out


@app.function(**CPU, timeout=3600)
def kid_crops():
    from twigs.data.preprocess import save_kid_crops
    data_vol.reload()
    save_kid_crops(COCO, json.load(open(f"{COCO}/meta_kid.json")), f"{CACHE}/kid")
    data_vol.commit()
    return len(os.listdir(f"{CACHE}/kid"))


@app.function(**CPU, timeout=1800)
def alignment_sheet(n_train=12, n_val=6):
    """Overlay seg/boxes/depth from the cache on the decoded-free RGB crops (and cached refs)."""
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from twigs.data.store import Store
    data_vol.reload()
    out = "/runs/checks/alignment"
    os.makedirs(out, exist_ok=True)
    st = Store([f"{CACHE}/val"], pin=False)
    pal = np.random.default_rng(0).integers(0, 255, (256, 3)).astype(np.uint8)
    tiles = []
    for iid in st.t["image_id"][:n_val].tolist():
        z = np.load(f"{CACHE}/ref512/{iid}.npz")
        rgb = np.asarray(Image.open(f"{CACHE}/ref512/{iid}.png").convert("RGB"))
        seg = pal[z["seg_cls512"]]
        a = Image.fromarray((0.5 * rgb + 0.5 * seg).astype(np.uint8))
        d = ImageDraw.Draw(a)
        for (x1, y1, x2, y2) in z["boxes"].tolist():
            d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        dep = (z["depth512"].astype(np.float32) * 255).astype(np.uint8)
        r = st.id2row[iid]
        frac16 = st.t["seg_frac"][r].float().argmax(0).numpy()
        seg16 = Image.fromarray(pal[frac16]).resize((512, 512), Image.NEAREST)
        occ = st.t["box_occ"][r].float().amax(0).numpy()
        occ16 = Image.fromarray((occ * 255).astype(np.uint8)).resize((512, 512), Image.NEAREST).convert("RGB")
        tiles.append(np.concatenate([np.asarray(a), np.stack([dep] * 3, -1), np.asarray(seg16), np.asarray(occ16)], 1))
    Image.fromarray(np.concatenate(tiles, 0)).resize((1024, 256 * len(tiles))).save(f"{out}/val_alignment.jpg", quality=85)
    _commit()
    return out


# ---------------------------------------------------------------------------------------------- GPU checks
@app.function(**DEV, timeout=3600)
def gpu_checks():
    """Plan Tasks 1.2-1.4, 3.3: real-weights equivalence, compaction, sampler vs pipeline, VAE round trip."""
    import inspect
    import numpy as np
    import torch
    from diffusers import SanaPipeline, FlowMatchEulerDiscreteScheduler, DPMSolverMultistepScheduler
    from PIL import Image
    from twigs.constants import SANA_REPO, VAE_SCALE, TWIGS, CH
    from twigs.model.sana import add_lora, param_counts
    from twigs.model.twig_model import TwigModel
    from twigs.sample.sample import sample
    from twigs.data.masking import null_conditions
    data_vol.reload()
    torch.set_grad_enabled(False)
    res = {}
    dev = "cuda"
    pipe = SanaPipeline.from_pretrained(SANA_REPO, torch_dtype=torch.bfloat16).to(dev)
    res["text_encoder_dtype"] = str(pipe.text_encoder.dtype)
    res["transformer_dtype"] = str(pipe.transformer.dtype)
    pipe.vae.to(torch.float32)
    chi = inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
    prompts = ["a red double-decker bus parked on a city street", "two dogs playing with a frisbee in a park",
               "a plate of pasta with tomatoes and basil", "a man riding a surfboard on a large wave"]
    # --- 1.3 compaction is lossless
    e, m, ne, nm = pipe.encode_prompt(prompts, do_classifier_free_guidance=True, negative_prompt="", device=dev,
                                      max_sequence_length=300, complex_human_instruction=chi)
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()
    tr = pipe.transformer
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4, 32, 16, 16, generator=g).to(dev, torch.bfloat16)
    t = torch.full((4,), 500.0, device=dev)
    with torch.no_grad():
        full = tr(z, encoder_hidden_states=e, encoder_attention_mask=m, timestep=t, return_dict=False)[0]
        L = int(m.sum(1).max())
        ce = torch.zeros(4, L, e.shape[-1], device=dev, dtype=e.dtype)
        cm = torch.zeros(4, L, device=dev, dtype=m.dtype)
        for i in range(4):
            v = e[i][m[i].bool()]
            ce[i, :len(v)] = v
            cm[i, :len(v)] = 1
        comp = tr(z, encoder_hidden_states=ce, encoder_attention_mask=cm, timestep=t, return_dict=False)[0]
    res["text_valid_tokens"] = m.sum(1).tolist()
    res["null_valid_tokens"] = nm.sum(1).tolist()
    res["compaction_maxdiff"] = (full.float() - comp.float()).abs().max().item()
    res["compaction_rel"] = ((full.float() - comp.float()).norm() / full.float().norm()).item()
    # --- 3.3 zero-init equivalence with LoRA + adapters on the real model
    add_lora(tr)
    model = TwigModel(tr, "C").to(dev)
    for mod in model.new_modules():
        mod.float()
    tw = {mm: torch.randn(4, CH[mm], 16, 16, device=dev) for mm in TWIGS}
    cond = {mm: (torch.rand(4, CH[mm], 64, 64, device=dev), torch.ones(4, 1, 64, 64, device=dev), torch.ones(4, device=dev)) for mm in TWIGS}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = tr(z, encoder_hidden_states=ce, encoder_attention_mask=cm, timestep=t, return_dict=False)[0]
        out, _ = model(z, tw, t / 1000.0, ce, cm, cond)
    res["zero_init_equal"] = bool(torch.equal(ref, out))
    res["zero_init_maxdiff"] = (ref.float() - out.float()).abs().max().item()
    res["param_counts_C"] = param_counts(model)
    # --- 1.2 sampler matches pipeline (vanilla Sana == untrained variant A; CFG 4.5 via null text)
    vanilla = TwigModel(tr, "A")
    vanilla.fixed_enc.to(dev)
    vanilla.to_hidden.to(dev)
    vanilla.inject.to(dev)
    null_text = (ne[:, :int(nm.sum(1).max())], nm[:, :int(nm.sum(1).max())])
    zcond = null_conditions(cond)
    for solver, sched in (("dpm2m", DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)),
                          ("euler", FlowMatchEulerDiscreteScheduler(shift=3.0))):
        pipe.scheduler = sched
        lat0 = torch.randn(4, 32, 16, 16, generator=torch.Generator().manual_seed(1))
        ref_lat = pipe(prompt_embeds=e, prompt_attention_mask=m, negative_prompt=None, negative_prompt_embeds=ne, negative_prompt_attention_mask=nm,
                       latents=lat0.to(dev, torch.bfloat16), num_inference_steps=20, guidance_scale=4.5, output_type="latent").images
        z_end, _ = sample(vanilla, zcond, (ce, cm), {"rgb": lat0.to(dev)}, solver=solver, n_steps=20, cfg_scale=4.5,
                          null_cond=zcond, null_text=null_text)
        z_end = z_end["rgb"]
        res[f"sampler_{solver}_rel"] = ((z_end - ref_lat.float()).norm() / ref_lat.float().norm()).item()
        img = pipe.vae.decode(z_end / VAE_SCALE).sample.clamp(-1, 1)
        os.makedirs("/runs/checks", exist_ok=True)
        grid = ((torch.cat(list(img), 2) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(grid).save(f"/runs/checks/sana_{solver}_cfg4.5.jpg", quality=90)
    # --- 1.4 VAE round trip on cached val crops (if present)
    if os.path.isdir(f"{CACHE}/ref512"):
        files = sorted(f for f in os.listdir(f"{CACHE}/ref512") if f.endswith(".png"))[:10]
        x = torch.stack([torch.from_numpy(np.asarray(Image.open(f"{CACHE}/ref512/{f}").convert("RGB")).copy()) for f in files])
        x = x.permute(0, 3, 1, 2).float().to(dev) / 127.5 - 1
        with torch.no_grad():
            rec = torch.cat([pipe.vae.decode(pipe.vae.encode(x[i:i + 5]).latent).sample for i in range(0, len(x), 5)])
            lat = torch.cat([pipe.vae.encode(x[i:i + 5]).latent * VAE_SCALE for i in range(0, len(x), 5)])
        mse = ((rec.clamp(-1, 1) - x) / 2).pow(2).flatten(1).mean(1)
        res["vae_psnr_mean"] = (10 * torch.log10(1 / mse)).mean().item()
        res["latent_std"] = lat.std().item()
        res["latent_mean"] = lat.mean().item()
    print(json.dumps(res, indent=1))
    os.makedirs("/runs/checks", exist_ok=True)
    json.dump(res, open("/runs/checks/gpu_checks.json", "w"), indent=1)
    _commit()
    return res


# ---------------------------------------------------------------------------------------------- train
def _train(config: str, out: str, steps=0, overrides="", resume="", samples=True, ckpt_steps=""):
    import glob
    import torch
    from twigs.config import TrainConfig
    from twigs.train.loop import Trainer
    data_vol.reload()
    runs_vol.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cfg = TrainConfig.load(f"/root/configs/{config}.yaml", **(json.loads(overrides) if overrides else {}))
    ckpt_steps = json.loads(ckpt_steps) if ckpt_steps else None
    out_dir = f"/runs/train/{out}"
    tr = Trainer(cfg, sorted(glob.glob(f"{CACHE}/train_*")), [f"{CACHE}/val"], out_dir)
    if resume:
        tr.load(resume if resume.startswith("/") else f"{out_dir}/{resume}")
        print("[resume] step", tr.step, flush=True)
    elapsed = tr.run(steps or cfg.steps, commit=_commit, ckpt_steps=ckpt_steps, samples=samples)
    _commit()
    return dict(out=out_dir, step=tr.step, elapsed=elapsed)


@app.function(**DEV, timeout=3 * 3600)
def train_dev(config: str, out: str, steps: int = 0, overrides: str = "", resume: str = "",
              samples: bool = True, ckpt_steps: str = ""):
    return _train(config, out, steps, overrides, resume, samples, ckpt_steps)


@app.function(**PROD, timeout=2 * 3600, max_containers=3)
def train_prod(config: str, out: str, steps: int = 0, overrides: str = "", resume: str = "",
               samples: bool = True, ckpt_steps: str = ""):
    return _train(config, out, steps, overrides, resume, samples, ckpt_steps)


# ---------------------------------------------------------------------------------------------- eval
def _eval_shard(name: str, k: int, n: int, ckpts: str):
    ckpts = json.loads(ckpts) if ckpts else {}
    import torch
    from twigs.eval.manifest import shard
    from twigs.eval.run import Runner
    data_vol.reload()
    runs_vol.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    base = f"/runs/eval/{name}"
    rows = json.load(open(f"{base}/manifest.json"))["rows"]
    mine = shard(rows, n, k)
    splits = json.load(open(f"{COCO}/splits.json"))
    r = Runner([f"{CACHE}/val"], f"{CACHE}/ref512", f"{CACHE}/kid", base, splits, ckpts)
    r.run(mine)
    r.save(f"{base}/scores/shard_{k:02d}")
    _commit()
    return len(mine)


@app.function(**DEV, timeout=3 * 3600, max_containers=4)
def eval_dev(name: str, k: int, n: int, ckpts: str):
    return _eval_shard(name, k, n, ckpts)


@app.function(**PROD, timeout=2 * 3600, max_containers=4)
def eval_prod(name: str, k: int, n: int, ckpts: str):
    return _eval_shard(name, k, n, ckpts)


@app.function(**DEV, timeout=3600)
def rescore_depth(name: str):
    from twigs.eval.run import rescore_depth as rd
    data_vol.reload()
    runs_vol.reload()
    rd(f"/runs/eval/{name}", f"{CACHE}/ref512", json.load(open(f"{COCO}/splits.json")))
    _commit()


@app.function(**DEV, timeout=3600)
def sweep_kid(name: str):
    from twigs.eval.run import sweep_kid as sk
    data_vol.reload()
    runs_vol.reload()
    res = sk(f"/runs/eval/{name}", f"{CACHE}/kid", json.load(open(f"{COCO}/splits.json")))
    _commit()
    print(json.dumps(res))


@app.function(**CPU, timeout=1800)
def freeze(name: str, ckpts: str):
    """Hash checkpoints, manifest, splits and evaluator revisions before any test generation (Task 7.4)."""
    import hashlib
    from huggingface_hub import scan_cache_dir
    runs_vol.reload()
    data_vol.reload()
    sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
    ck = json.loads(ckpts)
    out = dict(ckpts={k: dict(path=v, sha256=sha(v)) for k, v in ck.items()},
               manifest_sha256=json.load(open(f"/runs/eval/{name}/manifest.json"))["sha256"],
               manifest_cfg=json.load(open(f"/runs/eval/{name}/manifest.json"))["cfg"],
               splits_sha256=sha(f"{COCO}/splits.json"),
               hf_revisions={r.repo_id: sorted(x.commit_hash for x in r.revisions) for r in scan_cache_dir("/hf/hub").repos})
    json.dump(out, open(f"/runs/eval/{name}/freeze.json", "w"), indent=1)
    _commit()
    print(json.dumps(out))
    return out


@app.function(**CPU, timeout=1800)
def pack(paths: str, out: str):
    """Zip a JSON list of /runs-relative paths (missing ones are skipped) into /runs/<out>."""
    import zipfile
    runs_vol.reload()
    data_vol.reload()
    lst = json.loads(paths)
    n = 0
    with zipfile.ZipFile(f"/runs/{out}", "w", zipfile.ZIP_STORED) as z:
        for p in lst:
            full = p if p.startswith("/") else f"/runs/{p}"
            if os.path.exists(full):
                z.write(full, p.lstrip("/"))
                n += 1
    _commit()
    print(f"packed {n}/{len(lst)}")
    return n


@app.function(**DEV, timeout=3600)
def consistency(subsets: str = "[1, 3]"):
    """Agreement of each generated image with the model's OWN final twig maps vs another image's twigs vs GT."""
    from twigs.eval.consistency import run_consistency
    runs_vol.reload()
    data_vol.reload()
    out = run_consistency(json.loads(subsets), f"{CACHE}/ref512", json.load(open(f"{COCO}/splits.json")))
    _commit()
    return out


@app.function(**PROD, timeout=3 * 3600)
def eval_v2_rescore(part: int = 0, nparts: int = 1, validate: bool = True, n_ids: int = 100, val_n: int = 300, tag: str = ""):
    """R0: same-segmenter maps, judge validation, and v2 re-scoring of the saved v1 generations."""
    import torch
    from twigs.eval.evaluators import Evaluators
    from twigs.eval.rescore_v2 import ref_m2f_maps, validate_judge, rescore
    from twigs.eval.v2 import Judge
    from twigs.eval.manifest import fname
    data_vol.reload()
    runs_vol.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    splits = json.load(open(f"{COCO}/splits.json"))
    test = splits["splits"]["test"][:n_ids]
    ev = Evaluators(splits["seg_names"], splits["box_names"], "cuda", need=("seg", "clip"))
    m2f_dir = f"{CACHE}/ref_m2f"
    ref_m2f_maps(ev, f"{CACHE}/ref512", m2f_dir, test)
    data_vol.commit()
    judge = Judge("cuda")
    os.makedirs("/runs/v2", exist_ok=True)
    if validate and part == 0:
        rows = json.load(open("/runs/eval/main/manifest.json"))["rows"]
        gen = [f"/runs/eval/main/gen/{fname(r)}.png" for r in rows if r["group"] == "main" and r["variant"] == "A" and r["subset"] in (1, 3, 15, 2)]
        auroc, summ = validate_judge(judge, f"{CACHE}/kid", gen[::4], f"/runs/v2/judge_validation{tag}.csv", n=val_n)
        json.dump(dict(auroc=auroc, summary=summ.reset_index().to_dict("records")), open(f"/runs/v2/judge_validation{tag}.json", "w"), indent=1)
        print("[judge] AUROC real vs corrupted:", auroc, "\n", summ, flush=True)
        _commit()
    val_meta = json.load(open(f"{CACHE}/val/meta.json"))
    my = test[part::nparts]
    runs = [("/runs/eval/main", ("A", "B", "C", "real")), ("/runs/eval/followup", ("Bsg", "Csg"))]
    rescore(runs, f"{CACHE}/ref512", m2f_dir, val_meta, splits["seg_names"], my, f"/runs/v2/rescore{tag}_part{part}.csv", judge=judge, ev=ev)
    _commit()
    return part


@app.function(**DEV, timeout=3 * 3600)
def preprocess_hints(split: str, start: int, end: int, shard: str):
    import torch
    from twigs.data.preprocess import run_hints
    data_vol.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    recs = json.load(open(f"{COCO}/meta_{split}.json"))[start:end]
    out = run_hints(COCO, f"{CACHE}/{shard}", split, recs)
    data_vol.commit()
    print(out)
    return out


@app.local_entrypoint()
def run_hints_all(n_train: int = 15000):
    calls = [preprocess_hints.spawn("train", 0, n_train // 2, "train_0"),
             preprocess_hints.spawn("train", n_train // 2, n_train, "train_1"),
             preprocess_hints.spawn("val", 0, 700, "val")]
    for c in calls:
        print(c.get())


@app.function(**PROD, timeout=4 * 3600)
def experiment_eval(name: str, ckpts: str, split: str = "pilot", n_ids: int = 50, subsets: str = "[1, 2, 4, 8, 3, 5, 15]",
                    cfg: float = 3.0, vlm: bool = True):
    """Autoresearch harness: matched generation for each variant in `ckpts` + v1 metrics + v2 metrics/consistency."""
    import torch
    from twigs.eval import manifest as M
    from twigs.eval.run import Runner
    from twigs.eval.rescore_v2 import ref_m2f_maps, rescore
    from twigs.eval.v2 import Judge
    data_vol.reload()
    runs_vol.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    splits = json.load(open(f"{COCO}/splits.json"))
    ids = splits["splits"][split][:n_ids]
    ck = json.loads(ckpts)
    rows, sha = M.finalize(M.compare_rows(ids, list(ck), json.loads(subsets), cfg))
    base = f"/runs/eval/{name}"
    os.makedirs(base, exist_ok=True)
    json.dump(dict(rows=rows, sha256=sha, kind="compare", cfg=cfg, ckpts=ck), open(f"{base}/manifest.json", "w"))
    r = Runner([f"{CACHE}/val"], f"{CACHE}/ref512", f"{CACHE}/kid", base, splits, ck)
    r.run(rows)
    r.save(f"{base}/scores/shard_00")
    del r
    torch.cuda.empty_cache()
    from twigs.eval.evaluators import Evaluators
    ev = Evaluators(splits["seg_names"], splits["box_names"], "cuda", need=("seg", "clip"))
    ref_m2f_maps(ev, f"{CACHE}/ref512", f"{CACHE}/ref_m2f", ids)
    data_vol.commit()
    judge = Judge("cuda") if vlm else None
    rescore([(base, tuple(ck))], f"{CACHE}/ref512", f"{CACHE}/ref_m2f", json.load(open(f"{CACHE}/val/meta.json")),
            splits["seg_names"], ids, f"{base}/v2.csv", vlm_subsets=json.loads(subsets), judge=judge, ev=ev)
    _commit()
    return dict(name=name, n_rows=len(rows))


@app.function(image=image, cpu=4, memory=16384, volumes=VOLS, timeout=6 * 3600)
def download_video_data():
    """R3 data: YouTube-VOS 2019 train (HF mirror) + DAVIS 2017 trainval, extracted under /data/video."""
    import subprocess
    import tarfile
    import zipfile
    from huggingface_hub import hf_hub_download
    root = "/data/video"
    os.makedirs(root, exist_ok=True)
    if not os.path.isdir(f"{root}/ytvos/train"):
        p = hf_hub_download("yinloonga/YouTube_VOS_2019", "train.tar", repo_type="dataset", local_dir=f"{root}/_dl",
                            revision="7a0eb80c729b0dbbceaea15950e86ed606ab21ed")   # pinned third-party mirror
        os.makedirs(f"{root}/ytvos", exist_ok=True)
        with tarfile.open(p) as t:
            t.extractall(f"{root}/ytvos", filter="data")   # rejects absolute paths, .. traversal, outside links
        os.remove(p)
    if not os.path.isdir(f"{root}/DAVIS"):
        subprocess.run(["wget", "-q", "-O", f"{root}/davis.zip",
                        "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"], check=True)
        with zipfile.ZipFile(f"{root}/davis.zip") as z:
            z.extractall(root)
        os.remove(f"{root}/davis.zip")
    data_vol.commit()
    out = {}
    for d in ("ytvos", "DAVIS"):
        out[d] = subprocess.run(["bash", "-c", f"find {root}/{d} -maxdepth 3 | head -20; du -sh {root}/{d}"],
                                capture_output=True, text=True).stdout
    print(json.dumps(out, indent=1))
    return out


EDIT = "/data/edit"


@app.function(image=image, cpu=16, memory=32768, volumes=VOLS, timeout=4 * 3600)
def edit_mine(max_train: int = 20000, max_test: int = 300, max_davis: int = 150):
    import random
    from collections import Counter
    from twigs.edit.mine import mine_ytvos, mine_davis
    data_vol.reload()
    yt = mine_ytvos("/data/video/ytvos", workers=16)
    dv = mine_davis("/data/video", workers=16)
    rnd = random.Random(0)
    train = [p for p in yt if p["split"] == "train"]
    rnd.shuffle(train)
    test_all = [p for p in yt if p["split"] == "test"]
    seen, test = set(), []
    for p in sorted(test_all, key=lambda x: (x["vid"], x["oid"], x["src"])):       # one pair per video-object
        if (p["vid"], p["oid"]) not in seen:
            seen.add((p["vid"], p["oid"]))
            test.append(p)
    rnd.shuffle(test)
    dseen, davis = set(), []
    for p in sorted(dv, key=lambda x: (x["vid"], x["oid"], x["src"])):
        if (p["vid"], p["oid"]) not in dseen or len(davis) < max_davis // 2:
            dseen.add((p["vid"], p["oid"]))
            davis.append(p)
    rnd.shuffle(davis)
    out = dict(train=train[:max_train], test=test[:max_test], davis=davis[:max_davis])
    texts = sorted({p["text"] for v in out.values() for p in v})
    tid = {t: i for i, t in enumerate(texts)}
    for v in out.values():
        for p in v:
            p["text_idx"] = tid[p["text"]]
    os.makedirs(EDIT, exist_ok=True)
    json.dump(dict(**out, texts=texts), open(f"{EDIT}/pairs.json", "w"))
    data_vol.commit()
    stats = {k: len(v) for k, v in out.items()}
    stats.update(candidates_total=len(yt), davis_total=len(dv), n_texts=len(texts),
                 train_cats=Counter(p["cat"] for p in out["train"]).most_common(12),
                 person_frac=sum(p["cat"] == "person" for p in out["train"]) / max(1, len(out["train"])))
    print(json.dumps(stats, indent=1))
    return stats


@app.function(**DEV, timeout=4 * 3600)
def edit_label(split: str, start: int, end: int, shard: str, save_png: bool = False):
    import torch
    from twigs.data.preprocess import Encoders
    from twigs.edit.labels import label_pairs, PoseModel
    data_vol.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    pairs = json.load(open(f"{EDIT}/pairs.json"))[split][start:end]
    out_dir = f"{EDIT}/{shard}"
    res = label_pairs(pairs, out_dir, Encoders("cuda", need_text=False), PoseModel("cuda"), save_png=save_png)
    json.dump(dict(pairs=pairs), open(f"{out_dir}/meta.json", "w"))
    data_vol.commit()
    print(res)
    return res


@app.function(**DEV, timeout=3600)
def edit_text():
    """Gemma embeddings (CHI, compacted) for every unique change text + the null prompt."""
    import torch
    from safetensors.torch import save_file
    from twigs.data.preprocess import Encoders
    data_vol.reload()
    texts = json.load(open(f"{EDIT}/pairs.json"))["texts"]
    enc = Encoders("cuda", need_text=True)
    embs = enc.text(texts)
    lens = torch.tensor([e.shape[0] for e in embs])
    offsets = torch.zeros(len(embs) + 1, dtype=torch.long)
    offsets[1:] = torch.cumsum(lens, 0)
    _, _, null = enc.null()
    save_file({"text_packed": torch.cat(embs).contiguous(), "text_offsets": offsets, "null": null.contiguous()}, f"{EDIT}/text.safetensors")
    data_vol.commit()
    return dict(n=len(texts), max_len=int(lens.max()))


@app.local_entrypoint()
def run_edit_data(n_train: int = 20000):
    calls = [edit_label.spawn("train", 0, n_train // 2, "train_0"), edit_label.spawn("train", n_train // 2, n_train, "train_1"),
             edit_label.spawn("test", 0, 300, "test", True), edit_label.spawn("davis", 0, 150, "davis", True), edit_text.spawn()]
    for c in calls:
        print(c.get())


EDIT_CFG = dict(twig=False, lora_rank=32, lr_lora=1e-4, lr_new=3e-4, batch=32, steps=8000, warmup=200, p_empty=0.1,
                p_drop_src=0.05, twig_w=0.25, feedback_after=0.6, seed=0, ckpt_steps=[2000, 4000, 8000])


@app.function(**PROD, timeout=4 * 3600, max_containers=2)
def edit_train(out: str, overrides: str = ""):
    import glob
    import torch
    from twigs.edit.train import EditTrainer
    data_vol.reload()
    runs_vol.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = dict(EDIT_CFG, **(json.loads(overrides) if overrides else {}))
    tr = EditTrainer(cfg, sorted(glob.glob(f"{EDIT}/train_*")), f"{EDIT}/test", f"/runs/edit/{out}")
    el = tr.run(commit=_commit)
    _commit()
    return dict(out=out, elapsed=el, step=tr.step)


@app.function(**PROD, timeout=4 * 3600, max_containers=2)
def edit_eval(name: str, ckpts: str, test: str = "test", subsets: str = "[1, 2, 4, 8, 9, 15]", cfg_scale: float = 2.0,
              n_pairs: int = 0, baselines: bool = True):
    import torch
    from twigs.edit.evaluate import run_edit_eval
    data_vol.reload()
    runs_vol.reload()
    torch.backends.cuda.matmul.allow_tf32 = True
    splits = json.load(open(f"{COCO}/splits.json"))
    df = run_edit_eval(json.loads(ckpts), f"{EDIT}/{test}", f"/runs/edit_eval/{name}", splits, subsets=tuple(json.loads(subsets)),
                       cfg_scale=cfg_scale, n_pairs=n_pairs or None, baselines=baselines)
    _commit()
    return df.groupby(["variant", "subset"]).mean(numeric_only=True).round(4).reset_index().to_dict("records")


@app.function(**DEV, timeout=3600)
def class_texts(shard: str):
    import torch
    from twigs.data.preprocess import run_class_texts
    data_vol.reload()
    sp = json.load(open(f"{COCO}/splits.json"))
    out = run_class_texts(f"{CACHE}/{shard}", sp["seg_names"], sp["box_names"])
    data_vol.commit()
    print(out)
    return out


@app.local_entrypoint()
def run_class_texts_all():
    for c in [class_texts.spawn(s) for s in ("train_0", "train_1", "val")]:
        print(c.get())


@app.function(**CPU, timeout=1800)
def slim_ckpts(paths: str):
    """Strip optimizer/RNG state from checkpoints (eval only needs weights + cfg) -> <path>.slim.pt"""
    import torch
    runs_vol.reload()
    out = {}
    for p in json.loads(paths):
        sd = torch.load(p, map_location="cpu", weights_only=True)
        q = p.replace(".pt", ".slim.pt")
        torch.save({"model": sd["model"], "cfg": sd["cfg"], "step": sd.get("step")}, q)
        out[q] = os.path.getsize(q)
    _commit()
    print(out)
    return out


@app.function(**CPU, timeout=600)
def write_manifest(name: str, kind: str, cfg: float = 3.0):
    from twigs.eval import manifest as M
    data_vol.reload()
    sp = json.load(open(f"{COCO}/splits.json"))["splits"]
    kid_ids = [r["id"] for r in json.load(open(f"{COCO}/meta_kid.json"))]
    if kind == "debug":
        rows = M.debug_rows(sp["debug"])
    elif kind == "pilot_sweep":
        rows = M.pilot_sweep_rows(sp["pilot"])
    elif kind == "pilot":
        rows = M.pilot_rows(sp["pilot"], cfg, sp["pilot"][:25])
    elif kind == "followup":
        rows = M.followup_rows(sp["test"], cfg, kid_ids)
    elif kind == "main":
        t = sp["test"]
        rows = M.main_rows(t, cfg, t[:50], t[:20], t[:10], kid_ids)
    else:
        raise ValueError(kind)
    rows, sha = M.finalize(rows)
    os.makedirs(f"/runs/eval/{name}", exist_ok=True)
    json.dump(dict(rows=rows, sha256=sha, kind=kind, cfg=cfg), open(f"/runs/eval/{name}/manifest.json", "w"))
    _commit()
    return dict(n=len(rows), sha256=sha)


@app.function(**PROD, timeout=1800)
def timing(ckpts: str, cfg: float):
    ckpts = json.loads(ckpts)
    import torch
    from twigs.eval.run import load_variant
    from twigs.model.sana import load_vae
    from twigs.sample.sample import sample
    from twigs.constants import TWIGS, CH, VAE_SCALE
    from twigs.data.masking import null_conditions
    runs_vol.reload()
    dev = "cuda"
    vae = load_vae(device=dev)
    out = {}
    for v in ("sana", "A", "B", "C"):
        model = load_variant(v, ckpts, dev)
        for bs in (1, 16):
            cond = {m: (torch.rand(bs, CH[m], 64, 64, device=dev), torch.ones(bs, 1, 64, 64, device=dev), torch.ones(bs, device=dev)) for m in TWIGS}
            text = (torch.randn(bs, 24, 2304, device=dev, dtype=torch.bfloat16), torch.ones(bs, 24, device=dev, dtype=torch.long))
            z0 = {"rgb": torch.randn(bs, 32, 16, 16, device=dev), **{m: torch.randn(bs, CH[m], 16, 16, device=dev) for m in TWIGS}}
            for c in (1.0, cfg):
                run = lambda: sample(model, cond, text, z0, cfg_scale=c, null_cond=null_conditions(cond), null_text=text)
                for _ in range(3):
                    run()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ts = []
                for _ in range(10):
                    ev0.record(); z, _ = run(); ev1.record(); torch.cuda.synchronize(); ts.append(ev0.elapsed_time(ev1))
                ev0.record()
                with torch.no_grad():
                    vae.decode(z["rgb"] / VAE_SCALE)
                ev1.record(); torch.cuda.synchronize()
                out[f"{v}_bs{bs}_cfg{c:g}"] = dict(ms_sample=sum(ts) / len(ts), ms_decode=ev0.elapsed_time(ev1),
                                                    nfe=20 * (2 if c != 1.0 else 1),
                                                    peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30)
        del model
        torch.cuda.empty_cache()
    out["gpu"] = torch.cuda.get_device_name(0)
    json.dump(out, open("/runs/eval/timing.json", "w"), indent=1)
    _commit()
    print(json.dumps(out, indent=1))
    return out


@app.function(image=image, cpu=4, memory=32768, volumes=VOLS, timeout=3600)
def report(name: str):
    from twigs.eval.report import build_report
    runs_vol.reload()
    data_vol.reload()
    out = build_report(f"/runs/eval/{name}", f"{COCO}/splits.json", f"{CACHE}/ref512")
    _commit()
    return out


# ---------------------------------------------------------------------------------------------- local entrypoints
@app.local_entrypoint()
def run_preprocess(n_train: int = 15000, dry: bool = False):
    if dry:
        print(preprocess.remote("val", 0, 40, "dry_val", 5))
        return
    calls = [preprocess.spawn("train", 0, n_train // 2, "train_0", 2),
             preprocess.spawn("train", n_train // 2, n_train, "train_1", 2),
             preprocess.spawn("val", 0, 700, "val", 5)]
    k = kid_crops.spawn()
    for c in calls:
        print(c.get())
    print("kid", k.get())


@app.local_entrypoint()
def launch_train(configs: str = "A,B,C", steps: int = 4000, tag: str = "main", prod: bool = True,
                 overrides: str = "", resume: str = ""):
    fn = train_prod if prod else train_dev
    names = configs.split(",")
    calls = [fn.spawn(c, f"{tag}_{c}", steps, overrides, resume) for c in names]
    for c in calls:
        print(c.get())


@app.local_entrypoint()
def launch_eval(name: str, n: int = 4, prod: bool = True, ckpts: str = ""):
    fn = eval_prod if prod else eval_dev
    calls = [fn.spawn(name, k, n, ckpts) for k in range(n)]
    for c in calls:
        print(c.get())
