"""R4 data: fetch raw videos on the cluster, export 512 px frames for edit pairs, download Wan VACE."""
import os
import tarfile
import zipfile
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from twigs.edit.labels import crop_resize

YTVOS_REPO, YTVOS_REV = "yinloonga/YouTube_VOS_2019", "7a0eb80c729b0dbbceaea15950e86ed606ab21ed"   # pinned mirror
DAVIS_URL = "https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
WAN_REPO = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"


def fetch_videos(root):
    """YouTube-VOS 2019 train (pinned HF mirror) + DAVIS 2017 trainval 480p under root (same layout as the Modal volume)."""
    from huggingface_hub import hf_hub_download
    os.makedirs(root, exist_ok=True)
    if not os.path.isdir(f"{root}/ytvos/train"):
        p = hf_hub_download(YTVOS_REPO, "train.tar", repo_type="dataset", local_dir=f"{root}/_dl", revision=YTVOS_REV)
        os.makedirs(f"{root}/ytvos", exist_ok=True)
        with tarfile.open(p) as t:
            t.extractall(f"{root}/ytvos", filter="data")   # rejects absolute paths, .. traversal, outside links
        os.remove(p)
    if not os.path.isdir(f"{root}/DAVIS"):
        subprocess.run(["wget", "-q", "-O", f"{root}/davis.zip", DAVIS_URL], check=True)
        with zipfile.ZipFile(f"{root}/davis.zip") as z:
            for m in z.namelist():                         # zip-slip guard
                if m.startswith("/") or ".." in m.split("/"):
                    raise ValueError(f"unsafe path in DAVIS zip: {m}")
            z.extractall(root)
        os.remove(f"{root}/davis.zip")


def remap(path, video_root):
    """pairs.json stores Modal paths (/data/video/...); map them onto this machine's video root."""
    assert path.startswith("/data/video/"), path
    return os.path.join(video_root, path[len("/data/video/"):])


def load_pair(p, video_root):
    """Exactly the framing of twigs.edit.labels.label_pairs: (src PIL, tgt PIL, src mask bool, tgt mask bool) at 512 px."""
    s = Image.open(remap(p["src_path"], video_root)).convert("RGB")
    t = Image.open(remap(p["tgt_path"], video_root)).convert("RGB")
    asrc = np.asarray(Image.open(remap(p["ann_src"], video_root))) == p["oid"]
    atgt = np.asarray(Image.open(remap(p["ann_tgt"], video_root))) == p["oid"]
    crop = p["crop"]
    if s.size != Image.fromarray(asrc).size:
        s, t = s.resize(Image.fromarray(asrc).size, Image.BICUBIC), t.resize(Image.fromarray(asrc).size, Image.BICUBIC)
    ms = np.asarray(crop_resize(Image.fromarray(asrc.astype(np.uint8) * 255), crop, nearest=True)) > 127
    mt = np.asarray(crop_resize(Image.fromarray(atgt.astype(np.uint8) * 255), crop, nearest=True)) > 127
    return crop_resize(s, crop), crop_resize(t, crop), ms, mt


def key_of(p):
    return f"{p['vid']}_{p['oid']}_{p['src']}_{p['tgt']}"


def export_pngs(pairs, video_root, out_dir, workers=16):
    """Write {key}_src.png, {key}_tgt.png, {key}_masks.npz (the layout of edit/test/png) for every pair."""
    os.makedirs(out_dir, exist_ok=True)

    def one(p):
        k = key_of(p)
        if os.path.exists(f"{out_dir}/{k}_masks.npz"):
            return
        s, t, a, b = load_pair(p, video_root)
        s.save(f"{out_dir}/{k}_src.png")
        t.save(f"{out_dir}/{k}_tgt.png")
        np.savez_compressed(f"{out_dir}/{k}_masks.npz", src=a, tgt=b)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, pairs))


def download_wan():
    from huggingface_hub import snapshot_download
    return snapshot_download(WAN_REPO)


def encode_texts(texts, out_path, device="cuda", max_len=512):
    """umT5 embeddings exactly as WanVACEPipeline._get_t5_prompt_embeds (trimmed to the real length); the last row is ''."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoTokenizer, UMT5EncoderModel
    tok = AutoTokenizer.from_pretrained(WAN_REPO, subfolder="tokenizer")
    enc = UMT5EncoderModel.from_pretrained(WAN_REPO, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(device).eval()
    texts = [" ".join(t.split()) for t in texts] + [""]
    embs, lens = [], []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            x = tok(texts[i:i + 32], padding="max_length", max_length=max_len, truncation=True, add_special_tokens=True,
                    return_attention_mask=True, return_tensors="pt")
            h = enc(x.input_ids.to(device), x.attention_mask.to(device)).last_hidden_state.to(torch.bfloat16).cpu()
            L = x.attention_mask.sum(1)
            embs += [e[:l] for e, l in zip(h, L)]
            lens += L.tolist()
    Lm = max(lens)
    emb = torch.zeros(len(embs), Lm, embs[0].shape[-1], dtype=torch.bfloat16)
    for k, e in enumerate(embs):
        emb[k, :e.shape[0]] = e
    save_file({"emb": emb, "lens": torch.tensor(lens)}, out_path)
    return emb.shape
