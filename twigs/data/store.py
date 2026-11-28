"""Cache I/O. A split cache is one or more shard directories (maps.safetensors, text.safetensors, meta.json)."""
import json
import os

import torch
from safetensors.torch import load_file, save_file

from twigs.constants import N_BOX


def save_shard(path: str, tensors: dict, text_list: list, meta: dict):
    """text_list: per image, list of caption embeddings [L,2304]."""
    os.makedirs(path, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(path, "maps.safetensors"))
    lens, flat = [], []
    for caps in text_list:
        for e in caps:
            lens.append(e.shape[0])
            flat.append(e)
    offsets = torch.zeros(len(lens) + 1, dtype=torch.long)
    offsets[1:] = torch.cumsum(torch.tensor(lens, dtype=torch.long), 0)
    save_file({"text_packed": torch.cat(flat, 0).contiguous(), "text_offsets": offsets},
              os.path.join(path, "text.safetensors"))
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f)


def _pad_to(v, n, fill):
    if v.shape[1] == n:
        return v
    pad = torch.full((v.shape[0], n - v.shape[1], *v.shape[2:]), fill, dtype=v.dtype)
    return torch.cat([v, pad], 1)


class Store:
    """Whole split in (pinned) host RAM or on GPU; batch gather by index."""

    def __init__(self, paths, device="cpu", pin: bool = True):
        paths = [paths] if isinstance(paths, str) else list(paths)
        maps, packed, offs, metas = [], [], [], []
        base = 0
        for p in paths:
            maps.append(load_file(os.path.join(p, "maps.safetensors")))
            hp = os.path.join(p, "hints.safetensors")
            if os.path.exists(hp):
                h = load_file(hp)
                assert torch.equal(h.pop("image_id"), maps[-1]["image_id"]), f"hint/image order mismatch in {p}"
                maps[-1].update(h)
            t = load_file(os.path.join(p, "text.safetensors"))
            packed.append(t["text_packed"])
            offs.append(t["text_offsets"][:-1] + base)
            base += t["text_packed"].shape[0]
            metas.append(json.load(open(os.path.join(p, "meta.json"))))
        nmax = max(m["boxes"].shape[1] for m in maps)
        for m in maps:
            m["boxes"] = _pad_to(m["boxes"], nmax, 0.0)
            m["box_cls"] = _pad_to(m["box_cls"], nmax, N_BOX)
        self.meta = {"n_caps": metas[0]["n_caps"], "captions": {}}
        for m in metas:
            self.meta["captions"].update(m.get("captions", {}))
        self.n_caps = self.meta["n_caps"]
        self.text_packed = torch.cat(packed, 0)
        self.text_offsets = torch.cat(offs + [torch.tensor([base])])
        ctp = [os.path.join(p, "classtext.safetensors") for p in paths]
        self.cls_packed = self.cls_offsets = None
        if all(os.path.exists(x) for x in ctp):     # H4 class-list prompts: 2 per image (seg list, box list)
            packs, offs2, base2 = [], [], 0
            for x in ctp:
                c = load_file(x)
                packs.append(c["cls_text_packed"])
                offs2.append(c["cls_text_offsets"][:-1] + base2)
                base2 += c["cls_text_packed"].shape[0]
            self.cls_packed = torch.cat(packs)
            self.cls_offsets = torch.cat(offs2 + [torch.tensor([base2])])
        nullp = os.path.join(paths[0], "null.pt")
        self.null_emb = torch.load(nullp, weights_only=True)["compact"] if os.path.exists(nullp) else None
        self.device = torch.device(device)
        self.t = {}
        keys = [k for k in maps[0] if all(k in m for m in maps)]
        for k in keys:
            v = torch.cat([m[k] for m in maps], 0)
            if self.device.type == "cuda":
                v = v.to(self.device)
            elif pin and torch.cuda.is_available():
                v = v.pin_memory()
            self.t[k] = v
        self.N = self.t["latent"].shape[0]
        self.nmax = nmax
        self.id2row = {int(i): r for r, i in enumerate(self.t["image_id"].tolist())}

    def rows(self, ids):
        return torch.tensor([self.id2row[int(i)] for i in ids], dtype=torch.long)

    def gather(self, idx: torch.Tensor, device) -> dict:
        idx_d = idx.to(self.t["latent"].device)
        return {k: v[idx_d].to(device, non_blocking=True) for k, v in self.t.items()}

    def text(self, idx: torch.Tensor, cap: torch.Tensor, use: torch.Tensor, device, class_src=None):
        """Pad captions (or the null prompt where use==False) to the batch max length.
        class_src (B,) long: when no caption is used, 1 = seg class-list prompt, 2 = box class-list prompt (H4)."""
        embs = []
        cs = class_src.tolist() if class_src is not None else [0] * len(idx)
        for i, c, u, k in zip(idx.tolist(), cap.tolist(), use.tolist(), cs):
            if u:
                j = i * self.n_caps + c
                e = self.text_packed[self.text_offsets[j]:self.text_offsets[j + 1]]
                if k and self.cls_packed is not None and getattr(self, "append_class_text", False):
                    jj = 2 * i + (k - 1)          # H6: caption keys + class-list keys in one (order-free) key set
                    e = torch.cat([e, self.cls_packed[self.cls_offsets[jj]:self.cls_offsets[jj + 1]]])
                embs.append(e)
            elif k and self.cls_packed is not None:
                j = 2 * i + (k - 1)
                embs.append(self.cls_packed[self.cls_offsets[j]:self.cls_offsets[j + 1]])
            else:
                embs.append(self.null_emb)
        L = max(e.shape[0] for e in embs)
        out = torch.zeros(len(embs), L, embs[0].shape[1], dtype=embs[0].dtype)
        mask = torch.zeros(len(embs), L, dtype=torch.long)
        for k, e in enumerate(embs):
            out[k, :e.shape[0]] = e
            mask[k, :e.shape[0]] = 1
        return out.to(device, non_blocking=True), mask.to(device, non_blocking=True)
