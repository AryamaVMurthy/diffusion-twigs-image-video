"""R5 discrete twig loop: the seg stem's clean estimate is turned into a class-list prompt that is fed back through the
text pathway (the H4/H6 route) at a few loop points during sampling.

Only rows without a supplied segmentation map are looped: when the map is supplied the class list is already exact
(Prop. 1 in docs/plans/2026-11-27-twigs-integration.md).
"""
import torch

from twigs.data.preprocess import class_list_text

MAX_CLASSES = 12      # same cap as the cached class texts (twigs.data.preprocess.run_class_texts)


def class_ids_from_frac(frac, tau=0.03, k=MAX_CLASSES, conf=0.25):
    """frac (C,16,16) per-cell class fractions -> class ids with image-level area > tau, largest first.
    Area = share of cells a class WINS (argmax) among cells whose winning fraction exceeds `conf`. Averaging raw fractions
    fails for the stem: the x0 head leaves a small positive floor on every absent class (outputs slightly above -1), which
    pushes dozens of classes over tau (measured list precision ~0.23). For ground-truth fractions the two readouts agree
    up to sub-cell objects."""
    p = frac.float().clamp(0, 1)
    top, win = p.max(0)
    ok = top > conf
    area = torch.stack([((win == c) & ok).float().mean() for c in range(p.shape[0])])
    order = torch.argsort(area, descending=True)
    return [int(c) for c in order if area[c] > tau][:k]


def stem_frac(x0_seg):
    """Seg stem clean state is 2*frac - 1 (twigs.train.loss.clean_states)."""
    return ((x0_seg.float() + 1) / 2).clamp(0, 1)


class TextEncoder:
    """Gemma path identical to the cached caption/class-text embeddings (twigs.data.preprocess.Encoders.text)."""

    def __init__(self, device):
        import inspect
        from diffusers import SanaPipeline
        from twigs.constants import SANA_REPO
        self.dev = device
        self.pipe = SanaPipeline.from_pretrained(SANA_REPO, transformer=None, vae=None, torch_dtype=torch.bfloat16)
        self.pipe.text_encoder.to(device)
        self.chi = inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
        self.cache = {}

    @torch.no_grad()
    def __call__(self, prompts):
        todo = [p for p in dict.fromkeys(prompts) if p not in self.cache]
        if todo:
            e, m, _, _ = self.pipe.encode_prompt(todo, do_classifier_free_guidance=False, device=self.dev,
                                                 max_sequence_length=300, complex_human_instruction=self.chi)
            for p, ek, mk in zip(todo, e, m):
                self.cache[p] = ek[mk.bool()].to(torch.bfloat16).cpu()
        return [self.cache[p] for p in prompts]


def pad(embs, device):
    L = max(e.shape[0] for e in embs)
    out = torch.zeros(len(embs), L, embs[0].shape[1], dtype=embs[0].dtype)
    mask = torch.zeros(len(embs), L, dtype=torch.long)
    for k, e in enumerate(embs):
        out[k, :e.shape[0]] = e
        mask[k, :e.shape[0]] = 1
    return out.to(device), mask.to(device)


class ClassListLoop:
    """Called by twigs.sample.sample.sample at `points`; returns the new (emb, mask) text or None.

    mode: 'pred' (class list from the seg stem), 'oracle' (cached GT list), 'shuffled' (another row's predicted list),
          'step0' (pred, first loop point only). Lists are unioned over loop points (monotone, Prop. 5)."""

    def __init__(self, store, idx, cap_idx, use_cap, eligible, seg_names, encoder, device, mode="pred", tau=0.03,
                 points=(6, 10, 14), append=True, presence=None, thr=0.5, read="thr", seed=0, topk=3, accum="union"):
        self.store, self.idx, self.dev = store, idx.tolist(), device
        self.cap, self.use = cap_idx.tolist(), use_cap.tolist()
        self.elig = eligible.tolist()
        self.names, self.enc, self.mode, self.tau = seg_names, encoder, mode, tau
        self.points = tuple(points)[:1] if mode == "step0" else tuple(points)
        self.append = append
        self.presence, self.thr, self.read = presence, thr, read      # property twig (twigs.train.presence)
        self.topk, self.accum = topk, accum   # precision reads: "topk" presence, "agree" seg∩presence; accum "last" = newest read only
        self.gen = torch.Generator().manual_seed(seed)
        self.lists = [[] for _ in self.idx]
        self.log = []

    def _base(self, k):
        i = self.idx[k]
        if self.use[k]:
            j = i * self.store.n_caps + self.cap[k]
            return self.store.text_packed[self.store.text_offsets[j]:self.store.text_offsets[j + 1]]
        return None

    def _oracle(self, k):
        j = 2 * self.idx[k]
        return self.store.cls_packed[self.store.cls_offsets[j]:self.store.cls_offsets[j + 1]]

    def ids_from_probs(self, probs):
        """Presence probabilities (B,133) -> class ids per row. read='thr': p > thr, most probable first; read='sample':
        Bernoulli draws (theory: hard reads lock in the majority mode, sampled reads keep the posterior's diversity)."""
        out = []
        for k in range(probs.shape[0]):
            p = probs[k].float()
            if self.read == "sample":
                on = torch.rand(p.shape, generator=self.gen) < p
            elif self.read == "topk":
                on = torch.zeros_like(p, dtype=torch.bool)
                on[torch.argsort(p, descending=True)[:self.topk]] = True
                on &= p > self.thr
            else:
                on = p > self.thr
            ids = [int(c) for c in torch.argsort(p, descending=True) if on[c]]
            out.append(ids[:MAX_CLASSES])
        return out

    def sample_layout_ids(self, frac, conf=0.25):
        """Sampled read of the seg stem (theory: exact, keeps diversity): draw each confident cell's class from its own
        normalised class distribution, then list classes covering > tau of the cells, largest first."""
        p = frac.float().clamp(0, 1)
        top = p.max(0).values
        q = (p / p.sum(0, keepdim=True).clamp_min(1e-6)).permute(1, 2, 0).reshape(-1, p.shape[0])
        ok = (top.reshape(-1) > conf) & (q.sum(1) > 0)
        if not bool(ok.any()):
            return []
        draw = torch.multinomial(q[ok], 1, generator=self.gen)[:, 0]
        area = torch.bincount(draw, minlength=p.shape[0]).float() / q.shape[0]
        return [int(c) for c in torch.argsort(area, descending=True) if area[c] > self.tau][:MAX_CLASSES]

    def __call__(self, step, x0_seg, probs=None):
        if step not in self.points or not any(self.elig):
            return None
        if x0_seg is None and probs is None and self.mode != "oracle":
            return None
        if probs is not None and self.read == "agree" and x0_seg is not None:
            # seg-twig argmax classes kept only where the presence twig agrees (p > thr): two stems, higher precision
            frac = stem_frac(x0_seg).cpu()
            pc = probs.float().cpu()
            pred = [[c for c in class_ids_from_frac(frac[k], self.tau) if pc[k, c] > self.thr] for k in range(len(self.idx))]
        elif probs is not None:
            pred = self.ids_from_probs(probs)
        elif x0_seg is not None and self.read == "sample":
            pred = [self.sample_layout_ids(stem_frac(x0_seg[k]).cpu()) for k in range(len(self.idx))]
        else:
            frac = stem_frac(x0_seg).cpu() if x0_seg is not None else None
            pred = [class_ids_from_frac(frac[k], self.tau) for k in range(len(self.idx))] if frac is not None else [[]] * len(self.idx)
        if self.mode == "shuffled":
            pred = pred[1:] + pred[:1]
        embs = []
        for k in range(len(self.idx)):
            base = self._base(k)
            if not self.elig[k]:
                embs.append(None)
                continue
            if self.mode == "oracle":
                cls = self._oracle(k)
                self.log.append(dict(step=step, k=k, text="<oracle>"))
            else:
                self.lists[k] = (pred[k][:12] if self.accum == "last" and pred[k] else
                                 list(dict.fromkeys(self.lists[k] + pred[k]))[:12])
                txt = class_list_text(self.names, self.lists[k]) or "a photo"
                cls = self.enc([txt])[0]
                self.log.append(dict(step=step, k=k, text=txt))
            embs.append(cls if base is None else (torch.cat([base, cls]) if self.append else base))
        return embs

    def compose(self, embs, current):
        """Replace looped rows of the current padded text; keep the others exactly."""
        cur_e, cur_m = current
        rows = []
        for k, e in enumerate(embs):
            rows.append(e if e is not None else cur_e[k][cur_m[k].bool()].cpu())
        return pad(rows, self.dev)
