"""R5 theory measurements (docs/twigs_theory.md).

Delta_hat(t, subset) = E||x0 - x0_hat(x_t, y_t^shuffled, c)||^2 - E||x0 - x0_hat(x_t, y_t^oracle, c)||^2 for a variant-C model:
the drop in trunk x0-error when the injected stem state is the true noisy stem of this image rather than another image's
stem at the same noise level (an in-distribution, information-free control). Prop. 1 predicts ~0 where the stem's modality
is supplied; Prop. 2 predicts > 0 with an interior peak in t where it is not.

Also logs the seg stem's own estimate quality vs t (class-list precision/recall at tau) -- the stem error of Prop. 4.
"""
import csv

import torch

from twigs.constants import TWIGS, CH
from twigs.data.masking import spec_from_eval, build_conditions, class_text_source
from twigs.data.store import Store
from twigs.eval.run import load_variant
from twigs.rng import gen, hash64
from twigs.sample.loop import class_ids_from_frac, stem_frac
from twigs.train.loss import clean_states

SUBSETS = (1, 4, 5, 2, 3, 6, 7)          # seg absent: text, depth, text+depth; seg supplied: seg, +text, +depth, all
TS = (0.2, 0.35, 0.5, 0.65, 0.8, 0.9)


@torch.no_grad()
def measure(ckpt, val_dir, ids, out_csv, device="cuda", bs=16, tau=0.03):
    m = load_variant("X", {"X": ckpt}, device)
    assert m.variant == "C" and "seg" in m.twigs, "needs a variant-C model with a seg stem"
    st = Store([val_dir])
    st.append_class_text = getattr(m, "class_text_append", False)
    rows = []
    for k in range(0, len(ids), bs):
        bid = ids[k:k + bs]
        idx = st.rows(bid)
        B = len(bid)
        b = st.gather(idx, device)
        x0 = clean_states(b)
        gt_lists = [set(class_ids_from_frac((x0["seg"][i].float() + 1) / 2 * b["seg_valid"][i].float(), tau)) for i in range(B)]
        perm = torch.roll(torch.arange(B), 1).to(device)
        for s in SUBSETS:
            spec = spec_from_eval([s] * B, st.t["n_boxes"][idx], st.nmax, "full", [0] * B)
            cond = build_conditions(spec, b, device)
            cs = class_text_source(spec.present, st.append_class_text) if getattr(m, "class_text", False) else None
            text = st.text(idx, spec.caption_idx, spec.present[:, 0], device, class_src=cs)
            for t in TS:
                tt = torch.full((B,), t, device=device)
                g = gen(hash64("theory", k, s, t))
                eps = torch.randn(B, 32, 16, 16, generator=g).to(device)
                zt = (1 - t) * x0["rgb"] + t * eps
                ys = {mm: (1 - t) * x0[mm] + t * torch.randn(B, CH[mm], 16, 16, generator=g).to(device) for mm in m.twigs}
                errs, prec, rec = {}, [], []
                for name, inj in (("oracle", ys), ("shuffled", {mm: ys[mm][perm] for mm in m.twigs})):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        v, vt = m(zt, ys, tt, *text, cond, z_inject=inj, inject_evolving=True)
                    x0h = zt - t * v.float()
                    errs[name] = (x0h - x0["rgb"]).pow(2).flatten(1).mean(1)
                    if name == "oracle":                       # the stem's own x0 estimate (it reads the trunk, not y_t)
                        seg_hat = ys["seg"].float() - t * vt["seg"].float()
                        for i in range(B):
                            p = set(class_ids_from_frac(stem_frac(seg_hat[i]).cpu(), tau))
                            tp = len(p & gt_lists[i])
                            prec.append(tp / max(1, len(p)))
                            rec.append(tp / max(1, len(gt_lists[i])))
                d = (errs["shuffled"] - errs["oracle"]).cpu()
                for i in range(B):
                    rows.append(dict(image_id=bid[i], subset=s, seg_supplied=bool(s & 2), t=t,
                                     mse_oracle=float(errs["oracle"][i]), mse_shuffled=float(errs["shuffled"][i]),
                                     delta=float(d[i]), stem_prec=prec[i], stem_rec=rec[i]))
        print(f"[theory] {k + B}/{len(ids)} images", flush=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out_csv
