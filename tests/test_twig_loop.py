"""R5 twig loops: class-list extraction, discrete loop bookkeeping, sampler integration, loop scale (CPU)."""
import types

import pytest
import torch

from twigs.sample.loop import class_ids_from_frac, stem_frac, ClassListLoop, pad


def test_class_ids_threshold_and_order():
    frac = torch.zeros(5, 16, 16)
    frac[3, :8] = 1.0          # 50%
    frac[1, 8:10] = 1.0        # 12.5%
    frac[4, 10, :3] = 1.0      # ~1.2%
    assert class_ids_from_frac(frac, tau=0.03) == [3, 1]
    assert class_ids_from_frac(frac, tau=0.01) == [3, 1, 4]
    assert torch.allclose(stem_frac(2 * frac - 1), frac)
    noisy = frac.clone()
    noisy[:, :] += 0.06                                   # x0-head floor on every class
    noisy[0] = 0.06
    assert class_ids_from_frac(noisy, tau=0.03) == [3, 1]  # renormalised: the floor no longer passes tau


class FakeStore:
    n_caps = 2

    def __init__(self):
        D = 4
        self.text_packed = torch.arange(3 * 2 * 3 * D, dtype=torch.float32).view(-1, D)   # 3 imgs x 2 caps x 3 tokens
        self.text_offsets = torch.arange(0, 3 * 2 * 3 + 1, 3)
        self.cls_packed = -torch.ones(3 * 2 * 2, D)                                        # 3 imgs x 2 lists x 2 tokens
        self.cls_offsets = torch.arange(0, 3 * 2 * 2 + 1, 2)


def fake_enc(prompts):
    return [torch.full((len(p.split(",")) + 1, 4), 100.0) for p in prompts]


NAMES = ["sky-other-merged", "dog", "sea", "frisbee", "sand"]


def make_loop(mode="pred", points=(1, 2)):
    st = FakeStore()
    idx = torch.tensor([0, 1, 2])
    return ClassListLoop(st, idx, torch.tensor([0, 1, 0]), torch.tensor([True, False, False]),
                         torch.tensor([True, True, False]), NAMES, fake_enc, "cpu", mode=mode, points=points)


def _x0(classes_per_row):
    f = torch.zeros(3, 5, 16, 16)
    for k, cs in enumerate(classes_per_row):
        for j, c in enumerate(cs):
            f[k, c, j * 4:(j + 1) * 4] = 1.0
    return 2 * f - 1


def test_loop_rows_union_and_compose():
    lp = make_loop()
    cur = pad([torch.zeros(2, 4), torch.zeros(1, 4), torch.full((3, 4), 7.0)], "cpu")
    assert lp(0, _x0([[1], [2], [3]])) is None                     # not a loop point
    embs = lp(1, _x0([[1], [2], [3]]))
    assert embs[2] is None                                          # seg supplied -> never looped (Prop. 1)
    assert torch.equal(embs[0][:3], FakeStore().text_packed[0:3])   # caption kept, class list appended (H6 rule)
    assert embs[0].shape[0] == 3 + 2 and embs[1].shape[0] == 2      # "a photo containing: dog" -> 2 fake tokens
    lp(2, _x0([[1, 4], [2], [3]]))                                  # union: dog + sand
    assert lp.lists[0] == [1, 4] and lp.lists[1] == [2]
    e, m = lp.compose(embs, cur)
    assert torch.equal(e[2][m[2].bool()], torch.full((3, 4), 7.0))  # untouched row identical


def test_loop_modes():
    lp = make_loop("shuffled")
    lp(1, _x0([[1], [2], [3]]))
    assert lp.lists[0] == [2] and lp.lists[1] == [3]                # rolled predictions
    lo = make_loop("oracle")
    embs = lo(1, None)
    assert torch.equal(embs[1], -torch.ones(2, 4))                  # cached GT list of image 1
    s0 = make_loop("step0", points=(1, 2))
    assert s0.points == (1,)


def test_sampler_calls_loop_and_loop_scale():
    pytest.importorskip("diffusers")
    from tests.test_model_tiny import tiny_model, inputs, _nonzero_inject
    from twigs.sample.sample import sample
    m = tiny_model("C")
    _nonzero_inject(m)
    z, tw, t, emb, mask, cond = inputs()
    z0 = {"rgb": z, **{k: tw[k] for k in m.twigs}}
    calls = []

    class L:
        points = (1,)

        def __call__(self, i, x0, probs=None):
            calls.append((i, x0.shape))
            return [torch.randn(9, 32), None]

        def compose(self, embs, cur):
            e = torch.zeros(2, 9, 32)
            e[0] = embs[0]
            e[1, :7] = cur[0][1]
            return e, torch.ones(2, 9, dtype=torch.long)

    base, _ = sample(m, cond, (emb, mask), z0, n_steps=3, autocast=False)
    looped, _ = sample(m, cond, (emb, mask), z0, n_steps=3, autocast=False, loop=L())
    assert calls == [(1, z0["seg"].shape)]
    assert not torch.allclose(base["rgb"][0], looped["rgb"][0])
    w0, _ = sample(m, cond, (emb, mask), z0, n_steps=3, autocast=False, loop_w=0.0)
    w1, _ = sample(m, cond, (emb, mask), z0, n_steps=3, autocast=False, loop_w=1.0)
    assert torch.allclose(base["rgb"], w0["rgb"]) and not torch.allclose(base["rgb"], w1["rgb"])


def test_seg_route_layout_and_cond():
    import torch.nn as nn
    from twigs.sample.route import stem_layout, SegRoute
    from twigs.constants import N_SEG
    B = 2
    p = torch.zeros(B, N_SEG, 16, 16)
    p[:, 5, :, :8] = 1.0          # class 5 on the left half
    p[:, 9, :, 8:] = 0.3          # low-confidence class 9 on the right
    x0 = 2 * p - 1
    win, keep = stem_layout(x0, conf=0.4, erode=1)
    assert keep[:, :, :7].all() and not keep[:, :, 7].any() and not keep[:, :, 8:].any()   # eroded edge, low-conf dropped

    class FakeVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def encode(self, x):
            class O:
                pass
            o = O()
            o.latent = torch.ones(x.shape[0], 32, 16, 16)
            return o
    cond = {"seg": (torch.zeros(B, N_SEG, 64, 64), torch.zeros(B, 1, 64, 64), torch.zeros(B)),
            "_cls": {"seg": torch.full((B, 128, 128), N_SEG + 1), "box": torch.zeros(B, 128, 128)},
            "_hint": {"seg": torch.zeros(B, 32, 16, 16)}}
    r = SegRoute(torch.tensor([True, False]), FakeVAE(), points=(3,))
    assert r(2, x0, cond) is None
    new = r(3, x0, cond)
    v, vis, pres = new["seg"]
    assert pres.tolist() == [1.0, 0.0]
    assert vis[0, 0, :, :28].all() and not vis[0, 0, :, 28:].any() and not vis[1].any()
    assert (v[0, 5, :, :28] == 1).all() and v[1].abs().sum() == 0
    ids = new["_cls"]["seg"]
    assert (ids[0, :, :56] == 5).all() and (ids[0, :, 56:] == N_SEG + 1).all() and (ids[1] == N_SEG + 1).all()
    assert new["_hint"]["seg"][0, :, :, :7].abs().sum() > 0 and new["_hint"]["seg"][0, :, :, 7:].abs().sum() == 0
    assert new["_hint"]["seg"][1].abs().sum() == 0


def test_presence_reads():
    lp = make_loop()
    probs = torch.tensor([[0.9, 0.2, 0.6, 0.1, 0.55]] * 3)
    assert lp.ids_from_probs(probs)[0] == [0, 2, 4]
    lp.read = "sample"
    draws = [tuple(lp.ids_from_probs(probs)[0]) for _ in range(200)]
    assert len(set(draws)) > 3                                  # sampled reads keep diversity
    embs = lp(1, None, probs=probs)
    assert embs[0] is not None and embs[2] is None


def test_sampled_seg_read_diversity():
    lp = make_loop()
    lp.read = "sample"
    f = torch.zeros(5, 16, 16)
    f[1] = 0.6
    f[2] = 0.4                       # every cell: 60/40 between classes 1 and 2
    outs = {tuple(lp.sample_layout_ids(f)) for _ in range(20)}
    assert all(set(o) == {1, 2} for o in outs)   # both classes survive (argmax would keep only class 1)
    assert class_ids_from_frac(f) == [1]


def test_precision_reads_topk_agree_last():
    lp = make_loop()
    probs = torch.tensor([[0.9, 0.2, 0.6, 0.1, 0.55]] * 3)
    lp.read, lp.topk = "topk", 2
    assert lp.ids_from_probs(probs)[0] == [0, 2]                # top-2, still above thr
    lp.read = "agree"                                            # seg twig says {1, 2}; presence keeps only 2 (p>.5)
    lp(1, _x0([[1, 2], [1, 2], [1, 2]]), probs=probs)
    assert lp.lists[0] == [2]
    lp.accum = "last"                                            # newest read replaces the list
    lp(2, _x0([[0, 4], [0], [0]]), probs=probs)
    assert sorted(lp.lists[0]) == [0, 4]
