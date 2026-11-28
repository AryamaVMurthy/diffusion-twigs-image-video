"""EditTrainer + edit_sample on CPU with a tiny Sana and fake edit shards."""
import json
import torch
import pytest
from safetensors.torch import save_file


def fake_edit_shard(path, n, seed):
    g = torch.Generator().manual_seed(seed)
    path.mkdir(parents=True)
    m = (torch.rand(n, 128, 128, generator=g) > 0.7).to(torch.uint8) * 255
    t = dict(src_latent=torch.randn(n, 32, 16, 16, generator=g), tgt_latent=torch.randn(n, 32, 16, 16, generator=g),
             hint_mask=torch.randn(n, 32, 16, 16, generator=g).half(), hint_box=torch.randn(n, 32, 16, 16, generator=g).half(),
             hint_pose=torch.randn(n, 32, 16, 16, generator=g).half(), src_mask128=m, tgt_mask128=m.roll(10, 2),
             src_box=torch.tensor([[50.0, 60, 200, 300]]).repeat(n, 1), tgt_box=torch.tensor([[90.0, 60, 240, 300]]).repeat(n, 1),
             kp=torch.rand(n, 17, 3, generator=g) * torch.tensor([512, 512, 1.0]), has_pose=torch.arange(n) % 2 == 0)
    save_file(t, str(path / "maps.safetensors"))
    json.dump(dict(pairs=[dict(text_idx=i % 3, text="the dog moves", vid="v", oid=1, src="0", tgt=str(i), cat="dog") for i in range(n)]),
              open(path / "meta.json", "w"))


@pytest.fixture()
def edit_env(tmp_path, monkeypatch):
    from tests.test_model_tiny import tiny_sana
    from twigs.model.sana import add_lora
    from twigs.edit.model import EditModel, widen_patch_embed
    import twigs.edit.train as T

    def build(twig=False, device="cpu", lora_rank=8, feedback_after=0.6, src_mode="channel"):
        torch.manual_seed(0)
        tr = add_lora(tiny_sana(), rank=lora_rank)
        if src_mode in ("channel", "both"):
            widen_patch_embed(tr)
            tr.patch_embed.proj.requires_grad_(True)
        return EditModel(tr, twig=twig, feedback_after=feedback_after, src_mode=src_mode)
    monkeypatch.setattr(T, "build_edit_model", build)
    for k in range(2):
        fake_edit_shard(tmp_path / f"train_{k}", 10, k)
    fake_edit_shard(tmp_path / "test", 6, 9)
    g = torch.Generator().manual_seed(1)
    save_file({"text_packed": torch.randn(9, 32, generator=g).to(torch.bfloat16), "text_offsets": torch.tensor([0, 3, 6, 9]),
               "null": torch.zeros(1, 32).to(torch.bfloat16)}, str(tmp_path / "text.safetensors"))
    return tmp_path


@pytest.mark.parametrize("twig,src_mode", [(False, "channel"), (True, "channel"), (False, "token"), (True, "token"), (False, "both"), (True, "both")])
def test_edit_trainer_and_sampler(edit_env, twig, src_mode):
    from twigs.edit.train import EditTrainer, edit_sample, build_edit_conditions, present_from_bits
    cfg = dict(twig=twig, lora_rank=8, lr_lora=1e-3, lr_new=1e-3, batch=4, steps=6, warmup=2, p_empty=0.1, p_drop_src=0.1,
               twig_w=0.25, feedback_after=0.6, seed=0, ckpt_steps=[6], src_mode=src_mode)
    tr = EditTrainer(cfg, [str(edit_env / "train_0"), str(edit_env / "train_1")], str(edit_env / "test"), str(edit_env / f"out{twig}{src_mode}"), device="cpu")
    assert tr.store.N == 20
    tr.run()
    rec = [json.loads(l) for l in open(edit_env / f"out{twig}{src_mode}" / "metrics.jsonl")]
    assert any("val_text" in r for r in rec) and (edit_env / f"out{twig}{src_mode}" / "ckpt_6.pt").exists()
    st = tr.val
    idx = torch.arange(3)
    b = st.gather(idx, "cpu")
    pres = present_from_bits([15] * 3, b["has_pose"])
    cond, ncond = build_edit_conditions(b, pres, "cpu"), build_edit_conditions(b, torch.zeros_like(pres), "cpu")
    z = edit_sample(tr.model.eval(), b["src_latent"], st.text(idx, pres[:, 3], "cpu"), st.text(idx, torch.zeros(3, dtype=torch.bool), "cpu"),
                    cond, ncond, n_steps=3, cfg_scale=2.0, seed_noise=torch.randn(3, 32, 16, 16), twig_noise=torch.randn(3, 1, 16, 16))
    assert z["rgb"].shape == (3, 32, 16, 16) and torch.isfinite(z["rgb"]).all() and (("twig" in z) == twig)


def test_change_region_and_latent_blend(edit_env):
    from twigs.edit.train import EditTrainer, edit_sample, build_edit_conditions, present_from_bits, change_region
    cfg = dict(twig=False, lora_rank=8, lr_lora=1e-3, lr_new=1e-3, batch=4, steps=1, warmup=1, p_empty=0.1, p_drop_src=0.1,
               twig_w=0.25, feedback_after=0.6, seed=0, ckpt_steps=[1])
    tr = EditTrainer(cfg, [str(edit_env / "train_0")], str(edit_env / "test"), str(edit_env / "o"), device="cpu")
    st = tr.val
    idx = torch.arange(3)
    b = st.gather(idx, "cpu")
    for k in ("src_mask128", "tgt_mask128"):
        b[k] = torch.zeros_like(b[k])
    b["src_mask128"][:, 20:40, 20:40] = 255
    b["tgt_mask128"][:, 20:40, 50:70] = 255
    b["tgt_box"] = torch.tensor([[200.0, 80, 280, 160]]).repeat(3, 1)
    pres = present_from_bits([1] * 3, b["has_pose"])
    reg = change_region(b, pres[:, 0])
    assert reg.shape == (3, 1, 16, 16) and reg.any() and (~reg).any()
    cond, ncond = build_edit_conditions(b, pres, "cpu"), build_edit_conditions(b, torch.zeros_like(pres), "cpu")
    noise = torch.randn(3, 32, 16, 16)
    z = edit_sample(tr.model.eval(), b["src_latent"], st.text(idx, pres[:, 3], "cpu"), st.text(idx, torch.zeros(3, dtype=torch.bool), "cpu"),
                    cond, ncond, n_steps=4, cfg_scale=1.0, seed_noise=noise, region=reg)
    outside = (~reg).expand_as(z["rgb"])
    assert torch.allclose(z["rgb"][outside], b["src_latent"][outside], atol=1e-5)   # background = source latent exactly


@pytest.mark.parametrize("twig", [False, True])
def test_dual_guidance_reduces_to_cfg(edit_env, twig):
    """src_cfg=1 must equal plain CFG; src_cfg!=1 must change the sample (the source-free branch is live)."""
    from twigs.edit.train import EditTrainer, edit_sample, build_edit_conditions, present_from_bits
    cfg = dict(twig=twig, lora_rank=8, lr_lora=1e-3, lr_new=1e-3, batch=4, steps=2, warmup=1, p_empty=0.1, p_drop_src=0.5,
               twig_w=0.25, feedback_after=0.6, seed=0, ckpt_steps=[2])
    tr = EditTrainer(cfg, [str(edit_env / "train_0")], str(edit_env / "test"), str(edit_env / f"dg{twig}"), device="cpu")
    tr.run()
    st, idx = tr.val, torch.arange(2)
    b = st.gather(idx, "cpu")
    pres = present_from_bits([9] * 2, b["has_pose"])
    cond, ncond = build_edit_conditions(b, pres, "cpu"), build_edit_conditions(b, torch.zeros_like(pres), "cpu")
    args = (tr.model.eval(), b["src_latent"], st.text(idx, pres[:, 3], "cpu"), st.text(idx, torch.zeros(2, dtype=torch.bool), "cpu"), cond, ncond)
    noise, tn = torch.randn(2, 32, 16, 16), torch.randn(2, 1, 16, 16)
    kw = dict(n_steps=3, cfg_scale=2.0, seed_noise=noise, twig_noise=tn)
    base = edit_sample(*args, **kw)["rgb"]
    same = edit_sample(*args, src_cfg=1.0, **kw)["rgb"]
    diff = edit_sample(*args, src_cfg=2.5, **kw)["rgb"]
    assert torch.allclose(base, same, atol=1e-4)
    assert not torch.allclose(base, diff, atol=1e-4)


def test_supplied_target_box_and_anchor(edit_env):
    """Target box comes only from supplied conditions; pose-only uses keypoints, text-only is invalid;
    anchoring with anchor_t=1 is a no-op and anchor_t=0 pins anchored tokens to the anchor at the end."""
    from twigs.edit.train import (EditTrainer, edit_sample, build_edit_conditions, present_from_bits, change_region,
                                  supplied_target_box)
    cfg = dict(twig=False, lora_rank=8, lr_lora=1e-3, lr_new=1e-3, batch=4, steps=1, warmup=1, p_empty=0.1, p_drop_src=0.1,
               twig_w=0.25, feedback_after=0.6, seed=0, ckpt_steps=[1])
    tr = EditTrainer(cfg, [str(edit_env / "train_0")], str(edit_env / "test"), str(edit_env / "anc"), device="cpu")
    st, idx = tr.val, torch.arange(4)
    b = st.gather(idx, "cpu")
    b["tgt_mask128"] = torch.zeros_like(b["tgt_mask128"])
    b["tgt_mask128"][:, 10:20, 30:50] = 255
    b["kp"] = torch.zeros(4, 17, 3)
    b["kp"][:, :, 2] = 1.0
    b["kp"][:, :, 0] = torch.linspace(100, 200, 17)
    b["kp"][:, :, 1] = torch.linspace(50, 150, 17)
    pres = torch.tensor([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.bool)
    box, ok = supplied_target_box(b, pres)
    assert ok.tolist() == [True, True, True, False]
    assert torch.allclose(box[0], b["tgt_box"][0].float())
    assert box[1].tolist() == [120.0, 40.0, 200.0, 80.0]
    assert box[2][0] < 100 and box[2][2] > 200
    # pose-only must not see the (unsupplied) target mask
    reg = change_region(b, torch.tensor([False, False, True, False]), pres=torch.tensor([[0, 0, 1, 0]] * 4, dtype=torch.bool))
    b2 = dict(b, tgt_mask128=torch.zeros_like(b["tgt_mask128"]))
    reg2 = change_region(b2, torch.tensor([False, False, True, False]), pres=torch.tensor([[0, 0, 1, 0]] * 4, dtype=torch.bool))
    assert torch.equal(reg, reg2)
    p15 = present_from_bits([15] * 4, b["has_pose"])
    cond, ncond = build_edit_conditions(b, p15, "cpu"), build_edit_conditions(b, torch.zeros_like(p15), "cpu")
    args = (tr.model.eval(), b["src_latent"], st.text(idx, p15[:, 3], "cpu"), st.text(idx, torch.zeros(4, dtype=torch.bool), "cpu"), cond, ncond)
    noise, anc = torch.randn(4, 32, 16, 16), torch.randn(4, 32, 16, 16)
    am = torch.zeros(4, 1, 16, 16)
    am[:, :, 4:8, 4:8] = 1
    base = edit_sample(*args, n_steps=4, seed_noise=noise)["rgb"]
    off = edit_sample(*args, n_steps=4, seed_noise=noise, anchor=anc, anchor_mask=am, anchor_t=1.0)["rgb"]
    assert torch.allclose(base, off)
    on = edit_sample(*args, n_steps=4, seed_noise=noise, anchor=anc, anchor_mask=am, anchor_t=-1.0)["rgb"]
    assert torch.allclose(on[:, :, 4:8, 4:8], anc[:, :, 4:8, 4:8], atol=1e-4)


def test_edit_init_from_continues(edit_env):
    from twigs.edit.train import EditTrainer
    cfg = dict(twig=False, lora_rank=8, lr_lora=1e-3, lr_new=1e-3, batch=4, steps=2, warmup=2, p_empty=0.1, p_drop_src=0.1,
               twig_w=0.25, feedback_after=0.6, seed=0, ckpt_steps=[2])
    tr = EditTrainer(cfg, [str(edit_env / "train_0")], str(edit_env / "test"), str(edit_env / "i0"), device="cpu")
    tr.run()
    tr2 = EditTrainer(dict(cfg, steps=4, ckpt_steps=[4], seed=1), [str(edit_env / "train_0")], str(edit_env / "test"), str(edit_env / "i1"), device="cpu")
    tr2.init_from(str(edit_env / "i0" / "ckpt_2.pt"))
    assert tr2.step == 2 and tr2.warm0 == 2
    sd0 = tr.model.trainable_state_dict()
    assert all(torch.equal(v, tr2.model.trainable_state_dict()[k]) for k, v in sd0.items())
    tr2.run()
    assert tr2.step == 4 and (edit_env / "i1" / "ckpt_4.pt").exists()
