"""Load frozen Sana pieces, add LoRA, build TwigModel."""
import torch

from twigs.constants import SANA_REPO

LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0"]


def load_transformer(dtype=torch.bfloat16, device="cuda"):
    from diffusers import SanaTransformer2DModel
    tr = SanaTransformer2DModel.from_pretrained(SANA_REPO, subfolder="transformer", torch_dtype=dtype)
    return tr.to(device)


def load_vae(dtype=torch.float32, device="cuda"):
    from diffusers import AutoencoderDC
    return AutoencoderDC.from_pretrained(SANA_REPO, subfolder="vae", torch_dtype=dtype).to(device).eval().requires_grad_(False)


def add_lora(tr, rank=8, alpha=8):
    from peft import LoraConfig
    tr.requires_grad_(False)
    tr.add_adapter(LoraConfig(r=rank, lora_alpha=alpha, init_lora_weights="gaussian", target_modules=LORA_TARGETS))
    for n, p in tr.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
        else:
            p.requires_grad_(False)
    return tr


def build_model(variant: str, twigs=None, device="cuda", lora_rank=8, twig_param="x0", twig_stopgrad=False,
                hints=False, class_emb=False, cnet_blocks=0):
    from twigs.model.twig_model import TwigModel
    from twigs.constants import TWIGS
    tr = add_lora(load_transformer(device=device), rank=lora_rank)
    model = TwigModel(tr, variant, twigs=twigs or TWIGS, twig_param=twig_param, twig_stopgrad=twig_stopgrad,
                      hints=hints, class_emb=class_emb, cnet_blocks=cnet_blocks)
    for mod in model.new_modules():
        mod.to(device=device, dtype=torch.float32)
    return model


def assert_frozen(model):
    bad = [n for n, p in model.tr.named_parameters() if p.requires_grad and "lora_" not in n]
    assert not bad, f"non-LoRA trunk params are trainable: {bad[:5]}"


def param_counts(model):
    c = {"lora": 0, "fixed_enc": 0, "evol_enc": 0, "heads": 0, "to_hidden": 0, "inject": 0, "frozen": 0}
    c.setdefault("hint_proj", 0), c.setdefault("cls_enc", 0)
    for k in ("cnet", "cnet_in", "cnet_out"):
        c.setdefault(k, 0)
    for n, p in model.named_parameters():
        if not p.requires_grad:
            c["frozen"] += p.numel()
        elif "lora_" in n:
            c["lora"] += p.numel()
        else:
            c[n.split(".")[0]] += p.numel()
    c["trainable_total"] = sum(v for k, v in c.items() if k != "frozen")
    return c
