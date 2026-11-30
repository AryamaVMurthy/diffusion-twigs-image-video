"""Frozen denoisers for the matched, unconditional presence-twig comparison."""
import inspect
import os
from pathlib import Path

import torch

from twigs.constants import GRID, RES, SANA_REPO, VAE_SCALE
from twigs.eval.run import _u8
from twigs.sample.loop import pad

PIXEL_REPO = "nvidia/PixelDiT-1300M-1024px"
PIXEL_REV = "7c63b99a7a399918a1d6478b095698a65f664847"
SANA_REV = "83d7a190bfd1fd070570a793d2dab5c7a3231b9d"
GEMMA = "Efficient-Large-Model/gemma-2-2b-it"


def load_pixeldit():
    from huggingface_hub import hf_hub_download
    from pixdit_core.pixeldit_t2i import PixDiT_T2I

    with torch.device("meta"):
        net = PixDiT_T2I(
            in_channels=3, patch_size=16, num_groups=24, hidden_size=1536,
            pixel_hidden_size=16, pixel_attn_hidden_size=1152, pixel_num_groups=16,
            patch_depth=14, pixel_depth=2, num_text_blocks=4, txt_embed_dim=2304,
            txt_max_length=300, use_text_rope=True, text_rope_theta=10000.0,
            repa_encoder_index=-1,
        )
    path = os.getenv("PIXELDIT_WEIGHTS") or hf_hub_download(
        PIXEL_REPO, "pixeldit_t2i_v1.pth", revision=PIXEL_REV)
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = ckpt.get("state_dict", ckpt)
    net.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith("core.")}, strict=True, assign=True)
    return net


class FrozenBackbone:
    def __init__(self, name, device):
        self.name, self.device, self.dtype = name, device, torch.float16
        self.cache = {}
        if name == "sana":
            from diffusers import AutoencoderDC, SanaPipeline, SanaTransformer2DModel

            self.encoder = SanaPipeline.from_pretrained(
                SANA_REPO, revision=SANA_REV, transformer=None, vae=None, torch_dtype=self.dtype)
            self.encoder.text_encoder.to(device).eval().requires_grad_(False)
            self.chi = inspect.signature(SanaPipeline.__call__).parameters["complex_human_instruction"].default
            self.net = SanaTransformer2DModel.from_pretrained(
                SANA_REPO, revision=SANA_REV, subfolder="transformer", torch_dtype=self.dtype)
            self.vae = AutoencoderDC.from_pretrained(
                SANA_REPO, revision=SANA_REV, subfolder="vae", torch_dtype=torch.float32
            ).to(device).eval().requires_grad_(False)
            channels = self.net.config.in_channels
            self.shape = (channels, GRID, GRID)
            self.width = self.net.proj_out.in_features
            self.grid = GRID
            self.net.proj_out.register_forward_pre_hook(self._capture_sana)
        elif name == "pixeldit":
            from transformers import AutoModel, AutoTokenizer
            import yaml

            self.tok = AutoTokenizer.from_pretrained(GEMMA, padding_side="right")
            self.encoder = AutoModel.from_pretrained(GEMMA, torch_dtype=self.dtype).to(device).eval().requires_grad_(False)
            config = Path(os.environ["PIXELDIT_SOURCE"]) / "t2i/configs/PixelDiT_1024px_pixel_diffusion_stage3.yaml"
            self.chi = "\n".join(yaml.safe_load(config.read_text())["text_encoder"]["chi_prompt"])
            self.net = load_pixeldit()
            self.net.patch_blocks[-1].register_forward_hook(self._capture_pixel)
            self.shape, self.width, self.grid = (3, RES, RES), 1536, RES // 16
        else:
            raise ValueError(name)
        self.net.to(device=device, dtype=self.dtype).eval().requires_grad_(False)
        self.hidden = None

    def _capture_sana(self, _module, args):
        self.hidden = args[0]

    def _capture_pixel(self, _module, _args, result):
        self.hidden = result[0]

    @torch.no_grad()
    def encode(self, prompts):
        missing = list(dict.fromkeys(p for p in prompts if p not in self.cache))
        if missing:
            if self.name == "sana":
                e, m, _, _ = self.encoder.encode_prompt(
                    missing, device=self.device, do_classifier_free_guidance=False,
                    max_sequence_length=300, complex_human_instruction=self.chi)
                self.cache.update((p, h[mask.bool()].cpu()) for p, h, mask in zip(missing, e, m))
            else:
                # PixelDiT uses fixed-length padded Gemma embeddings, including for the empty prompt.
                length = len(self.tok.encode(self.chi)) + 298
                texts = [self.chi + p if p else "" for p in missing]
                # Encode the negative prompt independently at its native length, as upstream does.
                for prompt, text in zip(missing, texts):
                    tok = self.tok(text, max_length=length if prompt else 300, padding="max_length",
                                   truncation=True, return_tensors="pt").to(self.device)
                    hidden = self.encoder(**tok, use_cache=False).last_hidden_state
                    self.cache[prompt] = torch.cat([hidden[0, :1], hidden[0, -299:]]).cpu()
            # Bound CPU cache use when sampled class lists are mostly unique.
            if len(self.cache) > 256:
                self.cache = {p: self.cache[p] for p in set(prompts) | {""} if p in self.cache}
        return [self.cache[p] for p in prompts]

    def text(self, prompts):
        return pad(self.encode(prompts), self.device)

    @torch.no_grad()
    def read(self, z, t, text):
        emb, mask = text
        x = z.to(self.dtype)
        if self.name == "sana":
            v = self.net(x, timestep=t * 1000, encoder_hidden_states=emb.to(self.dtype),
                         encoder_attention_mask=mask, return_dict=False)[0]
        else:
            v = self.net(x, (t * 1000).to(self.dtype), emb.to(self.dtype))
        h = self.hidden.transpose(1, 2).reshape(len(z), self.width, self.grid, self.grid)
        self.hidden = None
        return v.float(), h.float()

    @torch.no_grad()
    def clean(self, rgb):
        x = rgb.permute(0, 3, 1, 2).to(self.device, dtype=torch.float32) / 127.5 - 1
        if self.name == "sana":
            return self.vae.encode(x).latent * VAE_SCALE
        return x

    @torch.no_grad()
    def decode(self, z):
        if self.name == "sana":
            z = self.vae.decode(z / VAE_SCALE).sample
        return _u8(z)
