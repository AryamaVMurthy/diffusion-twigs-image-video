from dataclasses import dataclass, field, asdict, fields

import os

import yaml


@dataclass
class TrainConfig:
    name: str = "C"
    variant: str = "C"
    twigs: list = field(default_factory=lambda: ["seg", "depth", "box"])
    steps: int = 4000
    batch: int = 32
    lr_lora: float = 1e-4
    lr_new: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 200
    grad_clip: float = 1.0
    seed: int = 0
    lora_rank: int = 8
    twig_w: float = 0.25
    t_scheme: str = "shifted_logit_normal"
    p_empty: float = 0.1
    p_partial: float = 0.3
    ckpt_steps: list = field(default_factory=lambda: [1000, 2000, 4000])
    log_every: int = 10
    gradscale_every: int = 100
    overfit: int = 0          # >0: train on the first N images only
    val_n: int = 64
    sample_n: int = 8
    compile: bool = False
    hints: bool = False          # H1: DC-AE latents of 512 px condition renders
    class_emb: bool = False      # H2: learned per-pixel class embeddings for seg/box
    cnet_blocks: int = 0
    class_text: bool = False
    class_text_append: bool = False   # H6: also append the class list to the caption when both exist     # H4: class-list prompt from the supplied seg/box when no caption is given         # H3: ControlNet-style copy of the first K trunk blocks
    twig_stopgrad: bool = False  # follow-up: twig losses do not backprop into the trunk/LoRA
    twig_param: str = "x0"
    mods: list = field(default_factory=lambda: ["text", "seg", "depth", "box"])   # R5: ["text","seg","depth"] = no boxes
    list_dropout: float = 0.0
    route_p: float = 0.0        # R5 T-L: prob. a seg-absent row gets the model's own twig layout as a partial seg condition
    route_t: list = field(default_factory=lambda: [0.6, 0.85])   # noise level the routed twig is read at (= loop points)
    route_conf: float = 0.4
    route_erode: int = 1   # R5 T-B/T-C: on seg-absent rows, append the GT seg class list with this probability      # "x0": heads predict clean twig, v = (z_t - x0)/max(t, 0.05); "v": PDF-style direct v

    @staticmethod
    def load(path, **over):
        d = yaml.safe_load(open(path)) or {}
        if d.get("base"):
            bp = d.pop("base")
            if not os.path.exists(bp):      # Modal path (/root/configs) -> resolve next to this config file
                bp = os.path.join(os.path.dirname(os.path.abspath(path)), os.path.basename(bp))
            base = yaml.safe_load(open(bp))
            base.update(d)
            d = base
        d.update({k: v for k, v in over.items() if v is not None})
        names = {f.name for f in fields(TrainConfig)}
        return TrainConfig(**{k: v for k, v in d.items() if k in names})

    def to_dict(self):
        return asdict(self)
