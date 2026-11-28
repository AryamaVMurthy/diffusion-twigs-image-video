"""Fixed constants shared by every stage. Changing any of these invalidates caches/checkpoints."""

SANA_REPO = "Efficient-Large-Model/Sana_600M_512px_diffusers"

TWIGS = ("seg", "depth", "box")            # evolving internal states
SPATIAL = ("seg", "depth", "box")          # spatial external conditions
COND_MODS = ("text", "seg", "depth", "box")  # bit order of the subset bitmask
CH = {"seg": 133, "depth": 1, "box": 80}

N_SEG = 133   # COCO panoptic categories
N_BOX = 80    # COCO thing categories
VOID = 255

RES = 512        # image resolution
GRID = 16        # token grid (512 / 32)
COND_RES = 64    # fixed-condition resolution
CELL = RES // GRID   # 32 px per token cell

INJECT_BLOCKS = (0, 9, 18)
ENC_CH = 64
VAE_SCALE = 0.41407
FLOW_SHIFT = 3.0
TWIG_LOSS_W = 0.25
