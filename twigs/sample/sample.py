"""Joint sampling loop with feedback interventions and joint-condition CFG (plan §6)."""
import torch

from twigs.sample.solvers import make_solver

FEEDBACK = ("on", "off", "frozen", "shuffled", "oracle")


def _intervene(z_tw, z_init, feedback, perm, t, oracle=None):
    if feedback == "on" or not z_tw:
        return None, True
    if feedback == "off":
        return None, False
    if feedback == "frozen":
        return {m: z_init[m] for m in z_tw}, True
    if feedback == "shuffled":
        return {m: z_tw[m][perm] for m in z_tw}, True
    if feedback == "oracle":
        return {m: (1 - t) * oracle[m] + t * z_init[m] for m in z_tw}, True
    raise ValueError(feedback)


@torch.no_grad()
def sample(model, cond, text, z_init, solver="dpm2m", n_steps=20, feedback="on", cfg_scale=1.0,
           null_cond=None, null_text=None, snapshot_steps=(), perm=None, oracle=None, autocast=True,
           mid_text=None, cfg_text=None, loop=None, loop_w=0.0, route=None):
    """cfg_text + mid_text: compositional guidance  u + cfg_scale*(v_c - u) + cfg_text*(v - v_c), where v_c sees the
    spatial conditions (and their class-list prompt) but not the caption. cfg_text == cfg_scale is plain CFG.
    R5 loops: loop (twigs.sample.loop.ClassListLoop) rewrites the conditional text at its points from the seg stem's
    x0 estimate (discrete loop); loop_w > 0 adds loop_w * (v_c[feedback on] - v_c[feedback off]) (continuous loop scale)."""
    keys = ["rgb", *model.twigs]
    dev, B = z_init["rgb"].device, z_init["rgb"].shape[0]
    S = make_solver(solver, n_steps, dev, keys)
    z = {k: z_init[k].clone().float() for k in keys}
    snaps = {}
    for i in range(n_steps):
        t = S.ts[i]
        tb = t.expand(B)
        z_tw = {m: z[m] for m in model.twigs}
        z_inj, inj_on = _intervene(z_tw, z_init, feedback, perm, t, oracle)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast and dev.type == "cuda"):
            v_rgb, v_tw = model(z["rgb"], z_tw, tb, *text, cond, z_inject=z_inj, inject_evolving=inj_on)
            if cfg_scale != 1.0 or cfg_text is not None:
                u_rgb, u_tw = model(z["rgb"], z_tw, tb, *null_text, null_cond, z_inject=z_inj, inject_evolving=inj_on)
            if cfg_text is not None:
                c_rgb, c_tw = model(z["rgb"], z_tw, tb, *mid_text, cond, z_inject=z_inj, inject_evolving=inj_on)
            if loop_w and model.variant == "C" and inj_on:
                o_rgb, o_tw = model(z["rgb"], z_tw, tb, *text, cond, z_inject=z_inj, inject_evolving=False)
        v = {"rgb": v_rgb.float(), **{m: x.float() for m, x in v_tw.items()}}
        if cfg_text is not None:
            u = {"rgb": u_rgb.float(), **{m: x.float() for m, x in u_tw.items()}}
            c = {"rgb": c_rgb.float(), **{m: x.float() for m, x in c_tw.items()}}
            v = {k: u[k] + cfg_scale * (c[k] - u[k]) + cfg_text * (v[k] - c[k]) for k in keys}
        elif cfg_scale != 1.0:
            u = {"rgb": u_rgb.float(), **{m: x.float() for m, x in u_tw.items()}}
            v = {k: u[k] + cfg_scale * (v[k] - u[k]) for k in keys}
        if loop_w and model.variant == "C" and inj_on:
            vc = {"rgb": v_rgb.float(), **{m: x.float() for m, x in v_tw.items()}}
            vo = {"rgb": o_rgb.float(), **{m: x.float() for m, x in o_tw.items()}}
            v = {k: v[k] + loop_w * (vc[k] - vo[k]) for k in keys}
        if route is not None and i in route.points and "seg" in z:
            newc = route(i, z["seg"] - t * v["seg"], cond)
            if newc is not None:
                cond = newc
        if loop is not None and i in loop.points:
            probs = None
            if getattr(loop, "presence", None) is not None:      # property twig reads the trunk's conditional features
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast and dev.type == "cuda"):
                    model(z["rgb"], z_tw, tb, *text, cond, z_inject=z_inj, inject_evolving=inj_on)
                h = model._h.transpose(1, 2).reshape(B, model.d, model.grid, model.grid).float()
                probs = torch.sigmoid(loop.presence(h, tb).float()).cpu()
            embs = loop(i, (z["seg"] - t * v["seg"]) if "seg" in z else None, probs=probs)
            if embs is not None:
                text = loop.compose(embs, text)
        if i in snapshot_steps:
            snaps[i] = {k: (z[k] - t * v[k]).cpu() for k in keys}
        z = {k: S.step(i, k, v[k], z[k]) for k in keys}
    return z, snaps
