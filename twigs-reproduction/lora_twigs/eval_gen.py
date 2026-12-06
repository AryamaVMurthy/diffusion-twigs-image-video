"""Stage 3: generate LoRAs at target property values, plug into Qwen, measure the realised properties.

Reports per method: MAE(target y_sent, realised y_sent), Spearman(target, realised),
realised y_loss (capability damage), and the nearest-zoo-neighbour distance (memorisation check).
"""
import argparse, json
import torch
from transformers import AutoTokenizer
from twigs_lora import Model, sample, unflatten, PROPS
from lora_zoo import attach, set_delta, measure, load_lm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--zoo", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--targets", type=int, default=9)
    ap.add_argument("--per", type=int, default=4); ap.add_argument("--ws", default="1,2,3")
    ap.add_argument("--modes", default="sent,sent+loss")
    ap.add_argument("--steps", type=int, default=100); ap.add_argument("--rank", type=int, default=0)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, weights_only=False); st = ck["stats"]
    gen = Model(ck["args"]["method"], ck["N"], ck["P"], ck["args"]["D"], ck["args"]["depth"]).cuda()
    gen.load_state_dict(ck["model"]); gen.eval()

    from twigs_lora import Zoo
    zoo = Zoo(a.zoo, ck["P"])
    ys = zoo.Y[:, 0]
    lo, hi = ys.quantile(0.05).item(), ys.quantile(0.95).item()
    targets = torch.linspace(lo, hi, a.targets)

    data = json.load(open(a.data))
    tok = AutoTokenizer.from_pretrained(a.model); tok.pad_token = tok.pad_token or tok.eos_token
    lm = load_lm(a.model, torch.float16).cuda()
    meta = torch.load(sorted(__import__("glob").glob(f"{a.zoo}/lora_*.pt"))[0])["meta"]
    targets_mod = sorted({k.split(".")[1] for k in unflatten(zoo.X[0], st["layout"], st["P"])})
    mods = attach(lm, meta["layers"], targets_mod, meta["r"], alpha=2 * meta["r"])

    import orx_run as orx
    method = ck["args"]["method"]
    ws = [1.0] if method == "joint" else [float(v) for v in a.ws.split(",")]
    modes = a.modes.split(",")
    loss_target = zoo.Y[:, 1].quantile(0.10).item()     # 2-property mode: low capability damage
    run = orx.progress(total=len(ws) * len(modes) * a.targets * a.per, unit="loras", rank=a.rank)
    rank = lambda v: v.argsort().argsort().float()
    out, n = {"summaries": [], "rows": []}, 0
    for mode in modes:
        for w in ws:
            torch.manual_seed(0)
            rows = []
            for tv in targets:
                yc = torch.zeros(a.per, len(PROPS)); mask = torch.zeros_like(yc)
                yc[:, 0] = (tv - st["ym"][0]) / st["ys"][0]; mask[:, 0] = 1
                if mode == "sent+loss":
                    yc[:, 1] = (loss_target - st["ym"][1]) / st["ys"][1]; mask[:, 1] = 1
                x, _ = sample(gen, ck["N"], ck["P"], yc.cuda(), mask.cuda(), steps=a.steps, w=w,
                              xlim=st["xlim"].cuda(), ylim=st["ylim"].cuda())
                x = x.cpu() * st["xs"]
                for j in range(a.per):
                    norm_ratio = (x[j].norm() / zoo.X.flatten(1).norm(dim=1).median()).item()
                    nn_d = ((zoo.X - x[j]).flatten(1).norm(dim=1) / zoo.X.flatten(1).norm(dim=1)).min().item()
                    set_delta(mods, unflatten(x[j], st["layout"], st["P"]))
                    p = measure(lm, tok, data)
                    rows.append({"mode": mode, "w": w, "target": tv.item(), **p, "nn_rel_dist": nn_d, "norm_ratio": norm_ratio})
                    print(rows[-1], flush=True)
                    n += 1; run.step(n)
            t = torch.tensor([r["target"] for r in rows]); y = torch.tensor([r["y_sent"] for r in rows])
            yl = torch.tensor([r["y_loss"] for r in rows])
            summ = {"method": method, "seed": ck["args"]["seed"], "w": w, "mode": mode,
                    "mae_sent": (t - y).abs().mean().item(),
                    "spearman": torch.corrcoef(torch.stack([rank(t), rank(y)]))[0, 1].item(),
                    "mean_y_loss": yl.mean().item(),
                    "mae_loss": (yl - loss_target).abs().mean().item() if mode == "sent+loss" else None,
                    "loss_target": loss_target if mode == "sent+loss" else None,
                    "mean_norm_ratio": sum(r["norm_ratio"] for r in rows) / len(rows),
                    "mean_nn_rel_dist": sum(r["nn_rel_dist"] for r in rows) / len(rows)}
            print("SUMMARY", json.dumps(summ), flush=True)
            out["summaries"].append(summ); out["rows"] += rows
            json.dump(out, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
