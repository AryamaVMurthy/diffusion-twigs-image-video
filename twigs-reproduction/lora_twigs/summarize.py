"""Aggregate eval jsons (method x mode x w, averaged over seeds) + retrieval baselines; emit ::orx:: rows."""
import glob, json, sys, torch
import orx_run as orx
from twigs_lora import Zoo
out, zoo_dir = sys.argv[1], sys.argv[2]
run = orx.progress(total=1, unit="summary")
summ = [s for f in sorted(glob.glob(f"{out}/eval_*.json")) for s in json.load(open(f))["summaries"]]
groups = {}
for s in summ: groups.setdefault((s["method"], s["mode"], s["w"]), []).append(s)
agg = {}
for (m, mode, w), v in sorted(groups.items()):
    mean = lambda k: None if v[0][k] is None else sum(x[k] for x in v) / len(v)
    agg[(m, mode, w)] = r = {k: mean(k) for k in ("mae_sent", "spearman", "mean_y_loss", "mae_loss", "mean_nn_rel_dist", "mean_norm_ratio")}
    run.row("evals", config=f"{m} {mode} w={w:g}", mae_sent=r["mae_sent"], spearman=r["spearman"],
            mean_y_loss=r["mean_y_loss"], mae_loss=r["mae_loss"] if r["mae_loss"] is not None else float("nan"),
            nn_rel_dist=r["mean_nn_rel_dist"], norm_ratio=r["mean_norm_ratio"], seeds=len(v))
# retrieval baselines over the training split, same targets as eval
ck = torch.load(sorted(glob.glob(f"{out}/*_s0.pt"))[0], weights_only=False)
zoo = Zoo(zoo_dir, ck["P"]); tr = torch.ones(len(zoo.Y), dtype=torch.bool); tr[ck["val_idx"]] = False
Y = zoo.Y[tr]; ys = zoo.Y[:, 0]
t = torch.linspace(ys.quantile(0.05).item(), ys.quantile(0.95).item(), 9)
ret = (Y[:, 0][None] - t[:, None]).abs().argmin(1)
ret_sent = (Y[ret, 0] - t).abs().mean().item()
lt = zoo.Y[:, 1].quantile(0.10).item(); sd = zoo.Y.std(0)
ret2 = ((Y[:, 0][None] - t[:, None]).abs() / sd[0] + (Y[:, 1][None] - lt).abs() / sd[1]).argmin(1)
ret2_sent, ret2_loss = (Y[ret2, 0] - t).abs().mean().item(), (Y[ret2, 1] - lt).abs().mean().item()
run.row("evals", config="retrieval sent", mae_sent=ret_sent, spearman=float("nan"), mean_y_loss=Y[ret, 1].mean().item(),
        mae_loss=float("nan"), nn_rel_dist=0.0, seeds=0)
run.row("evals", config="retrieval sent+loss", mae_sent=ret2_sent, spearman=float("nan"), mean_y_loss=Y[ret2, 1].mean().item(),
        mae_loss=ret2_loss, nn_rel_dist=0.0, seeds=0)
best = lambda m, mode: min((r["mae_sent"] for (mm, mo, w), r in agg.items() if mm == m and mo == mode), default=None)
at1 = lambda m, mode, k="mae_sent": agg.get((m, mode, 1.0), {}).get(k)
final = {"mae_joint": at1("joint", "sent"), "mae_twigs_w1": at1("twigs", "sent"), "mae_cfg_w1": at1("cfg", "sent"),
         "mae_twigs_best": best("twigs", "sent"), "mae_cfg_best": best("cfg", "sent"), "mae_retrieval": ret_sent,
         "mae2_joint": at1("joint", "sent+loss"), "mae2_twigs_w1": at1("twigs", "sent+loss"), "mae2_cfg_w1": at1("cfg", "sent+loss"),
         "maeloss_joint": at1("joint", "sent+loss", "mae_loss"), "maeloss_twigs_w1": at1("twigs", "sent+loss", "mae_loss"),
         "maeloss_cfg_w1": at1("cfg", "sent+loss", "mae_loss"), "mae2_retrieval": ret2_sent, "maeloss_retrieval": ret2_loss}
run.step(1, **{k: v for k, v in final.items() if v is not None})
print("FINAL", json.dumps(final), flush=True)
for k, r in agg.items(): print("AGG", k, json.dumps(r))
