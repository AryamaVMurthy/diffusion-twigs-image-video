"""Time grid + solvers over the joint state (plan §6). One solver instance per state key."""
import copy

import torch

from twigs.constants import FLOW_SHIFT


def time_grid(n_steps, shift=FLOW_SHIFT, device="cpu"):
    s = torch.linspace(1.0, 0.0, n_steps + 1, device=device)
    return shift * s / (1 + (shift - 1) * s)


class EulerSolver:
    def __init__(self, n_steps, device, keys=None, sched_config=None):
        self.ts = time_grid(n_steps, device=device)

    def step(self, i, key, v, z):
        return z + (self.ts[i + 1] - self.ts[i]) * v


SANA_DPM_CONFIG = dict(
    algorithm_type="dpmsolver++", beta_end=0.02, beta_schedule="linear", beta_start=0.0001,
    euler_at_final=False, final_sigmas_type="zero", flow_shift=FLOW_SHIFT, lower_order_final=True,
    num_train_timesteps=1000, prediction_type="flow_prediction", solver_order=2, solver_type="midpoint",
    steps_offset=0, thresholding=False, timestep_spacing="linspace", use_flow_sigmas=True,
    use_karras_sigmas=False, use_exponential_sigmas=False, use_beta_sigmas=False, use_lu_lambdas=False,
)


class DPMSolver2M:
    """Sana's native DPM-Solver++(2M) with flow sigmas; per-state histories."""

    def __init__(self, n_steps, device, keys, sched_config=None):
        from diffusers import DPMSolverMultistepScheduler
        base = DPMSolverMultistepScheduler.from_config(sched_config or SANA_DPM_CONFIG)
        base.set_timesteps(n_steps, device=device)
        self.ts = base.sigmas.to(device).float()
        self.timesteps = base.timesteps
        self.s = {k: copy.deepcopy(base) for k in keys}

    def step(self, i, key, v, z):
        return self.s[key].step(v, self.timesteps[i], z, return_dict=False)[0]


def make_solver(name, n_steps, device, keys, sched_config=None):
    if name == "dpm2m":
        return DPMSolver2M(n_steps, device, keys, sched_config)
    if name == "euler":
        return EulerSolver(n_steps, device)
    raise ValueError(name)
