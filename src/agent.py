#!/usr/bin/env python
"""
PPO agent — Sood et al.'s Table 1 hyperparameters, exactly.

Every value below is theirs. Two are easy to get silently wrong and are called out:

  log_std_init = -1   Stated verbatim in their section 5.2 and NOT the SB3 default,
                      which is 0.0. Getting this wrong changes the initial action
                      entropy by a factor of e and would quietly alter exploration.
  n_steps = 756       Their text says "the rollout buffer size was set to
                      n_steps = 252*3*n_envs" while Table 1 says 756 = 252*3. These
                      reconcile ONLY under SB3 semantics, where n_steps is PER
                      ENVIRONMENT and the total buffer is 756*10 = 7560. Implemented
                      as the per-env 756, matching the table.

The `[64,64]` tanh architecture happens to coincide with the SB3 default; it is set
explicitly anyway so that a future SB3 default change cannot silently move it.

Reward initialisation. The reference's D_t (differential Sharpe ratio) is 0/0 at its own stated
A_0 = B_0 = 0. The choice made here -- suppress the first reward while still updating
the moments -- is OURS, not theirs, and is printed by `describe_config()` so it appears
in every training log.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from env import MarketData, PortfolioEnv

# ----------------------------------------------------------------- their Table 1
TOTAL_TIMESTEPS = 7_500_000
N_ENVS = 10
N_STEPS = 756            # per environment (SB3 semantics); 252*3
BATCH_SIZE = 1260        # 252*5
N_EPOCHS = 16
GAMMA = 0.9
GAE_LAMBDA = 0.9
CLIP_RANGE = 0.25
LR_INITIAL = 3e-4
LR_FINAL = 1e-5

# stated in their section 5.2
NET_ARCH = [64, 64]
ACTIVATION = "tanh"
LOG_STD_INIT = -1.0      # NOT the SB3 default (0.0)


@dataclass
class AgentConfig:
    """Frozen record of what was actually run. Written beside every checkpoint."""

    total_timesteps: int = TOTAL_TIMESTEPS
    n_envs: int = N_ENVS
    n_steps: int = N_STEPS
    batch_size: int = BATCH_SIZE
    n_epochs: int = N_EPOCHS
    gamma: float = GAMMA
    gae_lambda: float = GAE_LAMBDA
    clip_range: float = CLIP_RANGE
    lr_initial: float = LR_INITIAL
    lr_final: float = LR_FINAL
    net_arch: list = field(default_factory=lambda: list(NET_ARCH))
    activation: str = ACTIVATION
    log_std_init: float = LOG_STD_INIT
    seed: int = 0
    # ---- ours, not theirs -------------------------------------------------
    dsr_warmup: int = 1
    dsr_var_floor: float = 0.0
    carry_moments: bool = False
    vec_env: str = "dummy"
    ours_not_theirs: dict = field(default_factory=lambda: {
        "dsr_warmup": ("D_1 is 0/0 at the paper's A_0=B_0=0; the first reward is "
                       "suppressed while the moments still update"),
        "vec_env": ("paper uses SubprocVecEnv; DummyVecEnv is the default here so that "
                    "agents can be parallelised across cores without oversubscribing "
                    "them (the PPO optimiser, not the env, dominates wall-clock). Set vec_env='subproc' to match "
                    "them exactly. Rollouts are statistically equivalent."),
        "obs_padding": "observation last-row slots beyond VIX are zeros (unspecified in the reference)",
    })

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def linear_schedule(initial: float = LR_INITIAL,
                    final: float = LR_FINAL) -> Callable[[float], float]:
    """SB3 passes progress_remaining, falling 1.0 -> 0.0.

    Their wording: "a decaying function of the current progress remaining, starting
    from 3e-4, annealed to a final value of 1e-5".
    """
    def schedule(progress_remaining: float) -> float:
        return final + (initial - final) * progress_remaining
    return schedule


def make_env_fn(market: MarketData, start: int, end: int, seed: int,
                dsr_warmup: int = 1, monitor: bool = True,
                dsr_var_floor: float = 0.0,
                carry_moments: bool = False) -> Callable[[], object]:
    """Factory for one environment instance. `market` is shared read-only."""
    def _init():
        env = PortfolioEnv(market, start=start, end=end, dsr_warmup=dsr_warmup,
                           dsr_var_floor=dsr_var_floor, carry_moments=carry_moments)
        env.reset(seed=seed)
        return Monitor(env) if monitor else env
    return _init


def make_vec_env(market: MarketData, start: int, end: int, seed: int,
                 n_envs: int = N_ENVS, kind: str = "dummy", dsr_warmup: int = 1,
                 dsr_var_floor: float = 0.0, carry_moments: bool = False):
    fns = [make_env_fn(market, start, end, seed + i, dsr_warmup,
                       dsr_var_floor=dsr_var_floor, carry_moments=carry_moments)
           for i in range(n_envs)]
    if kind == "subproc":
        return SubprocVecEnv(fns)
    if kind == "dummy":
        return DummyVecEnv(fns)
    raise ValueError(f"vec_env must be 'dummy' or 'subproc', got {kind!r}")


def build_ppo(market: MarketData, start: int, end: int, cfg: AgentConfig,
              seed_policy: PPO | None = None, verbose: int = 0) -> PPO:
    """Construct a PPO with their Table 1 values.

    `seed_policy`, when given, supplies the previous window's best agent's parameters —
    the paper's chaining rule ("this agent is used as a seed policy for the next group
    of 5 agents").
    """
    import torch

    vec = make_vec_env(market, start, end, cfg.seed, cfg.n_envs, cfg.vec_env,
                       cfg.dsr_warmup, getattr(cfg, "dsr_var_floor", 0.0),
                       getattr(cfg, "carry_moments", False))
    activation = {"tanh": torch.nn.Tanh, "relu": torch.nn.ReLU}[cfg.activation]

    model = PPO(
        "MlpPolicy", vec,
        learning_rate=linear_schedule(cfg.lr_initial, cfg.lr_final),
        n_steps=cfg.n_steps,
        batch_size=cfg.batch_size,
        n_epochs=cfg.n_epochs,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        clip_range=cfg.clip_range,
        seed=cfg.seed,
        verbose=verbose,
        device="cpu",          # small MLP; GPU transfer/launch overhead outweighs the gain
        policy_kwargs={
            "net_arch": dict(pi=list(cfg.net_arch), vf=list(cfg.net_arch)),
            "activation_fn": activation,
            "log_std_init": cfg.log_std_init,     # NOT the SB3 default
        },
    )
    if seed_policy is not None:
        model.policy.load_state_dict(seed_policy.policy.state_dict())
    return model


def verify_hyperparameters(model: PPO, cfg: AgentConfig) -> dict:
    """Assert the built model carries Table 1's values. Guards against SB3 default drift."""
    import torch

    checks = {
        "n_steps": (model.n_steps, cfg.n_steps),
        "batch_size": (model.batch_size, cfg.batch_size),
        "n_epochs": (model.n_epochs, cfg.n_epochs),
        "gamma": (model.gamma, cfg.gamma),
        "gae_lambda": (model.gae_lambda, cfg.gae_lambda),
        "n_envs": (model.n_envs, cfg.n_envs),
    }
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}

    lr_fn = model.lr_schedule
    if abs(lr_fn(1.0) - cfg.lr_initial) > 1e-12 or abs(lr_fn(0.0) - cfg.lr_final) > 1e-12:
        bad["learning_rate"] = ((lr_fn(1.0), lr_fn(0.0)), (cfg.lr_initial, cfg.lr_final))
    if abs(float(model.clip_range(1.0)) - cfg.clip_range) > 1e-12:
        bad["clip_range"] = (float(model.clip_range(1.0)), cfg.clip_range)

    got_log_std = float(model.policy.log_std.detach().mean())
    if abs(got_log_std - cfg.log_std_init) > 1e-6:
        bad["log_std_init"] = (got_log_std, cfg.log_std_init)

    n_tanh = sum(1 for m in model.policy.modules() if isinstance(m, torch.nn.Tanh))
    hidden = [m.out_features for m in model.policy.modules()
              if isinstance(m, torch.nn.Linear)]
    if cfg.activation == "tanh" and n_tanh == 0:
        bad["activation"] = ("no Tanh found", "tanh")

    if bad:
        raise AssertionError(f"hyperparameters do not match Table 1: {bad}")
    return {"ok": True, "log_std_init": got_log_std, "linear_layer_widths": hidden,
            "lr_at_start": lr_fn(1.0), "lr_at_end": lr_fn(0.0)}


def describe_config(cfg: AgentConfig) -> str:
    """Human-readable banner printed at the top of every training run."""
    lines = [
        "=" * 74,
        "PPO CONFIG — Sood et al. Table 1",
        "=" * 74,
        f"  total_timesteps {cfg.total_timesteps:>12,}    n_envs      {cfg.n_envs:>8}",
        f"  n_steps (/env)  {cfg.n_steps:>12}    batch_size  {cfg.batch_size:>8}",
        f"  n_epochs        {cfg.n_epochs:>12}    gamma       {cfg.gamma:>8}",
        f"  gae_lambda      {cfg.gae_lambda:>12}    clip_range  {cfg.clip_range:>8}",
        f"  learning rate   {cfg.lr_initial:>12} -> {cfg.lr_final} (linear in progress)",
        f"  net_arch        {str(cfg.net_arch):>12}    activation  {cfg.activation:>8}",
        f"  log_std_init    {cfg.log_std_init:>12}    <-- NOT the SB3 default (0.0)",
        f"  total rollout buffer = n_steps * n_envs = {cfg.n_steps * cfg.n_envs:,}",
        "-" * 74,
        "  OURS, NOT THEIRS (replication degrees of freedom):",
    ]
    for k, why in cfg.ours_not_theirs.items():
        val = getattr(cfg, k, "n/a")
        lines.append(f"    {k} = {val}")
        lines.append(f"       {why}")
    lines.append("=" * 74)
    return "\n".join(lines)
