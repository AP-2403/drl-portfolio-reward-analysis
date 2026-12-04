"""
PPO configuration tests.

These guard against the quiet failure mode: SB3 accepts a hyperparameter dict and a
typo or a changed library default leaves the run *working* but not replicating. Every
Table 1 value is read back off the constructed model rather than trusted.

log_std_init = -1 gets its own test because it is the one stated value that differs
from the SB3 default (0.0), so a dropped policy_kwargs entry would be invisible.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agent import (AgentConfig, build_ppo, describe_config,  # noqa: E402
                   linear_schedule, verify_hyperparameters)
from env import MarketData  # noqa: E402


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(0)
    d, n = 400, 11
    prices = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=(d, n)), axis=0))
    lr = np.zeros_like(prices)
    lr[1:] = np.log(prices[1:] / prices[:-1])
    feats = rng.normal(size=(d, 3))
    return MarketData(prices=prices, log_returns=lr, features=feats,
                      dates=np.arange(d), lookback=60)


@pytest.fixture(scope="module")
def small_cfg():
    # 2 envs keeps construction fast; every OTHER value stays at Table 1
    return AgentConfig(n_envs=2, seed=0)


def test_table1_values_are_carried_by_the_model(market, small_cfg):
    model = build_ppo(market, start=59, end=350, cfg=small_cfg)
    info = verify_hyperparameters(model, small_cfg)
    assert info["ok"]


def test_log_std_init_is_minus_one_not_the_sb3_default(market, small_cfg):
    """The one stated value that differs from SB3's default. A dropped kwarg is silent."""
    model = build_ppo(market, start=59, end=350, cfg=small_cfg)
    got = float(model.policy.log_std.detach().mean())
    assert got == pytest.approx(-1.0, abs=1e-6)
    assert got != pytest.approx(0.0, abs=1e-6), "this is the SB3 default -- kwarg lost"


def test_network_is_64_64_tanh(market, small_cfg):
    import torch
    model = build_ppo(market, start=59, end=350, cfg=small_cfg)
    widths = [m.out_features for m in model.policy.modules()
              if isinstance(m, torch.nn.Linear)]
    assert widths.count(64) >= 4, f"expected 64x64 for pi and vf, got {widths}"
    assert any(isinstance(m, torch.nn.Tanh) for m in model.policy.modules())


def test_learning_rate_anneals_3e4_to_1e5():
    s = linear_schedule()
    assert s(1.0) == pytest.approx(3e-4)      # progress_remaining = 1 at the start
    assert s(0.0) == pytest.approx(1e-5)      # and 0 at the end
    assert s(0.5) == pytest.approx((3e-4 + 1e-5) / 2)
    assert s(0.75) > s(0.25), "must decay as training progresses"


def test_rollout_buffer_reconciles_with_their_text(small_cfg):
    """Table 1 says n_steps=756; the text says 252*3*n_envs. Both hold iff per-env."""
    assert AgentConfig().n_steps == 252 * 3
    assert AgentConfig().batch_size == 252 * 5
    full = AgentConfig()
    assert full.n_steps * full.n_envs == 7560


def test_verify_hyperparameters_actually_catches_a_mismatch(market):
    """A guard that cannot fail is not a guard."""
    cfg = AgentConfig(n_envs=2, seed=0)
    model = build_ppo(market, start=59, end=350, cfg=cfg)
    tampered = AgentConfig(n_envs=2, seed=0, gamma=0.99)     # not their 0.9
    with pytest.raises(AssertionError, match="gamma"):
        verify_hyperparameters(model, tampered)
    tampered2 = AgentConfig(n_envs=2, seed=0, log_std_init=0.0)
    with pytest.raises(AssertionError, match="log_std_init"):
        verify_hyperparameters(model, tampered2)


def test_seed_policy_transfers_parameters(market, small_cfg):
    """The paper chains windows: best agent seeds the next window's 5 agents."""
    import torch
    parent = build_ppo(market, start=59, end=350, cfg=small_cfg)
    with torch.no_grad():                     # perturb so equality is meaningful
        for p in parent.policy.parameters():
            p.add_(0.1)
    child = build_ppo(market, start=59, end=350, cfg=AgentConfig(n_envs=2, seed=7),
                      seed_policy=parent)
    for a, b in zip(parent.policy.state_dict().values(),
                    child.policy.state_dict().values()):
        assert torch.allclose(a, b), "seed policy parameters did not transfer"


def test_config_banner_names_our_choices_not_theirs(small_cfg):
    text = describe_config(small_cfg)
    assert "OURS, NOT THEIRS" in text
    assert "dsr_warmup" in text and "D_1" in text
    assert "NOT the SB3 default" in text
    assert "log_std_init" in text


def test_a_short_run_learns_without_error(market, small_cfg):
    """End-to-end smoke: the model must actually step the env and update."""
    cfg = AgentConfig(n_envs=2, seed=0, n_steps=64, batch_size=64, n_epochs=2)
    model = build_ppo(market, start=59, end=350, cfg=cfg)
    before = [p.detach().clone() for p in model.policy.parameters()]
    model.learn(total_timesteps=256, progress_bar=False)
    after = list(model.policy.parameters())
    assert any(not np.allclose(a.detach().numpy(), b.detach().numpy())
               for a, b in zip(before, after)), "no parameter changed -- nothing trained"
