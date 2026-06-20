# Self-Play MARL Market Making

A fully runnable multi-agent reinforcement learning system in
which a **market maker (MM)** learns optimal bid/ask quoting and inventory
control while **informed adversarial traders** learn to exploit it via private
signals - trained together with **self-play** toward a Nash-like, hard-to-exploit
equilibrium.

The simulator is a lightweight level-1 limit-order-book model inspired by
**Glosten–Milgrom** (adverse selection from informed flow), **Kyle (1985)**
(linear price impact / informed trading), and **Avellaneda–Stoikov** (inventory
risk and reservation-price skew). No external datasets are used.

## Quickstart

```bash
pip install -r requirements.txt

# 1) Train (self-play, < 10 min on CPU) — produces checkpoints/best_mm.pt
python -m training.self_play --config configs/base.yaml

# 2) Evaluate baseline vs trained MM (PnL, spreads, plots)
python -m eval.evaluate_policy --config configs/base.yaml --mm-checkpoint checkpoints/best_mm.pt

# 3) Stress tests + emergent-behavior plots
python -m eval.stress_tests --config configs/base.yaml --mm-checkpoint checkpoints/best_mm.pt
```

All plots are written to `eval_outputs/`. Run every command from the project
root so the package imports resolve.

### One-liners

- **Train:** `python -m training.self_play --config configs/base.yaml`
- **Evaluate:** `python -m eval.evaluate_policy --config configs/base.yaml --mm-checkpoint checkpoints/best_mm.pt`

## Project structure

```
env/
  dynamics.py        fundamental process, mid-price model, signal, EMA estimators
  orderbook_sim.py   L1 quote construction + trade matching (noise + informed flow)
  l1_market_env.py   multi-agent Gymnasium-style environment (dict obs/rewards)
agents/
  policies.py        Gaussian actor-critic network
  market_maker.py    PPO MM factory + Avellaneda-Stoikov baseline
  informed_trader.py PPO trader factory + greedy informed baseline
training/
  ppo.py             minimal clipped-objective PPO agent (+ frozen opponent)
  buffers.py         rollout buffer with GAE-Lambda
  rollout.py         multi-agent episode collection
  train_mm.py        train MM vs a fixed trader (sanity warm-up)
  train_traders.py   train trader vs a fixed MM (sanity warm-up)
  self_play.py       full self-play loop (pools, curriculum, eval, checkpoints)
eval/
  common.py          env build, checkpoint loading, episode runner
  evaluate_policy.py baseline vs trained MM comparison
  stress_tests.py    signal-strength stress + emergent-behavior plots
utils/
  config.py          defaults + YAML + CLI dot-overrides
  seeding.py         deterministic seeding
  metrics.py         logging + matplotlib plotting helpers
configs/base.yaml    default (fast) configuration
```

## The model

State (latent fundamental `v`, observable mid `m`):

- `v` carries a persistent **AR(1) drift** ("momentum"):
  `mom_{t+1} = rho*mom_t + sigma*z`, `v_{t+1} = v_t + mom_{t+1}`.
  (With `rho = 0` this is a plain random walk.)
- `m` lags the fundamental and absorbs order-flow impact:
  `m_{t+1} = m_t + kappa*(v_{t+1} - m_t) + impact * net_flow`.
- The informed trader observes a noisy estimate of the **forward** mispricing
  `f - m` (where `f = v + mom*rho/(1-rho)` is where the price is heading). This
  predictable-order-flow edge is what the spread can only _partially_ neutralize
  — the source of genuine **adverse selection**, à la Kyle.

Agents:

- **MM** observes `[mid drift, inventory, volatility est, order-flow imbalance, time]`
  and acts with `[half_spread, reservation_offset]` (clipped to valid ranges).
  Reward = change in mark-to-market PnL − `inventory_penalty * inventory²`,
  reweighted by `base_sigma/sigma` so all volatility regimes count equally.
- **Informed trader(s)** observe the noisy forward-mispricing signal plus
  `[inventory, vol, mid drift, OFI, time, prevailing half-spread, prevailing skew]`
  and act with a continuous trade size (>0 lifts ask, <0 hits bid). Reward =
  change in their mark-to-market PnL.
- **Uninformed (noise) flow** is _price-sensitive_: the volume hitting each quote
  decays exponentially with that quote's distance from the mid. This is the key
  tension — a wider spread earns more per trade but attracts less volume, and
  skewing the quotes routes flow to one side (how the MM controls inventory).

## Self-play

`training/self_play.py` trains the MM and trader together with two phases per
iteration:

- **Phase A** — the MM learns against a _strong_ adversary: the greedy
  quote-aware informed trader (the effective best-response adversary) with
  probability `anchor_greedy_prob`, otherwise a frozen pool opponent or the
  current trader. This anchoring guarantees the MM faces real adverse selection.
- **Phase B** — the informed trader learns against the (frozen) current MM.

Plus the usual stabilizers: a frozen **opponent pool**, a **curriculum** ramping
the informed signal strength from weak to perfect, **volatility randomization**
(so the MM learns to condition its spread on volatility), and **periodic
evaluation** that checkpoints the least-exploitable MM to `checkpoints/best_mm.pt`.

## Experiments (what to look for)

`evaluate_policy.py` (trained MM vs the **naive fixed-spread baseline**):

- Trained MM earns **higher, far less variable PnL** and keeps **inventory ~2x
  smaller** (it learned to skew quotes; the naive baseline cannot control inventory).
- **Lower exploitability**: a sophisticated informed trader extracts _less_ from
  the trained MM than from the baseline (`Non-exploitability` summary).

`stress_tests.py`:

- **MM degradation curve**: MM PnL falls and informed PnL rises as signal
  strength increases (`stress_mm_degradation.png`).
- **Spread widens with volatility** (`emergent_spread_vs_vol.png`).
- **Inventory skew emerges**: reservation offset is strongly _negatively_
  correlated with inventory (`emergent_inventory_skew.png`, corr ≈ −0.9).
- **Informed profit shrinks against the better MM**, and adverse selection vs
  signal strength (`stress_adverse_selection.png`).

> Note on baselines: the comparison baseline is intentionally a _naive_
> fixed-spread market maker. The trained agent's edge is exactly the behavior a
> good market maker must learn — inventory skewing and volatility-dependent
> spreads — which the self-play MM discovers on its own.

## Configuration & reproducibility

Everything is driven by `configs/base.yaml` (mirrored in 
`utils/config.py:default_config`). Override any value from the CLI without
editing files:

```bash
python -m training.self_play --config configs/base.yaml \
    --seed 1 --set env.n_informed=3 self_play.iterations=80 env.momentum_rho=0.85
```

Runs are deterministic given `--seed`. Optional TensorBoard logging:
`--set log.tensorboard=true` (then `tensorboard --logdir runs`).

### Notes

- The default config is tuned to finish in well under 10 minutes on CPU.
  For stronger equilibria, increase `self_play.iterations` (e.g. 80–150) and
  `self_play.rollout_episodes`.
- `train_mm.py` / `train_traders.py` are single-sided warm-ups/sanity checks;
  `self_play.py` is the main entry point.
