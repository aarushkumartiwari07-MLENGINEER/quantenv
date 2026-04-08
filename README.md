# QuantEnv

Lightweight RL environment for single-asset portfolio allocation.

Built to experiment with **weight-based trading policies** under realistic constraints (transaction costs, drawdown, volatility).

## Context

Most off-the-shelf trading envs are either:

* too abstract (toy buy/sell loops), or
* too heavy (over-engineered backtesting stacks)

This sits somewhere in between.

The idea is simple:
**let the agent control exposure, not actions.**

## Setup

State evolves on a single price series.
At each step, the agent outputs a target allocation:

```id="c9n1q8"
w_t ∈ [0, 1]
```

The environment rebalances the portfolio towards `w_t`.

No discrete orders, no position toggling — just continuous exposure.

## What’s implemented

* fractional position sizing (cash ↔ asset)
* explicit transaction cost model (proportional to turnover)
* rolling volatility + drawdown tracking
* buy-and-hold baseline for reference
* synthetic data fallback (regime-based GBM)
* deterministic runs via seed
* hard guards against NaNs / float drift

## Structure

```id="4e1h3l"
env/
  environment.py   # step/reset, portfolio accounting, rebalancing
  reward.py        # incremental reward + risk terms
  utils.py         # data access + synthetic generator
  models.py        # typed containers
  grader.py        # post-episode metrics

run_env.py         # minimal driver
```

Nothing fancy — just enough separation to not get messy.

## Reward

Per-step reward is incremental and fully local:

```id="w8z6y2"
r_t = ΔV_t / V_{t-1}
      - λ_vol * σ_t
      - λ_dd  * DD_t
      - cost_t
```

* returns → portfolio delta
* σ_t → rolling std of returns
* DD_t → drawdown from peak
* cost_t → turnover penalty

All divisions guarded (ε), outputs clipped.

No delayed rewards, no episode-level shaping.

## Data

Primary path:

* SQLite (`stocks.db`)

Fallback:

* synthetic generator (piecewise GBM)

The generator is not meant to be perfect — just “good enough” to expose:

* trending regimes
* volatility clustering
* non-trivial trajectories

Used mainly to decouple infra from data availability.

## Running

```id="9q4k2t"
pip install -r requirements.txt
python run_env.py
```

Runs a single episode with random policy + prints summary stats.

## Output

You’ll see step-wise logs + final metrics:

```id="7h1k8p"
Total Return
Sharpe Ratio
Max Drawdown
Benchmark Return
Alpha
```

No visualization layer — kept intentionally minimal.

## Design choices

* **weights over actions** → smoother policy space
* **explicit costs** → discourages churn
* **risk penalties inline** → no post-hoc adjustment
* **synthetic fallback** → faster iteration
* **aggressive sanitization** → don’t let training blow up

## Known gaps

* single asset only
* no slippage / latency
* no execution model
* no multi-frequency support

All intentional for now.

## Intended use

* quick RL prototyping
* reward function experiments
* hackathon / constrained setups
* baseline infra before scaling to real pipelines

## Author

Aarush Tiwari
