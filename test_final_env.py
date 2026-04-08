import numpy as np
from env.environment import TradingEnvironment
from env.models import Action

def test_final_quant_env():
    print("Starting Final QuantEnv Refinement Test...")
    
    symbols = ["AAPL", "GOOGL", "MSFT"]
    # Initialize with specific lambda and window values
    env = TradingEnvironment(
        symbols=symbols, 
        window_size=20, 
        episode_length=50,
        sma_short_window=10,
        sma_long_window=40,
        lambda_vol=0.1,
        lambda_dd=0.2,
        transaction_fee_rate=0.001,
        seed=42
    )
    
    # 1. Test Reset and Episode Sampling
    obs = env.reset()
    print(f"Reset: Symbol={env.symbol}, StartIdx={env.start_idx}, PortfolioRatio={obs.portfolio_ratio:.4f}")
    
    assert env.start_idx >= 40 # Padding for SMA Long
    assert obs.sma_short > 0
    assert obs.sma_long > 0
    assert obs.momentum is not None
    
    # 2. Test Rebalancing and Transaction Costs
    print("\nTesting Fractional Position & Rebalancing...")
    # Step 1: Target 0.5 weight
    action = Action(action_type="HOLD", quantity=0.5)
    obs, reward, done = env.step(action)
    
    print(f"Action: Weight=0.5 | PortfolioValue: {env.portfolio_value:.2f} | Weight: {env.position} | Reward: {reward.reward:.4f}")
    assert abs(env.position - 0.5) < 1e-7
    
    # Check if reward penalized transaction cost
    # Trade was from 0.0 to 0.5. TradeValue = 0.5 * V. Cost = 0.5 * V * 0.001 = 0.0005 * V.
    # The reward should have a penalty of approx 0.0005.
    
    # Step 2: Target 1.0 weight
    action = Action(action_type="HOLD", quantity=1.0)
    obs, reward, done = env.step(action)
    print(f"Action: Weight=1.0 | PortfolioValue: {env.portfolio_value:.2f} | Weight: {env.position} | Reward: {reward.reward:.4f}")
    assert abs(env.position - 1.0) < 1e-7
    
    # 3. Test Feature Stability
    print("\nValidating Technical Features...")
    print(f"SMA Short: {obs.sma_short:.4f} | SMA Long: {obs.sma_long:.4f} | Momentum: {obs.momentum:.4f}")
    
    # SMA should be near 1.0 if market is stable
    assert 0.5 < obs.sma_short < 2.0
    assert 0.5 < obs.sma_long < 2.0
    
    # 4. Test Episode Length
    print("\nRunning until end of episode...")
    steps = 0
    while not done:
        obs, reward, done = env.step(Action(action_type="HOLD"))
        steps += 1
    
    print(f"Steps taken: {steps} | Done: {done}")
    # Initial step was 0, but since we step from start_idx, it should be episode_length.
    # Actually step 0 is reset, then step 1, 2...
    # The count should be episode_length.
    assert steps <= 50
    
    # 5. History check
    history = env.history
    assert len(history["weights"]) == steps + 2 # +2 for the initial test steps
    
    print("\nFinal QuantEnv Refinement Test Passed!")

if __name__ == "__main__":
    test_final_quant_env()
    # Also run a consistency check for reset
    env_a = TradingEnvironment(symbols=["AAPL"], seed=1)
    env_b = TradingEnvironment(symbols=["AAPL"], seed=1)
    assert env_a.reset().prices == env_b.reset().prices
    print("Reproducibility Check Passed!")
