import numpy as np
from env.environment import TradingEnvironment
from env.models import Action

def test_production_env():
    print("Starting Production QuantEnv Test...")
    
    # 1. Initialize with multiple symbols
    symbols = ["AAPL", "GOOGL", "MSFT"]
    env = TradingEnvironment(symbols=symbols, window_size=10, initial_cash=1000.0, seed=42)
    
    # 2. Test Reset (should pick a random symbol and setup benchmark)
    obs = env.reset()
    print(f"Initial State: Symbol={env.symbol}, Position={obs.position}, Cash={obs.cash:.4f}, Portfolio Ratio={obs.portfolio_ratio:.4f}")
    assert env.symbol in symbols
    assert obs.cash == 1.0
    assert obs.portfolio_ratio == 1.0
    
    # Check normalization
    assert len(obs.prices) == 10
    assert len(obs.returns) == 10
    assert abs(obs.prices[0] - 1.0) < 1e-7 # Normalized to first in window
    
    # 3. Step Test
    print("\nRunning Simulation Steps...")
    test_actions = ["BUY", "HOLD", "SELL", "HOLD"]
    for action_str in test_actions:
        action = Action(action_type=action_str)
        obs, reward, done = env.step(action)
        
        print(f"Action: {action_str:4} | Reward: {reward.reward:8.4f} | Returns: {reward.pnl:8.4f} | "
              f"Risk Penalty: {reward.risk_penalty:8.4f} | CashRatio: {obs.cash:.4f} | ValueRatio: {obs.portfolio_ratio:.4f}")

    # 4. History Validation
    print("\nValidating History...")
    history = env.history
    assert len(history["portfolio_value"]) == len(test_actions)
    assert len(history["benchmark"]) == len(test_actions)
    
    print(f"Final Portfolio Value: {history['portfolio_value'][-1]:.2f}")
    print(f"Final Benchmark Value: {history['benchmark'][-1]:.2f}")
    
    # 5. Test Random Seeding
    env2 = TradingEnvironment(symbols=symbols, seed=42)
    env2.reset()
    assert env.symbol == env2.symbol # Should be same due to same seed
    
    print("\nProduction QuantEnv Test Passed Successfully!")

if __name__ == "__main__":
    test_production_env()
