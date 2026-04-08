import sys
import os

# Add current directory to path for imports
sys.path.append(os.getcwd())

from env.environment import TradingEnvironment
from env.models import Action

def test_simulation():
    env = TradingEnvironment(window_size=5)
    obs = env.reset()
    print(f"Initial Observation: Position={obs.position}, Cash={obs.cash}, Step={obs.step}")
    
    # Run a few steps
    actions = ["BUY", "HOLD", "SELL", "HOLD"]
    for action_str in actions:
        action = Action(action_type=action_str)
        obs, reward, done, info = env.step(action)
        print(f"Action: {action_str} | Reward: {reward.reward:.4f} | Position: {obs.position} | Cash: {obs.cash:.2f}")
        
    print("Simulation test passed!")

if __name__ == "__main__":
    test_simulation()
