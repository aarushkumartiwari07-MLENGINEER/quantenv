import numpy as np
from env.environment import TradingEnvironment
from env.models import Action

def perform_self_check():
    print("Starting Automated Self-Check Pass...")
    
    symbols = ["AAPL", "MSFT", "GOOGL"]
    env = TradingEnvironment(
        symbols=symbols,
        episode_length=100,
        debug=False,
        seed=42
    )
    
    issues = []
    
    # Run 5 episodes
    for ep in range(5):
        obs = env.reset()
        done = False
        steps = 0
        
        while not done:
            # Random action with edge cases (NaN, Out of bounds)
            if steps % 10 == 0:
                quantity = np.random.choice([1.5, -0.5, np.nan, 0.5])
            else:
                quantity = np.random.random()
                
            action = Action(action_type="HOLD", quantity=quantity)
            
            try:
                obs, reward, done = env.step(action)
                steps += 1
                
                # Check 1: Position Range
                if env.position < 0 or env.position > 1:
                    issues.append(f"Position out of bounds: {env.position}")
                
                # Check 2: Reward stability
                if np.isnan(reward.reward) or np.isinf(reward.reward):
                    issues.append(f"Invalid reward detected: {reward.reward}")
                
                if abs(reward.reward) > 0.11: # Allowing a tiny margin for float precision
                     issues.append(f"Reward exceeds clip boundary: {reward.reward}")
                     
                # Check 3: Observation Data Safety
                if any(np.isnan(obs.prices)) or any(np.isnan(obs.returns)):
                    issues.append("NaN detected in observation prices/returns")
                
                if np.isnan(obs.sma_short) or np.isnan(obs.sma_long) or np.isnan(obs.momentum):
                    issues.append("NaN detected in technical indicators")
                    
            except Exception as e:
                issues.append(f"Step failed with exception: {e}")
                done = True
        
        if steps != 100:
             issues.append(f"Episode terminated at step {steps} expected 100")

    if not issues:
        print("All checks passed!")
    else:
        print("Issues found:")
        for issue in set(issues):
            print(f"- {issue}")

if __name__ == "__main__":
    perform_self_check()
