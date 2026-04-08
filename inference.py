import os
import random
import math
import sys
from env.environment import TradingEnvironment
from env.models import Action

def run_inference():
    # 1. READ ENVIRONMENT VARIABLES
    API_BASE_URL = os.getenv("API_BASE_URL", "None")
    MODEL_NAME   = os.getenv("MODEL_NAME", "demo-model")
    HF_TOKEN     = os.getenv("HF_TOKEN", "None")

    # [START] BLOCK
    print("[START]")
    print(f"model_name={MODEL_NAME}")
    print(f"api_base={API_BASE_URL}")
    print(f"hf_token_present={HF_TOKEN != 'None'}")
    
    score = 0.0
    try:
        # 2. INITIALIZE ENVIRONMENT
        seed = 42
        random.seed(seed)
        
        env = TradingEnvironment(
            symbols=["DEMO"],
            episode_length=100,
            seed=seed,
            debug=False
        )
        
        initial_cash = env.initial_cash
        obs = env.reset()
        done = False
        step_idx = 0

        # 3. RUN SIMULATION LOOP
        while not done:
            # Action logic: random policy
            action_value = random.random()
            action = Action(action_type="BUY", quantity=action_value)
            
            # Step Environment
            obs, reward_obj, done = env.step(action)
            
            # [STEP] BLOCK (Strict format)
            print("[STEP]")
            print(f"step={step_idx}")
            print(f"action={action_value:.4f}")
            print(f"reward={reward_obj.reward:.4f}")
            print(f"portfolio_value={env.portfolio_value:.2f}")
            
            step_idx += 1
            if done:
                break

        # 4. SCORE CALCULATION
        # score = max(0.0, min(1.0, (final_value / initial_cash) - 0.5))
        final_value = env.portfolio_value
        score = max(0.0, min(1.0, (final_value / initial_cash) - 0.5))

    except Exception as e:
        # Silence all errors as per requirements - score remains 0.0
        pass

    # [END] BLOCK
    print("[END]")
    print(f"score={score:.4f}")

if __name__ == "__main__":
    run_inference()
