import numpy as np
from typing import Dict, Any, List
from .models import Reward

class RewardCalculator:
    """
    Finalized Reward calculator with rigorous numerical stability, 
    controlled NaN handling, and refined clipping.
    """
    def __init__(
        self, 
        lambda_vol: float = 0.1, 
        lambda_drawdown: float = 0.2,
        vol_window: int = 20,
        reward_clip: float = 0.1,
        epsilon: float = 1e-8,
        debug: bool = False
    ):
        self.lambda_vol = lambda_vol
        self.lambda_drawdown = lambda_drawdown
        self.vol_window = vol_window
        self.reward_clip = reward_clip # Refined to [-0.1, 0.1]
        self.epsilon = epsilon
        self.debug = debug
        
        self.portfolio_history: List[float] = []
        self.returns_history: List[float] = []
        self.peak_value: float = -float('inf')

    def reset(self, initial_value: float):
        """
        Resets history for a new episode.
        """
        self.portfolio_history = [initial_value]
        self.returns_history = []
        self.peak_value = initial_value

    def calculate(
        self, 
        current_value: float, 
        transaction_cost: float = 0.0,
        step: int = 0
    ) -> Reward:
        """
        Computes the consolidated reward signal with explicit NaN handling.
        """
        prev_value = self.portfolio_history[-1] if self.portfolio_history else current_value
        
        # Explicit NaN Check for current_value
        if np.isnan(current_value):
            if self.debug: print(f"Warning: NaN detected in portfolio value at step {step}")
            current_value = prev_value
            
        # 1. Returns Calculation
        step_return = (current_value - prev_value) / max(prev_value, self.epsilon)
        
        # Controlled NaN Handling for step_return
        if np.isnan(step_return):
            if self.debug: print(f"Warning: NaN detected in step return at step {step}")
            step_return = 0.0
            
        self.returns_history.append(step_return)
        self.portfolio_history.append(current_value)
        
        # Update peak for drawdown
        if current_value > self.peak_value:
            self.peak_value = current_value

        # 2. Volatility Calculation (Rolling Std)
        if len(self.returns_history) >= 2:
            window = self.returns_history[-self.vol_window:]
            volatility = float(np.std(window))
            if np.isnan(volatility):
                if self.debug: print(f"Warning: NaN detected in volatility at step {step}")
                volatility = 0.0
        else:
            volatility = 0.0
            
        # 3. Drawdown Calculation
        drawdown = (self.peak_value - current_value) / max(self.peak_value, self.epsilon)
        if np.isnan(drawdown):
            if self.debug: print(f"Warning: NaN detected in drawdown at step {step}")
            drawdown = 0.0
        
        # 4. Consolidated Reward
        risk_penalty = (self.lambda_vol * volatility) + (self.lambda_drawdown * drawdown)
        
        # 5. Transaction Cost Penalty
        t_cost_penalty = transaction_cost / max(current_value, self.epsilon)
        
        # Final Signal Composition
        total_reward = step_return - risk_penalty - t_cost_penalty
        
        # 6. Refined Clipping ([-0.1, 0.1])
        if self.reward_clip > 0:
            total_reward = np.clip(total_reward, -self.reward_clip, self.reward_clip)
            
        # 7. Final Sanity Check for Finiteness
        if not np.isfinite(total_reward):
            if self.debug: print(f"Warning: Non-finite total_reward at step {step}. Defaulting to 0.")
            total_reward = 0.0
            
        return Reward(
            reward=float(total_reward),
            pnl=float(step_return),
            risk_penalty=float(risk_penalty),
            transaction_cost=float(transaction_cost),
            total_score=0.0 
        )
