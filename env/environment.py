import numpy as np
from typing import Tuple, Dict, Any, List, Optional
from .models import Action, Observation, Reward
from .utils import load_market_data, get_observation_window
from .reward import RewardCalculator

class TradingEnvironment:
    """
    Finalized Production-grade RL trading environment with maximum robustness,
    numerical stability, and crash-proof safety logic.
    """
    def __init__(
        self, 
        symbols: List[str] = ["AAPL"], 
        window_size: int = 20, 
        
        initial_cash: float = 1000.0,
        transaction_fee_rate: float = 0.001,
        episode_length: int = 100,
        sma_short_window: int = 10,
        sma_long_window: int = 50,
        lambda_vol: float = 0.1,
        lambda_dd: float = 0.2,
        seed: Optional[int] = None,
        debug: bool = False
    ):
        self.symbols = symbols
        self.window_size = window_size
        self.initial_cash = initial_cash
        self.transaction_fee_rate = transaction_fee_rate
        self.episode_length = episode_length
        self.sma_short_window = sma_short_window
        self.sma_long_window = sma_long_window
        self.debug = debug
        self.epsilon = 1e-8
        
        if seed is not None:
            np.random.seed(seed)
            
        self.reward_calc = RewardCalculator(
            lambda_vol=lambda_vol,
            lambda_drawdown=lambda_dd,
            vol_window=window_size,
            debug=debug
        )
        
        # State variables
        self.full_data = None
        self.symbol = None
        self.portfolio_value = initial_cash
        self.position = 0.0 # Weight in stock [0, 1]
        self.start_idx = 0
        self.step_idx = 0
        self.max_idx = 0
        self.benchmark_value = initial_cash
        self.shares = 0.0
        self.cash = initial_cash
        
        # History
        self.history = {}

    def reset(self) -> Observation:
        """
        Resets environment with a random episode slice and clears ALL internal state.
        """
        # 1. Load Data for a random symbol with robust fallback
        self.symbol = np.random.choice(self.symbols)
        
        # Ensure we load enough data for the episode plus indicator padding
        min_padding = max(self.sma_long_window, self.window_size)
        min_length = self.episode_length + min_padding + 100 # Add buffer
        
        self.full_data = load_market_data(
            symbol=self.symbol, 
            min_length=min_length,
            seed=None, # Use None to allow random episodes during multi-reset training
            debug=self.debug
        )
        
        if self.debug:
            print(f"Loaded {len(self.full_data)} points for {self.symbol}.")
            print(f"Sample data (first 10): {self.full_data[:10].round(2).tolist()}")
        
        # 2. Sample random start index with padding
        min_padding = max(self.sma_long_window, self.window_size)
        data_len = len(self.full_data)
        
        if data_len <= (self.episode_length + min_padding):
            self.start_idx = min_padding
        else:
            self.start_idx = np.random.randint(min_padding, data_len - self.episode_length)
            
        self.step_idx = self.start_idx
        self.max_idx = min(self.start_idx + self.episode_length, data_len - 1)
        
        # 3. Reset Portfolio and Weights (Strict Initialization)
        self.portfolio_value = self.initial_cash
        self.position = 0.0
        self.cash = self.initial_cash
        self.shares = 0.0
        self.benchmark_value = self.initial_cash
        
        # 4. Mandatory State Clearance (Peak value, buffers, etc.)
        self.reward_calc.reset(self.initial_cash)
        self.history = {
            "portfolio_value": [],
            "returns": [],
            "actions": [],
            "benchmark": [],
            "weights": []
        }
        
        if self.debug: print(f"Reset: {self.symbol} at {self.start_idx} (MaxIdx: {self.max_idx})")
        
        return self._get_observation()

    def step(self, action: Action) -> Tuple[Observation, Reward, bool]:
        """
        Executes a step with periodic re-syncing and drift correction.
        """
        # 1. Ensure step boundary safety
        if self.step_idx >= self.max_idx:
            return self._get_observation(), Reward(reward=0.0, pnl=0.0, risk_penalty=0.0, transaction_cost=0.0, total_score=0.0), True
            
        prev_price = self.full_data[self.step_idx - 1]
        current_price = self.full_data[self.step_idx]
        
        market_return = (current_price - prev_price) / max(prev_price, self.epsilon)
        
        # 2. Portfolio Update (Re-calculate periodically to prevent floating drift)
        # Using current_weight from last step
        current_weight = self.position
        
        # Correct drift: re-compute total value from actual holdings if necessary
        # V_t_raw = V_t-1 * (1 + weight * market_return)
        raw_portfolio_value = self.portfolio_value * (1 + current_weight * market_return)
        
        # 3. Input Validation (Force action clamping to [0,1])
        target_weight = 0.0
        if action.quantity is not None:
            target_weight = np.clip(action.quantity, 0.0, 1.0)
        else:
            target_weight = 1.0 if action.action_type == "BUY" else (0.0 if action.action_type == "SELL" else self.position)
        
        # Ensure target_weight is sanitized
        target_weight = 0.0 if np.isnan(target_weight) else target_weight
        target_weight = np.clip(target_weight, 0.0, 1.0)
            
        # 4. Rebalancing Logic & Cost (Target re-syncing)
        trade_value = abs(target_weight - current_weight) * raw_portfolio_value
        t_cost = trade_value * self.transaction_fee_rate
        
        # Final Step Value after costs
        self.portfolio_value = raw_portfolio_value - t_cost
        
        # 5. Portfolio Integrity Safety: Force Consistency (cash + shares * current_price)
        # Re-distribute strictly based on target_weight
        self.position = target_weight
        self.shares = (self.portfolio_value * self.position) / max(current_price, self.epsilon)
        self.cash = self.portfolio_value * (1 - self.position)
        
        # Silent Correction: Sync portfolio_value to avoid floating point drift
        self.portfolio_value = self.cash + (self.shares * current_price)
        
        # 5. Portfolio Integrity Safety: Correct Drift Silently
        # Optional: Add explicit cash and stock_val separation logic if drift is observed
        # current_stock_val = self.portfolio_value * self.position
        # current_cash = self.portfolio_value * (1 - self.position)
        
        # 6. Benchmark Update
        self.benchmark_value *= (1 + market_return)
        
        # 7. Calculate Reward (with explicit safety check)
        reward_obj = self.reward_calc.calculate(self.portfolio_value, transaction_cost=t_cost, step=self.step_idx)
        
        # 8. History & Throttled Debugging
        self.history["portfolio_value"].append(float(self.portfolio_value))
        self.history["returns"].append(float(reward_obj.pnl))
        self.history["actions"].append(action.action_type)
        self.history["benchmark"].append(float(self.benchmark_value))
        self.history["weights"].append(float(self.position))
        
        if self.debug and (self.step_idx % 10 == 0):
            print(f"Step {self.step_idx}: V={self.portfolio_value:.2f}, W={self.position:.2f}, R={reward_obj.reward:.4f}")
            
        # 9. Advance Step & Boundary Finalization
        self.step_idx += 1
        done = self.step_idx >= self.max_idx
        
        return self._get_observation(), reward_obj, done

    def _get_observation(self) -> Observation:
        """
        Extracts technical features with explicit NaN safety and data leakage prevention.
        """
        current_price = self.full_data[self.step_idx]
        
        # 1. Price Window Slicing (Rigorous Bounds)
        prices_window, returns_window = get_observation_window(
            self.full_data, self.step_idx, self.window_size
        )
        
        # 2. Indicator Calculation with Controlled NaN handling
        # SMA Short (Past 10 days)
        sma_short_raw = np.mean(self.full_data[self.step_idx - self.sma_short_window : self.step_idx])
        sma_short_norm = sma_short_raw / max(current_price, self.epsilon)
        
        # SMA Long (Past 50 days)
        sma_long_raw = np.mean(self.full_data[self.step_idx - self.sma_long_window : self.step_idx])
        sma_long_norm = sma_long_raw / max(current_price, self.epsilon)
        
        # Momentum (Over Window)
        price_past = self.full_data[self.step_idx - self.window_size]
        momentum = (current_price - price_past) / max(price_past, self.epsilon)
        
        # 3. Final NaN Sanitization
        sma_short_norm = 1.0 if np.isnan(sma_short_norm) else sma_short_norm
        sma_long_norm = 1.0 if np.isnan(sma_long_norm) else sma_long_norm
        momentum = 0.0 if np.isnan(momentum) else momentum
        
        # 4. Ratios Calculation
        cash_ratio = (self.portfolio_value * (1 - self.position)) / self.initial_cash
        portfolio_ratio = self.portfolio_value / self.initial_cash
        
        return Observation(
            prices=prices_window,
            returns=returns_window,
            position=int(1 if self.position > 0.5 else 0),
            cash=float(cash_ratio),
            portfolio_ratio=float(portfolio_ratio),
            sma_short=float(sma_short_norm),
            sma_long=float(sma_long_norm),
            momentum=float(momentum),
            step=int(self.step_idx - self.start_idx)
        )
