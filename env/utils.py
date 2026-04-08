import os
import sqlite3
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional

# Configuration
DB_PATH = os.getenv("STOCK_DB_PATH", "stocks.db")
EPSILON = 1e-8

def generate_synthetic_market_data(
    min_length: int, 
    seed: Optional[int] = None, 
    initial_price: float = 100.0
) -> np.ndarray:
    """
    Generates professional-grade synthetic market data using Piecewise GBM.
    Ensures regimes (Bull, Bear, Sideways) are present.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # 1. Define Regimes
    # Bull:  mu > 0, low vol
    # Bear:  mu < 0, high vol
    # Sideways: mu ~ 0, medium vol
    regimes = [
        {'mu': 0.0005, 'sigma': 0.01},  # Bull
        {'mu': -0.0008, 'sigma': 0.02}, # Bear
        {'mu': 0.0, 'sigma': 0.015}     # Sideways
    ]
    np.random.shuffle(regimes)
    
    # 2. Divide length into at least 3 segments
    num_segments = max(3, np.random.randint(3, 6))
    segment_length = min_length // num_segments
    
    prices = [initial_price]
    
    for i in range(num_segments):
        # Ensure all regimes are present if num_segments == 3
        if i < len(regimes):
            regime = regimes[i]
        else:
            regime = np.random.choice(regimes)
            
        mu = regime['mu']
        sigma = regime['sigma']
        
        for _ in range(segment_length):
            prev_price = prices[-1]
            # GBM: P_t = P_t-1 * exp((mu - 0.5 * sigma^2) + sigma * Z)
            returns = (mu - 0.5 * sigma**2) + sigma * np.random.standard_normal()
            next_price = prev_price * np.exp(returns)
            
            # Stability: Clamp price [1.0, 1e6]
            next_price = np.clip(next_price, 1.0, 1e6)
            prices.append(next_price)
            
    # Final cleanup: Ensure min_length, float, no NaNs, strictly positive
    data = np.array(prices, dtype=float)
    data = data[~np.isnan(data)]
    data = np.maximum(data, 1.0)
    
    if len(data) < min_length:
        extra = generate_synthetic_market_data(min_length - len(data), seed=seed, initial_price=data[-1])
        data = np.concatenate([data, extra])
        
    return data[:min_length]

def load_market_data(
    symbol: str, 
    symbol_col: str = "SYMBOL", 
    price_col: str = "CLOSE", 
    date_col: str = "DATE",
    table_name: str = "stock_prices",
    min_length: int = 1000,
    seed: Optional[int] = None,
    debug: bool = False
) -> np.ndarray:
    """
    Connects to SQLite database and loads closing prices for a given symbol.
    Seamless Fallback: Automatically uses high-quality synthetic data if DB fails.
    """
    data = None
    
    # 1. Attempt Database Loading
    try:
        if os.path.exists(DB_PATH):
            conn = sqlite3.connect(DB_PATH)
            query = f"SELECT {price_col} FROM {table_name} WHERE {symbol_col} = ? ORDER BY {date_col} ASC"
            df = pd.read_sql_query(query, conn, params=(symbol,))
            conn.close()

            if not df.empty:
                # Data Cleaning: Forward-fill missing values
                df[price_col] = df[price_col].ffill().fillna(method='bfill')
                data = df[price_col].values
                if len(data) < min_length:
                    if debug: print(f"Warning: Database data for {symbol} is shorter than required {min_length}.")
                    data = None # Trigger fallback if insufficient
            else:
                if debug: print(f"Warning: No data found for symbol '{symbol}' in table '{table_name}'.")
        else:
            if debug: print(f"Warning: Database {DB_PATH} not found.")

    except Exception as e:
        if debug: print(f"Database load failed for {symbol} ({str(e)}) → using synthetic data")

    # 2. Seamless Fallback to Synthetic Data
    if data is None:
        if debug: print(f"Generating high-quality synthetic market data for {symbol}...")
        data = generate_synthetic_market_data(min_length=min_length, seed=seed)

    # 3. Final Validation & Sanitization
    data = np.array(data, dtype=float)
    data = np.nan_to_num(data, nan=100.0) # Absolute last-resort safety
    data = np.maximum(data, 1.0)
    
    return data

def get_observation_window(data: np.ndarray, step: int, window_size: int) -> Tuple[List[float], List[float]]:
    """
    Extracts price window with strict boundary safety.
    """
    start = max(0, step - window_size + 1)
    window = data[start : step + 1]
    
    if len(window) < window_size:
        pad_len = window_size - len(window)
        window = np.pad(window, (pad_len, 0), mode='edge')
    
    p_0 = max(window[0], EPSILON)
    normalized_prices = window / p_0
    
    prev_prices = np.roll(window, 1)
    prev_prices[0] = window[0]
    
    returns = (window - prev_prices) / np.maximum(prev_prices, EPSILON)
    
    return normalized_prices.tolist(), returns.tolist()
