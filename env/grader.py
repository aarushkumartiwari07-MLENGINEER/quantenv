import numpy as np

def evaluate_performance(history: dict) -> dict:
    """
    Computes performance metrics based on the episode history.
    
    Args:
        history (dict): Dictionary containing lists of:
            - 'portfolio_value'
            - 'returns'
            - 'benchmark'
            
    Returns:
        dict: Performance metrics (Total Return, Sharpe, Max DD, Benchmark Return, Alpha).
    """
    epsilon = 1e-8
    
    # Extract data
    portfolio_values = np.array(history.get("portfolio_value", []))
    returns = np.array(history.get("returns", []))
    benchmark_values = np.array(history.get("benchmark", []))
    
    # Handle empty or trivial arrays
    if len(portfolio_values) < 2:
        return {
            "total_return": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "benchmark_return": 0.0,
            "alpha": 0.0
        }
    
    # 1. Total Return
    initial_val = portfolio_values[0]
    final_val = portfolio_values[-1]
    total_return = (final_val - initial_val) / max(initial_val, epsilon)
    
    # 2. Sharpe Ratio
    if len(returns) > 1:
        ret_mean = np.mean(returns)
        ret_std = np.std(returns)
        # Assuming Daily Returns, Sharpe = mean / std (Un-annualized as per user request)
        sharpe_ratio = ret_mean / max(ret_std, epsilon)
    else:
        sharpe_ratio = 0.0
        
    # 3. Max Drawdown
    peaks = np.maximum.accumulate(portfolio_values)
    drawdowns = (peaks - portfolio_values) / np.maximum(peaks, epsilon)
    max_drawdown = float(np.max(drawdowns))
    
    # 4. Benchmark Return
    initial_bench = benchmark_values[0] if len(benchmark_values) > 0 else 1.0
    final_bench = benchmark_values[-1] if len(benchmark_values) > 0 else 1.0
    benchmark_return = (final_bench - initial_bench) / max(initial_bench, epsilon)
    
    # 5. Alpha
    alpha = total_return - benchmark_return
    
    # Ensure all outputs are finite numbers
    results = {
        "total_return": float(np.nan_to_num(total_return)),
        "sharpe_ratio": float(np.nan_to_num(sharpe_ratio)),
        "max_drawdown": float(np.nan_to_num(max_drawdown)),
        "benchmark_return": float(np.nan_to_num(benchmark_return)),
        "alpha": float(np.nan_to_num(alpha))
    }
    
    return results
