from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from datetime import datetime

class Observation(BaseModel):
    """
    Model representing the agent's observation of the environment state.
    """
    prices: List[float] = Field(..., description="Historical price sequence")
    returns: List[float] = Field(..., description="Historical returns sequence")
    volume: Optional[List[float]] = Field(None, description="Historical volume sequence")
    position: int = Field(..., description="Current holding quantity (integer shares)")
    cash: float = Field(..., description="Ratio of available cash to initial cash")
    portfolio_ratio: float = Field(1.0, description="Ratio of total portfolio value to initial cash")
    sma_short: float = Field(0.0, description="Short-term moving average (normalized)")
    sma_long: float = Field(0.0, description="Long-term moving average (normalized)")
    momentum: float = Field(0.0, description="Price momentum over window (percentage)")
    step: int = Field(..., description="Current step index in the simulation")
    timestamp: Optional[datetime] = Field(None, description="Actual timestamp of the observation")

class Action(BaseModel):
    """
    Model representing the action taken by the agent.
    """
    action_type: Literal["BUY", "SELL", "HOLD"]
    quantity: Optional[float] = Field(None, description="Amount of stock to trade")
    symbol: Optional[str] = Field(None, description="Ticker symbol for the asset")

class Reward(BaseModel):
    """
    Model representing the reward and breakdown of performance metrics.
    """
    reward: float = Field(..., description="Immediate scalar reward signal")
    pnl: float = Field(..., description="Profit and Loss for the step")
    risk_penalty: float = Field(..., description="Penalty applied based on risk metrics")
    transaction_cost: float = Field(..., description="Costs incurred during the trade")
    total_score: float = Field(..., description="Normalized performance score (0.0 to 1.0)")
