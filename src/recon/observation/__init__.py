"""Oracle access and query accounting."""

from recon.observation.oracle import CountingOracle, QueryBudgetExceededError

__all__ = ["CountingOracle", "QueryBudgetExceededError"]
