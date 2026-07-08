"""Strategy registry: maps CLI names to strategy classes."""

from strategies.buy_and_hold import BuyAndHold
from strategies.rsi_reversion import RsiReversion
from strategies.sma_crossover import SmaCrossover

REGISTRY = {
    "buy_and_hold": BuyAndHold,
    "sma_crossover": SmaCrossover,
    "rsi_reversion": RsiReversion,
}
