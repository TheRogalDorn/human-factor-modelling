"""AI over-trust cascade model (stage 1: small IT company)."""
from .params import TASKS, ROLES, SCENARIOS, BEHAVIOUR, scenario
from .org import build_small_company
from .sim import simulate, monte_carlo
