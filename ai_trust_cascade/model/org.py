"""Organisation structure: people, roles, teams and the work-dependency graph."""
from dataclasses import dataclass
import numpy as np
from .params import ROLES, TASK_NAMES

# share of a person's inputs that come from each role (who consumes whose work) [A]
INPUTS = {
    "dev":     dict(dev_team=0.40, qa_team=0.10, netops=0.20, mgmt=0.10, support=0.20),
    "qa":      dict(dev_team=0.70, netops=0.20, mgmt=0.10),
    "netops":  dict(netops=0.50, dev=0.30, mgmt=0.20),
    "support": dict(dev=0.30, netops=0.30, support=0.20, mgmt=0.20),
    "mgmt":    dict(dev=0.25, qa=0.10, netops=0.15, support=0.20, admin=0.15, mgmt=0.15),
    "admin":   dict(mgmt=0.50, admin=0.50),
}


@dataclass
class Org:
    n: int
    role: np.ndarray        # role name per person
    team: np.ndarray        # team id per person (product teams for dev/qa, else one team per role)
    mix: np.ndarray         # (n, K) task mix
    skill0: np.ndarray      # (n,)
    W: np.ndarray           # W[j, i] = share of i's inputs produced by j  (columns sum to 1)


def build_small_company(rng, n_product_teams=5, roles=ROLES):
    role, team = [], []
    tid = n_product_teams
    for r, spec in roles.items():
        for k in range(spec["size"]):
            role.append(r)
            if r in ("dev", "qa"):
                team.append(k % n_product_teams)
            else:
                team.append(None)
        if r not in ("dev", "qa"):
            team[-spec["size"]:] = [tid] * spec["size"]
            tid += 1
    role = np.array(role)
    team = np.array(team, dtype=int)
    n = len(role)

    mix = np.zeros((n, len(TASK_NAMES)))
    skill0 = np.zeros(n)
    for i, r in enumerate(role):
        for t, share in roles[r]["mix"].items():
            mix[i, TASK_NAMES.index(t)] = share
        mu, sd = roles[r]["skill0"]
        skill0[i] = np.clip(rng.normal(mu, sd), 0.4, 0.98)
    mix /= mix.sum(1, keepdims=True)

    W = np.zeros((n, n))
    for i in range(n):
        for src, share in INPUTS[role[i]].items():
            if src.endswith("_team"):
                r = src[:-5]
                js = np.where((role == r) & (team == team[i]))[0]
            else:
                js = np.where(role == src)[0]
            js = js[js != i]
            if len(js):
                W[js, i] += share / len(js)
    W /= W.sum(0, keepdims=True)
    return Org(n=n, role=role, team=team, mix=mix, skill0=skill0, W=W)
