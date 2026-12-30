import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from model import scenario, simulate, monte_carlo, build_small_company


def test_org_small_company():
    org = build_small_company(np.random.default_rng(0))
    assert org.n == 80
    assert np.allclose(org.W.sum(0), 1.0)
    assert np.all(np.diag(org.W) == 0)


def test_reproducible():
    a = simulate(scenario("uncontrolled"), days=60, seed=3)
    b = simulate(scenario("uncontrolled"), days=60, seed=3)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_bounds_and_no_ai():
    r = simulate(scenario("no_ai"), days=120, seed=1)
    assert r["disclosures"].sum() == 0 and r["ai_share"].max() == 0
    for k in ("trust", "skill"):
        assert r[k].min() >= 0 and r[k].max() <= 1


def test_outage_switches_ai_off():
    r = simulate(scenario("uncontrolled", outage=(50, 60)), days=80, seed=2)
    assert r["ai_share"][50:60].max() == 0 and r["ai_share"][60:].min() > 0


def test_mechanism_direction():
    """Qualitative claims of the prototype (hold under the default assumptions)."""
    kw = dict(runs=6, days=300)
    no = monte_carlo(scenario("no_ai"), **kw)
    un = monte_carlo(scenario("uncontrolled"), **kw)
    ap = monte_carlo(scenario("approved"), **kw)
    gv = monte_carlo(scenario("governed"), **kw)
    assert un["trust"][:, -1].mean() > no["trust"][:, -1].mean()          # trust drifts up
    assert un["skill"][:, -1].mean() < gv["skill"][:, -1].mean() < no["skill"][:, -1].mean()
    assert un["latent"][:, -1].mean() > gv["latent"][:, -1].mean()        # cascade damped by governance
    assert un["disclosures"].sum(1).mean() > 5 * ap["disclosures"].sum(1).mean()
