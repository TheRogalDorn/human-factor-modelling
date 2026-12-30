"""
Agent-based, discrete-time stochastic model of AI over-trust in an organisation.

Per person i (state): trust in AI T_i, skill S_i.
Per person i and task type k: latent (undetected) defects D[o,i,k] and their
total severity V[o,i,k], o = 0 manual origin, o = 1 AI origin.

One day:
 1. tasks n_ik ~ Poisson(lambda * mix_ik); share delegated to AI
    U_i = avail * (u_min + (u_max - u_min) * T_i) * (1 - forced_manual)
 2. upstream contamination  c_i = 1 - exp(-beta * sum_j W_ji * D_j)
 3. errors: manual  e_m = 1 - (1 - e_h(1+g_h(1-S)))(1 - c)
            AI      e_a = 1 - (1 - e_ai(1+g_p(1-S)))(1 - c)
 4. verification of AI output  p_ver = max(v_min + (v_max-v_min)(1-T), v_floor if critical)
    detection = p_ver * d_ver * S;  undetected errors become latent defects
 5. defects snowball: V *= (1 + growth_k); organisational controls detect with
    prob detect_k * review_mult * (0.3 + 0.7 * mean S); defects manifest as
    incidents with prob hazard_k
 6. trust: + eta (1-T) per AI task that looked fine (incl. undetected errors!)
           - kappa T per caught AI error; team-wide shock on traced AI incident;
           social pull to team mean; optional calibration training
 7. skill: + alpha_l (cap - S) * practice * S/(S+s_half)
           - alpha_d (S - s_floor) * unverified AI share
 8. leakage: sensitive AI tasks routed to public (shadow) tools, minus DLP;
    each disclosure leaks externally with prob q_leak
"""
import numpy as np
from .params import TASKS, TASK_NAMES, BEHAVIOUR
from .org import build_small_company

K = len(TASK_NAMES)
_arr = lambda key: np.array([TASKS[t][key] for t in TASK_NAMES], dtype=float)
E_H, E_AI, SENS, GROWTH, DETECT, HAZARD = (_arr(k) for k in
                                           ("e_h", "e_ai", "sens", "growth", "detect", "hazard"))
CRIT = _arr("critical").astype(bool)


def simulate(scn, days=500, seed=0, B=None, org=None, ai_err_mult=1.0):
    B = {**BEHAVIOUR, **(B or {})}
    rng = np.random.default_rng(seed)
    org = org or build_small_company(rng)
    n = org.n
    T = np.clip(rng.normal(*B["trust0"], n), 0.0, 1.0)
    S = org.skill0.copy()
    S_cap = np.minimum(org.skill0 + B["s_cap_gain"], 1.0)
    D = np.zeros((2, n, K), dtype=np.int64)
    V = np.zeros((2, n, K))
    teams = np.unique(org.team)
    team_idx = [np.where(org.team == t)[0] for t in teams]
    out_lo, out_hi = scn["outage"] if scn.get("outage") else (-1, -1)

    rec = {k: np.zeros(days) for k in
           ("trust", "skill", "new_defects", "err_rate", "latent", "latent_sev",
            "incidents", "inc_sev", "inc_severe", "inc_telecom", "disclosures", "leaks",
            "ai_share", "productivity", "verify", "err_manual")}
    rec["inc_by_type"] = np.zeros((days, K))

    for t in range(days):
        avail = 0.0 if out_lo <= t < out_hi else scn["avail"]
        U = avail * (B["u_min"] + (B["u_max"] - B["u_min"]) * T) * (1 - scn["forced_manual"])
        n_t = rng.poisson(B["tasks_per_day"] * org.mix)
        a = rng.binomial(n_t, U[:, None])
        m = n_t - a

        L = org.W.T @ D.sum(axis=(0, 2))
        c = (1 - np.exp(-B["beta"] * L))[:, None]
        e_m = 1 - (1 - np.clip(E_H * (1 + B["gamma_h"] * (1 - S))[:, None], 0, 1)) * (1 - c)
        e_a = 1 - (1 - np.clip(ai_err_mult * E_AI * (1 + B["gamma_p"] * (1 - S))[:, None], 0, 1)) * (1 - c)

        p_ver = B["v_min"] + (B["v_max"] - B["v_min"]) * (1 - T)
        p_ver = np.repeat(p_ver[:, None], K, 1)
        p_ver[:, CRIT] = np.maximum(p_ver[:, CRIT], scn["v_floor"])

        err_m = rng.binomial(m, e_m)
        det_m = rng.binomial(err_m, np.clip(B["d_self"] * S, 0, 1)[:, None])
        err_a = rng.binomial(a, e_a)
        det_a = rng.binomial(err_a, np.clip(p_ver * B["d_ver"] * S[:, None], 0, 1))
        new = np.stack([err_m - det_m, err_a - det_a])

        # ---- defect stock: snowball, organisational detection, incidents
        V *= (1 + GROWTH)
        D += new
        V += new
        det_org = DETECT * scn["review_mult"] * (0.3 + 0.7 * S.mean())
        mean_sev = np.divide(V, D, out=np.zeros_like(V), where=D > 0)
        found = rng.binomial(D, np.clip(det_org, 0, 1))
        D -= found
        V -= found * mean_sev
        inc = rng.binomial(D, HAZARD)
        inc_sev = inc * mean_sev
        D -= inc
        V = np.maximum(V - inc_sev, 0.0)
        V[D == 0] = 0.0

        # ---- trust dynamics
        ok = (a - det_a).sum(1)
        T = T + B["eta"] * (1 - T) * ok - B["kappa"] * T * det_a.sum(1)
        sev_ai = (inc[1] > 0) & (mean_sev[1] >= B["severe"])
        ai_inc_people = np.where(sev_ai.any(1))[0]
        for i in ai_inc_people:
            if rng.random() < B["p_attr"]:
                tm = org.team == org.team[i]
                T[tm] *= (1 - B["kappa_inc"])
        T = np.clip(T, 0, 1)
        tmean = np.empty(n)
        for idx in team_idx:
            tmean[idx] = T[idx].mean()
        T += B["sigma"] * (tmean - T) + scn["calib"] * (scn["trust_cal"] - T)
        T = np.clip(T, 0, 1)

        # ---- skill dynamics
        nref = B["tasks_per_day"]
        verified = (a * p_ver).sum(1)
        practice = (m.sum(1) + B["omega"] * verified) / nref
        unverified = (a.sum(1) - verified) / nref
        S = (S + B["alpha_l"] * np.maximum(S_cap - S, 0) * practice * S / (S + B["s_half"])
             - B["alpha_d"] * np.maximum(S - B["s_floor"], 0) * unverified)
        S = np.clip(S, B["s_floor"], 1.0)

        # ---- leakage through public AI tools
        sens = rng.binomial(a, SENS)
        p_sh = (B["shadow_resid"] * T) if scn["approved_tool"] else np.ones(n)
        disc = rng.binomial(sens, np.clip(p_sh * (1 - scn["dlp"]), 0, 1)[:, None])
        leaks = rng.binomial(disc, B["q_leak"])

        # ---- productivity (tasks per time unit)
        t_man = m / (0.5 + 0.5 * S[:, None])
        t_ai = a * (B["t_ai"] + B["t_ver"] * p_ver)
        tot = n_t.sum()

        rec["trust"][t] = T.mean()
        rec["skill"][t] = S.mean()
        rec["new_defects"][t] = new.sum()
        rec["err_rate"][t] = (err_m.sum() + err_a.sum()) / max(tot, 1)
        rec["latent"][t] = D.sum()
        rec["latent_sev"][t] = V.sum()
        rec["incidents"][t] = inc.sum()
        rec["inc_sev"][t] = inc_sev.sum()
        rec["inc_severe"][t] = (inc * (mean_sev >= B["severe"])).sum()
        rec["inc_by_type"][t] = inc.sum(axis=(0, 1))
        rec["inc_telecom"][t] = inc[:, :, [TASK_NAMES.index("net_config"), TASK_NAMES.index("customer")]].sum()
        rec["disclosures"][t] = disc.sum()
        rec["leaks"][t] = leaks.sum()
        rec["ai_share"][t] = a.sum() / max(tot, 1)
        rec["productivity"][t] = tot / max(t_man.sum() + t_ai.sum(), 1e-9)
        rec["err_manual"][t] = err_m.sum() / max(m.sum(), 1)
        rec["verify"][t] = (a * p_ver).sum() / max(a.sum(), 1)
    return rec


def monte_carlo(scn, runs=30, days=500, seed0=0, **kw):
    recs = [simulate(scn, days=days, seed=seed0 + r, **kw) for r in range(runs)]
    return {k: np.stack([r[k] for r in recs]) for k in recs[0]}
