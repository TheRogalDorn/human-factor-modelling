"""
Parameters of the AI over-trust cascade model.

EVERY number below is tagged in the comment:
  [A]  assumption of the author (not calibrated, chosen to be plausible),
  [L]  direction/order of magnitude motivated by the literature (see
       ../ROADMAP.md, section "Data sources"), but NOT fitted to data.
No parameter is yet estimated from empirical data. Results are therefore
qualitative (mechanism demonstration), not quantitative predictions.

Time step: one working day. 250 working days = 1 year.
"""
from copy import deepcopy

# ---------------------------------------------------------------- task types
# e_h    : base human error probability per task (skill = 1)            [A, HEP order as in THERP/HEART]
# e_ai   : probability an AI-produced output contains a substantive error [L, e.g. Perry et al. 2023; Pearce et al. 2022 for code]
# sens   : probability the task involves sensitive data (credentials,
#          topology, PII, contracts) that a user may paste into AI        [A]
# growth : daily growth of a latent defect's severity while undetected
#          ("snowball": others build on top of it)                        [A]
# detect : daily probability that organisational controls (code review,
#          QA, monitoring, audit) catch a latent defect, full-skill staff  [A]
# hazard : daily probability that a latent defect manifests as incident  [A]
# critical: task type is subject to mandatory review policy               [A]
# telecom : task touches the telecom/network layer                        [-]
TASKS = {
    "code":       dict(e_h=0.040, e_ai=0.080, sens=0.10, growth=0.010, detect=0.030, hazard=0.004, critical=True,  telecom=False,
                       incident="security/functional defect in product"),
    "net_config": dict(e_h=0.030, e_ai=0.100, sens=0.50, growth=0.020, detect=0.020, hazard=0.010, critical=True,  telecom=True,
                       incident="network outage / exposed service (VPN, DNS, firewall, routing)"),
    "customer":   dict(e_h=0.030, e_ai=0.050, sens=0.30, growth=0.000, detect=0.050, hazard=0.005, critical=False, telecom=True,
                       incident="wrong answer / SLA breach towards client"),
    "docs_admin": dict(e_h=0.020, e_ai=0.040, sens=0.15, growth=0.005, detect=0.020, hazard=0.001, critical=False, telecom=False,
                       incident="wrong documentation / runbook"),
    "hr_finance": dict(e_h=0.020, e_ai=0.060, sens=0.70, growth=0.005, detect=0.030, hazard=0.003, critical=False, telecom=False,
                       incident="compliance / financial error"),
}
TASK_NAMES = list(TASKS)

# ---------------------------------------------------------------- roles
# size: head-count in the 80-person reference company                      [A]
# mix : share of the role's daily tasks per task type                      [A]
# skill0: initial skill (mean, sd)                                         [A]
ROLES = {
    "dev":     dict(size=40, mix=dict(code=0.75, docs_admin=0.20, customer=0.05), skill0=(0.80, 0.08)),
    "qa":      dict(size=8,  mix=dict(code=0.60, docs_admin=0.30, customer=0.10), skill0=(0.80, 0.08)),
    "netops":  dict(size=6,  mix=dict(net_config=0.70, code=0.10, docs_admin=0.20), skill0=(0.85, 0.06)),
    "support": dict(size=10, mix=dict(customer=0.70, net_config=0.10, docs_admin=0.20), skill0=(0.75, 0.08)),
    "mgmt":    dict(size=8,  mix=dict(docs_admin=0.60, customer=0.30, hr_finance=0.10), skill0=(0.80, 0.08)),
    "admin":   dict(size=8,  mix=dict(hr_finance=0.70, docs_admin=0.30), skill0=(0.80, 0.08)),
}

# ---------------------------------------------------------------- behaviour
BEHAVIOUR = dict(
    tasks_per_day=6.0,     # mean tasks per person per day (Poisson)                 [A]
    trust0=(0.45, 0.10),   # initial trust in AI, mean/sd                             [A]
    u_min=0.05, u_max=0.90,  # share of tasks delegated to AI at trust 0 / trust 1    [A]
    # verification of AI output: p_ver = v_min + (v_max - v_min) * (1 - trust)
    v_min=0.05, v_max=0.90,  # automation bias: high trust -> little checking        [L: Parasuraman & Manzey 2010; Lee et al. CHI 2025]
    d_ver=0.85,            # P(detect error | verified), multiplied by skill          [A]
    d_self=0.50,           # P(detect own manual error), multiplied by skill          [A]
    gamma_h=1.5,           # human error inflation at zero skill: e_h*(1+gamma_h*(1-S)) [A]
    gamma_p=1.0,           # AI error inflation from poor prompting/context at low skill [A]
    beta=0.005,            # error-propagation strength of upstream latent defects    [A]
    # trust dynamics
    eta=0.0020,            # trust gain per AI task that *looked* fine                [A]
    kappa=0.015,           # trust loss per AI error the person caught               [A]
    kappa_inc=0.10,        # team-wide trust loss when a severe incident is traced to AI   [A]
    p_attr=0.3,            # P(incident caused by AI output is traced back to AI)     [A]
    sigma=0.05,            # daily pull of trust towards team mean (social norm)      [A]
    severe=3.0,            # incident is 'severe' if its defect snowballed to >= this severity [A]
    # skill dynamics ("use it or lose it")
    alpha_l=0.004,         # learning rate from manual practice                       [A]
    alpha_d=0.004,         # decay rate from unverified AI delegation                 [L: Budzyń et al. 2025 deskilling]
    s_floor=0.20,          # skill never decays below this                            [A]
    s_half=0.30,           # recovery slows at low skill: rate *= S/(S+s_half)        [A]
    omega=0.5,             # verifying an AI output counts as this much practice      [A]
    s_cap_gain=0.10,       # skill ceiling = initial skill + this                     [A]
    # leakage via public AI tools (shadow AI)
    q_leak=2e-4,           # P(one sensitive disclosure to a public model becomes an
                           #   external leak: retention/training, account compromise,
                           #   reproduction to another user)                         [A]
    shadow_resid=0.15,     # with an approved tool: P(still using a public tool) * trust [L: Microsoft Work Trend Index 2024 BYOAI]
    # productivity: time units per task
    t_ai=0.5,              # AI-assisted task, without verification                   [A]
    t_ver=0.25,            # extra time to verify an AI output                       [A]
)

# ---------------------------------------------------------------- scenarios
# avail        : AI available at all
# approved_tool: company provides an enterprise tool with no training on prompts
# v_floor      : mandatory verification probability for critical task types
# calib        : AI-literacy training, pulls trust towards calibrated level
# forced_manual: share of tasks reserved for manual practice
# dlp          : share of sensitive pastes blocked by DLP
# review_mult  : strength of organisational controls (1 = normal)
BASE_SCENARIO = dict(avail=1.0, approved_tool=False, v_floor=0.0, calib=0.0,
                     trust_cal=0.55, forced_manual=0.0, dlp=0.0, review_mult=1.0,
                     outage=None)

SCENARIOS = {
    "no_ai":        dict(avail=0.0, label="Без ШІ (контроль)"),
    "uncontrolled": dict(label="Неконтрольоване використання (shadow AI)"),
    "approved":     dict(approved_tool=True, label="Корпоративний інструмент, без інших заходів"),
    "governed":     dict(approved_tool=True, v_floor=0.70, calib=0.02, forced_manual=0.10,
                         dlp=0.60, label="Керована політика (перевірка, навчання, практика, DLP)"),
}


def scenario(name, **over):
    s = deepcopy(BASE_SCENARIO)
    s.update({k: v for k, v in SCENARIOS[name].items()})
    s.update(over)
    s["name"] = name
    return s
