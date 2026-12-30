"""
Stage 1: small IT company (80 people). Monte Carlo over 4 scenarios, 2 years,
with a 2-week AI outage (stress test of dependency / skill atrophy) at day 400.

Usage: python3 run_small_company.py [--runs 40]
Writes results/results.json, results/fig1_dynamics.png, results/fig2_sweep.png
"""
import argparse, json, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import scenario, monte_carlo, SCENARIOS
from model.params import TASK_NAMES, BEHAVIOUR

OUT = pathlib.Path(__file__).parent / "results"
DAYS, OUTAGE = 500, (400, 410)
COLORS = {"no_ai": "#257de0", "uncontrolled": "#f47230", "approved": "#00b894", "governed": "#f2a600"}
SHORT = {"no_ai": "Без ШІ", "uncontrolled": "Shadow AI", "approved": "Корп. ШІ", "governed": "Керована політика"}


def ci(x):
    return dict(mean=float(np.mean(x)), p05=float(np.percentile(x, 5)), p95=float(np.percentile(x, 95)))


def summarise(r):
    pre = slice(OUTAGE[0] - 30, OUTAGE[0])
    out = slice(*OUTAGE)
    p_leak = float((r["leaks"].sum(1) > 0).mean())
    return dict(
        trust_final=ci(r["trust"][:, OUTAGE[0] - 1]),
        skill_final=ci(r["skill"][:, OUTAGE[0] - 1]),
        ai_share_final=ci(r["ai_share"][:, OUTAGE[0] - 1]),
        verify_rate_final=ci(r["verify"][:, OUTAGE[0] - 1]),
        error_rate_last30=ci(r["err_rate"][:, pre].mean(1)),
        latent_defects_final=ci(r["latent"][:, OUTAGE[0] - 1]),
        incidents_total=ci(r["incidents"].sum(1)),
        incidents_severe=ci(r["inc_severe"].sum(1)),
        incidents_telecom=ci(r["inc_telecom"].sum(1)),
        incident_severity_total=ci(r["inc_sev"].sum(1)),
        incidents_by_type={k: float(r["inc_by_type"][:, :, i].sum(1).mean()) for i, k in enumerate(TASK_NAMES)},
        sensitive_disclosures=ci(r["disclosures"].sum(1)),
        expected_leaks=ci(r["leaks"].sum(1)),
        p_at_least_one_leak=p_leak,
        outage_manual_error_rate=ci(r["err_manual"][:, out].mean(1)),
        outage_productivity_drop=ci(1 - r["productivity"][:, out].mean(1) / r["productivity"][:, pre].mean(1)),
    )


def smooth(y, w=10):
    yp = np.pad(y, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(yp, np.ones(w) / w, mode="valid")


def fig_dynamics(R, path):
    panels = [("trust", "Довіра до ШІ (середня)", False),
              ("skill", "Рівень навичок (середній)", False),
              ("err_rate", "Частка задач з помилкою", True),
              ("latent", "Приховані дефекти (запас)", False),
              ("inc_severe", "Серйозні інциденти, накопичено", "cum"),
              ("disclosures", "Чутливі дані в публічні ШІ, накопичено", "cum")]
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    x = np.arange(DAYS)
    for ax, (key, title, mode) in zip(axs.flat, panels):
        for name, r in R.items():
            y = r[key]
            y = np.cumsum(y, 1) if mode == "cum" else y
            m = y.mean(0)
            lo, hi = np.percentile(y, [5, 95], axis=0)
            if mode is True:
                m, lo, hi = smooth(m), smooth(lo), smooth(hi)
            ax.fill_between(x, lo, hi, color=COLORS[name], alpha=0.15, lw=0)
            ax.plot(x, m, color=COLORS[name], lw=2, label=SHORT[name])
        ax.axvspan(*OUTAGE, color="#999999", alpha=0.25, lw=0)
        ax.set_title(title, fontsize=11, color="#191919", loc="left")
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=9)
        ax.set_xlabel("робочий день", color="#666666", fontsize=9)
    axs[0, 0].text(OUTAGE[0] + 3, 0.95, "збій ШІ", color="#666666", fontsize=8, transform=axs[0, 0].get_xaxis_transform())
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Мала ІТ-компанія (80 осіб): симуляція, середнє та 90% інтервал, параметри — припущення\nЛінії «Shadow AI» і «Корп. ШІ» майже збігаються: вони відрізняються лише витоком даних (останній графік)",
                 fontsize=12, color="#191919")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def sweep(runs, path):
    mults = [0.25, 0.5, 1.0, 1.5, 2.0]
    res = {}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for name in ("uncontrolled", "governed"):
        sev, trust = [], []
        for mlt in mults:
            r = monte_carlo(scenario(name), runs=runs, days=DAYS, ai_err_mult=mlt)
            sev.append(r["inc_severe"].sum(1).mean())
            trust.append(r["trust"][:, -1].mean())
        res[name] = dict(ai_err_mult=mults, severe_incidents=sev, trust_final=trust)
        axs[0].plot(mults, sev, "-o", color=COLORS[name], lw=2, ms=8, label=SHORT[name])
        axs[1].plot(mults, trust, "-o", color=COLORS[name], lw=2, ms=8, label=SHORT[name])
    base = monte_carlo(scenario("no_ai"), runs=runs, days=DAYS)["inc_severe"].sum(1).mean()
    res["no_ai_severe"] = float(base)
    axs[0].axhline(base, color=COLORS["no_ai"], lw=2, ls="--", label=SHORT["no_ai"])
    axs[0].set_title("Серйозні інциденти за 2 роки", loc="left", fontsize=11)
    axs[1].set_title("Довіра до ШІ наприкінці", loc="left", fontsize=11)
    for ax in axs:
        ax.set_xlabel("множник частоти помилок ШІ (1 = базове припущення)", fontsize=9, color="#666666")
        ax.grid(alpha=0.25, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=40)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    R = {name: monte_carlo(scenario(name, outage=OUTAGE), runs=args.runs, days=DAYS) for name in SCENARIOS}
    summary = {name: summarise(r) for name, r in R.items()}
    fig_dynamics(R, OUT / "fig1_dynamics.png")
    sw = sweep(max(10, args.runs // 4), OUT / "fig2_sweep.png")
    json.dump(dict(days=DAYS, outage=OUTAGE, runs=args.runs, behaviour=BEHAVIOUR,
                   scenarios={k: scenario(k) for k in SCENARIOS}, summary=summary, sweep=sw),
              open(OUT / "results.json", "w"), indent=1, ensure_ascii=False, default=str)
    hdr = f"{'scenario':13s} {'trust':>6s} {'skill':>6s} {'AI%':>5s} {'err':>6s} {'severe':>7s} {'telecom':>8s} {'disc':>7s} {'P(leak)':>8s} {'outErr':>7s} {'prodDrop':>8s}"
    print(hdr)
    for k, s in summary.items():
        print(f"{k:13s} {s['trust_final']['mean']:6.2f} {s['skill_final']['mean']:6.2f} {100*s['ai_share_final']['mean']:5.0f} "
              f"{s['error_rate_last30']['mean']:6.3f} {s['incidents_severe']['mean']:7.0f} {s['incidents_telecom']['mean']:8.0f} "
              f"{s['sensitive_disclosures']['mean']:7.0f} {s['p_at_least_one_leak']:8.2f} {s['outage_manual_error_rate']['mean']:7.3f} "
              f"{100*s['outage_productivity_drop']['mean']:7.0f}%")


if __name__ == "__main__":
    main()
