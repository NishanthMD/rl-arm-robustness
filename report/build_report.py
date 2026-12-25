"""Build the project report PDF from the result files.

    python report/build_report.py

Reads results/eval.csv and results/*/seed*/progress.csv, so the result tables and
figures always match the data. Needs Google Chrome to print the PDF.
"""
import csv
import io
import statistics as st
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
PDF = HERE / "RL_Project_Report_Nishanth_Dineshkumar.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#222222"
plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9, "svg.fonttype": "path",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "axes.linewidth": 0.6,
                     "xtick.color": INK, "ytick.color": INK})


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


SETUPS = ["push_baseline", "push_dr_mass", "push_dr_friction", "push_dr_noise", "push_dr_all"]
CONDS = ["default", "heavy_3x", "light_0.3x", "slippery_0.3x", "grippy_2x", "noisy", "combined"]
CNAME = ["default", "heavy ×3", "light ×0.3", "slippery ×0.3", "grippy ×2", "noisy", "combined"]
SEEDS = range(3)
D = {(r["experiment"], int(r["seed"]), r["condition"]): float(r["success_rate"])
     for r in read(RES / "eval.csv")}
P = {(e, s): read(RES / e / f"seed{s}" / "progress.csv") for e in SETUPS for s in SEEDS}
RUNS = list(P)
CUT = 0.85
GOOD = [k for k in RUNS if D[(*k, "default")] >= CUT]
NOISE = ("push_dr_noise", "push_dr_all")
CLEAN = [k for k in GOOD if k[0] not in NOISE]
NOISY = [k for k in GOOD if k[0] in NOISE]
FRIC = [k for k in GOOD if k[0] == "push_dr_friction"]
ALLR = [k for k in GOOD if k[0] == "push_dr_all"]
NOFRIC = [k for k in GOOD if k[0] not in ("push_dr_friction", "push_dr_all")]
MASS = [k for k in GOOD if k[0] in ("push_dr_mass", "push_dr_all")]
NOMASS = [k for k in GOOD if k not in MASS]
BASE = [k for k in GOOD if k[0] == "push_baseline"]
BAD = [k for k in RUNS if k not in GOOD]


def vals(runs, cond):
    return [D[(*k, cond)] for k in runs]


def rng(runs, cond):
    v = vals(runs, cond)
    return f"{min(v):.2f}" if min(v) == max(v) else f"{min(v):.2f}–{max(v):.2f}"


def avg(runs, cond):
    return f"{st.mean(vals(runs, cond)):.2f}"


def final(k):
    return float(P[k][-1]["eval_success"])


def at(k, step, col="train_success"):
    return float(next(r for r in P[k] if int(float(r["step"])) == step)[col])


# Claims made in the text; stop if the data ever changes.
assert len(D) == 105 and all(float(P[k][-1]["step"]) == 1e6 for k in RUNS)
assert (len(GOOD), len(CLEAN), len(NOISY), len(FRIC), len(ALLR), len(NOFRIC)) == (12, 8, 4, 3, 2, 7)
assert (len(MASS), len(NOMASS), len(BASE)) == (5, 7, 2)
assert BAD == [("push_baseline", 2), ("push_dr_noise", 2), ("push_dr_all", 2)]
assert min(vals(NOISY, "noisy")) > max(vals(CLEAN, "noisy"))
assert min(vals(NOISY, "combined")) > max(vals(CLEAN, "combined"))
assert all(D[(*k, "noisy")] < min(D[(*k, c)] for c in CONDS[1:5]) for k in CLEAN)  # noise is each one's worst
assert all(D[(*k, "slippery_0.3x")] < min(D[(*k, c)] for c in CONDS if c != "slippery_0.3x") for k in NOISY)
assert D["push_dr_mass", 2, "slippery_0.3x"] == max(vals(NOFRIC, "slippery_0.3x")) > min(vals(FRIC, "slippery_0.3x"))
assert [k for k in RUNS if final(k) <= 0.10] == BAD and all(final(k) >= 0.80 for k in GOOD)
assert all(final((e, s)) >= 0.95 for e in ("push_dr_mass", "push_dr_friction") for s in SEEDS)
B0 = P[("push_baseline", 0)]
PEAK = max(B0, key=lambda r: float(r["critic_loss"]))
assert int(float(PEAK["step"])) == 260000
assert all(float(r["eval_success"]) <= 0.05 for r in B0 if float(r["step"]) <= 300000)
assert at(("push_baseline", 0), 320000, "eval_success") > 0.05


def svg(fig):
    b = io.StringIO()
    fig.savefig(b, format="svg", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    s = b.getvalue()
    return s[s.index("<svg"):]


def fig_curves():
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.75), sharey=True)
    ax = axes[0, 0]
    for name, label, c, ls in [("reach_baseline", "My SAC", BLUE, "-"), ("sb3_reach_baseline", "SB3", ORANGE, "--")]:
        for s in (0, 1):
            r = read(RES / name / f"seed{s}" / "progress.csv")
            ax.plot([float(x["step"]) / 1e3 for x in r], [float(x["eval_success"]) for x in r],
                    color=c, ls=ls, lw=1.3, label=label if s == 0 else None)
    ax.set_title("FetchReach: my SAC vs SB3", fontsize=9.5)
    ax.set_xlabel("steps (thousands)")
    ax.set_xlim(0, 30)
    ax.legend(fontsize=8, frameon=False, loc="lower right", bbox_to_anchor=(1.04, 0.0), handlelength=1.4,
              handletextpad=0.4, borderpad=0)
    for ax, e in zip(axes.flat[1:], SETUPS):
        for s, c, ls in zip(SEEDS, (BLUE, ORANGE, AQUA), ("-", "--", ":")):
            ax.plot([float(x["step"]) / 1e6 for x in P[(e, s)]], [float(x["eval_success"]) for x in P[(e, s)]],
                    color=c, ls=ls, lw=1.6 if ls == ":" else 1.3, label=f"seed {s}")
        ax.set_title(e, fontsize=9.5)
        ax.set_xlabel("steps (millions)")
        ax.set_xlim(0, 1)
    axes[0, 1].legend(fontsize=8, frameon=False, loc="upper left")
    for ax in axes.flat:
        ax.set_ylim(-0.02, 1.03)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(length=2, labelsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("eval success")
    fig.tight_layout(h_pad=0.9, w_pad=0.8)
    return svg(fig)


def fig_robust():
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.35), sharex=True, sharey=True)
    for ax, c, n in zip(axes.flat, CONDS, CNAME):
        for i, e in enumerate(SETUPS):
            for s in SEEDS:
                ok = (e, s) in GOOD
                ax.plot(D[e, s, c], i + (s - 1) * 0.2, "o", ms=5, mew=1.0, clip_on=False, zorder=3 if ok else 2,
                        mfc=BLUE if ok else "white", mec=BLUE if ok else GREY)
        ax.set_title(n, fontsize=9.5)
        ax.set_yticks(range(5), ["baseline", "mass", "friction", "noise", "all"])
        ax.set_ylim(4.6, -0.6)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ax.grid(axis="x", alpha=0.3, lw=0.5)
        ax.tick_params(length=2, labelsize=8, labelbottom=True)
    key = axes.flat[7]
    key.axis("off")
    for y, ok, t in [(1.2, True, f"learned the task\n(default success ≥ {CUT})"), (2.8, False, "did not reach that")]:
        key.plot(0.03, y, "o", ms=5, mfc=BLUE if ok else "white", mec=BLUE if ok else GREY)
        key.text(0.13, y, t, va="center", fontsize=8.5, color=INK)
    fig.supxlabel("success rate over 50 test episodes", fontsize=9)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    return svg(fig)


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


T_LEARN = table(["Training setup", "Seed 0", "Seed 1", "Seed 2"],
                [[e] + [f"{final((e, s)):.2f}" for s in SEEDS] for e in SETUPS], "num")
T_MEAN = table(["Training setup"] + CNAME,
               [[e] + [f"{st.mean(v):.2f}<span class=sd> ± {st.pstdev(v):.2f}</span>"
                       for c in CONDS for v in [[D[e, s, c] for s in SEEDS]]] for e in SETUPS], "num small")
T_GROUP = table(["Test condition", "Runs compared", "Success, lowest–highest"], [
    ["noisy", "4 trained with noise", rng(NOISY, "noisy")],
    ["", "8 trained without noise", rng(CLEAN, "noisy")],
    ["combined", "4 trained with noise", rng(NOISY, "combined")],
    ["", "8 trained without noise", rng(CLEAN, "combined")],
    ["slippery ×0.3", "3 trained with friction only", rng(FRIC, "slippery_0.3x")],
    ["", "2 trained with everything", rng(ALLR, "slippery_0.3x")],
    ["", "7 trained without varied friction", rng(NOFRIC, "slippery_0.3x")],
    ["light ×0.3", "5 trained with varied mass", rng(MASS, "light_0.3x")],
    ["", "7 trained without varied mass", rng(NOMASS, "light_0.3x")],
    ["heavy ×3", "5 trained with varied mass", rng(MASS, "heavy_3x")],
    ["", "7 trained without varied mass", rng(NOMASS, "heavy_3x")]])
T_SEEDS = table(["Training setup", "Seed"] + CNAME,
                [[e if s == 0 else "", s] + [f"{D[e, s, c]:.2f}" for c in CONDS] for e, s in RUNS], "num small")
sps = [float(P[k][-1]["steps_per_sec"]) for k in RUNS]
mins = [float(P[k][-1]["minutes"]) for k in RUNS]
FIRST = [next(int(float(r["step"])) for r in P[k] if float(r["eval_success"]) >= 0.5) for k in GOOD]

HTML = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Robust Robot-Arm Manipulation with SAC + HER: Project Report</title><meta name="author" content="Nishanth Dineshkumar">
<style>
@page {{ size: A4; margin: 19mm 20mm 18mm; @bottom-center {{ content: counter(page); font: 9pt "STIX Two Text"; }} }}
body {{ font: 10.6pt/1.36 "STIX Two Text", "Times New Roman", serif; color: #111; margin: 0; text-align: justify; hyphens: auto; }}
h1 {{ font-size: 15pt; white-space: nowrap; text-align: center; margin: 0 0 3pt; }}
.by {{ text-align: center; margin: 0 0 8pt; }}
h2 {{ font-size: 12.5pt; font-weight: 400; font-variant: small-caps; letter-spacing: .3pt; border-bottom: .8pt solid #111; padding-bottom: 4pt; margin: 15pt 0 8pt; break-after: avoid; }}
h3 {{ font-size: 11.4pt; margin: 11pt 0 4pt; break-after: avoid; }}
p {{ margin: 0 0 6pt; orphans: 3; widows: 3; }}
ul, ol {{ margin: 0 0 6pt; padding-left: 20pt; }} li {{ margin-bottom: 2.5pt; break-inside: avoid; }}
code {{ font: 9pt Menlo, monospace; white-space: nowrap; hyphens: none; }}
.eq {{ text-align: center; margin: 5pt 0 8pt; }} math {{ font-family: "STIX Two Math"; }}
table {{ border-collapse: collapse; margin: 6pt auto 10pt; font-size: 9.8pt; border-top: 1pt solid #111; border-bottom: 1pt solid #111; break-inside: avoid; text-align: left; line-height: 1.25; hyphens: none; }}
th {{ font-weight: 400; border-bottom: .6pt solid #111; padding: 3pt 7pt; }} td {{ padding: 1.4pt 7pt; }}
tbody tr:first-child td {{ padding-top: 4pt; }} tbody tr:last-child td {{ padding-bottom: 4pt; }}
.num th:not(:first-child), .num td:not(:first-child) {{ text-align: center; font-variant-numeric: tabular-nums; }}
.small {{ font-size: 9pt; }} .small th, .small td {{ padding-left: 4.2pt; padding-right: 4.2pt; white-space: nowrap; }} .sd {{ color: #555; font-size: 8pt; }}
figure {{ margin: 6pt 0 9pt; break-inside: avoid; text-align: center; }} figure svg {{ width: 100%; height: auto; }}
figcaption {{ font-size: 9.6pt; margin-top: 3pt; }}
</style></head><body>
<h1>Robust Robot-Arm Manipulation with SAC + HER: Project Report</h1>
<p class="by">Nishanth Dineshkumar | Updated 25 December 2026 | github.com/NishanthMD/rl-arm-robustness</p>

<h2>1&ensp;Overview</h2>
<p>I implemented goal-conditioned Soft Actor-Critic (SAC) with Hindsight Experience Replay (HER) from scratch in PyTorch, and used it to ask one question: does a robot-arm policy trained in simulation still work when the physics changes, and does randomising the physics during training help? The robot is the 7-DoF Fetch arm in MuJoCo (Gymnasium-Robotics), on two tasks: FetchReach (move the gripper to a target point) and FetchPush (push a block to a target on the table).</p>
<p><b>Main findings.</b> Among the 12 policies that learned to push, the four trained with noise kept working under stronger noise ({rng(NOISY, "noisy")} success), while the eight trained without it did not ({rng(CLEAN, "noisy")}). A block 0.3 or 3 times the normal mass was not a problem for any of them ({min(vals(GOOD, "light_0.3x") + vals(GOOD, "heavy_3x")):.2f} or higher), whether or not they had trained with varied mass. Very low friction stayed difficult for all of them (at most {max(vals(GOOD, "slippery_0.3x")):.2f}). Three of the 15 runs, all with seed 2, did not learn the task.</p>
<p><b>Correction.</b> Earlier versions of this report contain wrong numbers. My code changed the block’s weight but not the inertia that MuJoCo used (Section 3.3), so all heavy, light and combined scores were wrong, and so was the training of the setups that vary the mass. I fixed this, retrained those six runs and tested all 15 policies again.</p>
<p><b>What changed since the first version.</b> The first version had one seed for each of two FetchPush setups, trained for 540,000 steps. There are now five setups with three seeds each, trained for 1,000,000 steps. For the conclusions, this means:</p>
<ul>
<li><b>“Randomising everything from the start stopped learning”</b> did not hold up. Two of three <code>push_dr_all</code> runs learned the task well and one did not learn it.</li>
<li><b>“Noise did the most damage”</b> does hold for the policies trained without noise. The second version withdrew this because a light block seemed at least as harmful, but that came from the inertia bug.</li>
</ul>

<h2>2&ensp;Method</h2>
<h3>2.1&ensp;Soft Actor-Critic</h3>
<p>The policy π(<i>a</i> | <i>s</i>, <i>g</i>) and the critics <i>Q</i><sub>1</sub>, <i>Q</i><sub>2</sub> take the observation <i>s</i> and the goal <i>g</i> as input. Each is a 3-layer MLP with 256 units. The critics are trained towards</p>
<div class="eq"><math display="block"><mi>y</mi><mo>=</mo><mi>r</mi><mo>+</mo><mi>γ</mi><mrow><mo>(</mo><munder><mi>min</mi><mrow><mi>j</mi><mo>=</mo><mn>1</mn><mo>,</mo><mn>2</mn></mrow></munder><msubsup><mi>Q</mi><mi>j</mi><mtext>targ</mtext></msubsup><mo stretchy="false">(</mo><msup><mi>s</mi><mo>′</mo></msup><mo>,</mo><mi>g</mi><mo>,</mo><msup><mi>a</mi><mo>′</mo></msup><mo stretchy="false">)</mo><mo>−</mo><mi>α</mi><mspace width=".2em"/><mi>log</mi><mspace width=".15em"/><mi>π</mi><mo stretchy="false">(</mo><msup><mi>a</mi><mo>′</mo></msup><mo>|</mo><msup><mi>s</mi><mo>′</mo></msup><mo>,</mo><mi>g</mi><mo stretchy="false">)</mo><mo>)</mo></mrow><mo>,</mo><mspace width="1.8em"/><msup><mi>a</mi><mo>′</mo></msup><mo>∼</mo><mi>π</mi><mo stretchy="false">(</mo><mo>·</mo><mo>|</mo><msup><mi>s</mi><mo>′</mo></msup><mo>,</mo><mi>g</mi><mo stretchy="false">)</mo><mo>,</mo></math></div>
<p>with no termination mask, because Fetch episodes end only at the 50-step time limit. The actor minimises E[α log π(<i>a</i> | <i>s</i>, <i>g</i>) − min<sub><i>j</i></sub> <i>Q<sub>j</sub></i>(<i>s</i>, <i>g</i>, <i>a</i>)]. The temperature α is tuned automatically towards a target entropy of −dim(<i>A</i>) = −4. Target critics follow the critics by Polyak averaging with rate τ = 0.05.</p>
<p>Actions are <i>a</i> = tanh(<i>u</i>) with <i>u</i> drawn from a Gaussian, so the log-probability needs the change-of-variables term −Σ<sub><i>i</i></sub> log(1 − tanh² <i>u<sub>i</sub></i>). I compute the logarithm in the stable form 2(log 2 − <i>u<sub>i</sub></i> − softplus(−2<i>u<sub>i</sub></i>)), and clamp log σ to [−20, 2].</p>
<h3>2.2&ensp;Hindsight Experience Replay and input normalisation</h3>
<p>Rewards are sparse: 0 if the achieved goal is within 5 cm of the desired goal, −1 otherwise. The buffer stores whole episodes. When a transition at step <i>t</i> is sampled, with probability 0.8 its goal is replaced by the goal achieved at a random later step of the same episode, and the reward is recomputed for the new goal (the “future” strategy, equivalent to <i>k</i> = 4 relabelled goals per real goal). Observations and goals are normalised with a running mean and standard deviation and clipped to ±5, as in the original HER paper. Unit tests check that the relabelled goal always comes from a later step and that the recomputed reward is correct.</p>
<h3>2.3&ensp;Hyperparameters</h3>
<table>
<tr><td>Network</td><td>3 × 256, ReLU</td><td>Discount γ</td><td>0.95</td></tr>
<tr><td>Optimiser</td><td>Adam, learning rate 0.001</td><td>Target update τ</td><td>0.05</td></tr>
<tr><td>Batch size</td><td>256 (Reach), 512 (Push)</td><td>Initial α</td><td>1.0, tuned automatically</td></tr>
<tr><td>Updates</td><td>1 gradient step per environment step</td><td>HER relabelling probability</td><td>0.8</td></tr>
<tr><td>Replay buffer</td><td>10<sup>6</sup> transitions</td><td>Steps before learning</td><td>1,000</td></tr></table>

<h2>3&ensp;Robustness setup</h2>
<h3>3.1&ensp;Physics randomisation during training</h3>
<p>A wrapper changes the MuJoCo model at every reset. Object mass and inertia are scaled together, and sliding friction is scaled on every contact surface. Gaussian noise is added to actions (then clipped to the valid range) and to the observation vector. The five FetchPush setups differ only in what is randomised:</p>
{table(["Setup", "Randomised during training"], [["push_baseline", "nothing (default physics)"], ["push_dr_mass", "object mass ×0.5–2.0"], ["push_dr_friction", "friction ×0.5–1.5"], ["push_dr_noise", "action noise σ = 0.05, observation noise σ = 5 mm"], ["push_dr_all", "all of the above"]])}
<h3>3.2&ensp;Test conditions</h3>
<p>Every policy is tested on default physics and on six conditions outside all the training ranges.</p>
{table(["Condition", "Change from default physics"], [["default", "none"], ["heavy ×3 / light ×0.3", "object mass ×3 / ×0.3"], ["slippery ×0.3 / grippy ×2", "friction ×0.3 / ×2"], ["noisy", "action noise σ = 0.1, observation noise σ = 1 cm"], ["combined", "mass ×2.5, friction ×0.4, plus the noisy setting"]])}
<h3>3.3&ensp;Two environment bugs</h3>
<p><b>Reset.</b> A scripted controller that moves the gripper straight to the goal succeeded in only 24% of FetchReach episodes under gymnasium-robotics 1.3.1. The cause: version 1.3 resets the simulation without restoring the robot’s initial joint positions and mocap target, so after each reset the gripper starts at about (1.435, 0.264, 0.786) instead of (1.342, 0.749, 0.535), while goals are still sampled around the latter. Restoring the initial state on reset, as version 1.2 did, brought the scripted controller to 100%.</p>
<p><b>Object inertia.</b> This one was in my own wrapper. MuJoCo computes a free object’s inertia once, when the model is loaded, and I did not refresh it after changing the mass. The weight changed, but the block still accelerated like the original 2 kg one. I found it because the light-block results did not fit the physics: with sliding friction, a block released at speed <i>v</i> stops after about <i>v</i>²/(2μ<i>g</i>), whatever its mass. At 0.5 m/s that is 1.27 cm, but the ×0.3 block slid 3.98 cm and the ×3 block 0.45 cm. After refreshing the constants with <code>mj_setConst</code>, they slide 1.20 cm and 1.17 cm. New tests check this. The fix has no effect at normal mass, so the setups that never vary the mass did not need retraining. All results in this report use both fixes.</p>

<h2>4&ensp;Experiments</h2>
{table(["Runs", "Task", "Steps", "Seeds", "Time per run"], [["My SAC", "FetchReach", "30,000", "0, 1", "3 min"], ["SB3 SAC+HER", "FetchReach", "30,000", "0, 1", "4 min"], ["5 setups (Section 3.1)", "FetchPush", "1,000,000", "0, 1, 2", f"{min(mins):.0f}–{max(mins):.0f} min"]])}
<p>Everything ran on the CPU of a MacBook Pro (Apple M5), with Python 3.9, PyTorch 2.8, MuJoCo 3.1.6, gymnasium-robotics 1.3.1 and Stable-Baselines3 (SB3) 2.7.1. FetchReach ran on 16 December 2026 and FetchPush three runs at a time: <code>push_baseline</code>, <code>push_dr_friction</code> and <code>push_dr_noise</code> on 24 December, <code>push_dr_mass</code> and <code>push_dr_all</code> on 25 December, after the inertia fix. During training, each policy was evaluated deterministically on 20 episodes with default physics, every 2,500 steps (Reach) or 20,000 steps (Push). The final FetchPush policies were then tested for 50 episodes under each of the seven conditions, with the same episode seeds for every policy.</p>

<h2>5&ensp;Results</h2>
<figure>{fig_curves()}<figcaption>Figure 1. Success on default physics during training, 20 episodes per point. Top left: FetchReach, two seeds each. Other panels: the five FetchPush setups, one line per seed.</figcaption></figure>
<h3>5.1&ensp;FetchReach: checking the implementation</h3>
<p>Both implementations solved FetchReach within 30,000 steps. My SAC scored 1.00 at every evaluation from the first one (2,500 steps). SB3 reached 1.00 on both seeds at 7,500 steps and stayed there, except for one evaluation of 0.00 on seed 0 at 17,500 steps. My agent’s earlier rise is not a fair speed comparison: it normalises its inputs and the SB3 script does not, and there are only two seeds. The training logs show two expected behaviours. The mean Q-value started at about +7 although every reward is 0 or −1, so the true value cannot be positive; this early overestimation was gone by 7,500 steps. The temperature α fell from 0.23 to below 0.001 within 10,000 steps as the policy became more certain.</p>
<h3>5.2&ensp;FetchPush: learning</h3>
<p>Success at the last evaluation, after 1,000,000 steps:</p>
{T_LEARN}
<p>The seed mattered a great deal. In <code>push_baseline</code>, <code>push_dr_noise</code> and <code>push_dr_all</code>, two seeds ended at 0.80 or higher and seed 2 ended at 0.10 or lower. All three seeds of <code>push_dr_mass</code> and <code>push_dr_friction</code> ended at 0.95 or higher. The 12 runs that learned first reached 0.50 at very different times, between {min(FIRST):,} and {max(FIRST):,} steps, so a low score here means “not learned within 1,000,000 steps”, not “unable to learn”.</p>

<h3>5.3&ensp;FetchPush under changed physics</h3>
<figure>{fig_robust()}<figcaption>Figure 2. Success of the 15 final FetchPush policies in each test condition. Each dot is one seed.</figcaption></figure>
{T_MEAN}
<p>The table gives the mean and standard deviation over three seeds. These averages mix two things: how robust a policy is, and whether it learned the task at all. To look at robustness alone, I compared only the {len(GOOD)} of 15 runs that reached at least {CUT} on default physics. I chose this cut-off after seeing the first set of results. Here the choice makes little difference: the {len(GOOD)} runs scored {min(vals(GOOD, "default")):.2f} or higher and the other three {max(vals(BAD, "default")):.2f} or lower.</p>
{T_GROUP}
<ul>
<li><b>Noise.</b> The eight policies trained without noise scored {rng(CLEAN, "default")} on default physics and {rng(CLEAN, "noisy")} on noisy. For each of them, noise was the most damaging of the five single changes. All four policies trained with noise scored higher than all eight, on both noisy and combined. The test noise was twice as strong as the training noise.</li>
<li><b>Low friction.</b> No policy scored above {max(vals(GOOD, "slippery_0.3x")):.2f} on the slippery surface. The three friction-trained policies scored {rng(FRIC, "slippery_0.3x")}, but the groups overlap: one mass-trained policy also reached {max(vals(NOFRIC, "slippery_0.3x")):.2f}. These runs do not show clearly that randomising friction helped.</li>
<li><b>Light and heavy block.</b> Every policy handled both, including the seven that never saw a change in mass.</li>
<li><b>Everything randomised.</b> The two <code>push_dr_all</code> policies that learned scored {rng(ALLR, "default")} on default, {rng(ALLR, "noisy")} on noisy and {rng(ALLR, "combined")} on combined, but only {rng(ALLR, "slippery_0.3x")} on the slippery surface.</li>
</ul>
<p>My interpretation, which I have not tested: on a slippery surface the block slides further after each push, so a policy tuned to normal friction overshoots. Changing the mass does not change that distance, which fits the good light and heavy results. Noise hurts because the policy acts on precise block and gripper positions, and observation noise of 1 cm is a fifth of the 5 cm success threshold.</p>

<h2>6&ensp;What I learned and the difficulties</h2>
<ul>
<li><b>One seed is not a result.</b> My first <code>push_dr_all</code> run suggested that randomising everything stops learning. With three seeds and more steps, two of three runs learned.</li>
<li><b>Separate “did not learn” from “not robust”.</b> The averages alone hide the effect of noise training, because one seed in each noise setup never learned the task.</li>
<li><b>Sparse rewards need patience.</b> Most FetchPush runs stayed near 5% success for hundreds of thousands of steps before improving. The relabelling indices were easy to get wrong, so I wrote unit tests for the buffer.</li>
<li><b>The policy’s log-probability is numerically fragile.</b> The textbook form of the tanh correction gives NaN or infinity near ±1; the stable form and the clamp on log σ avoid this.</li>
<li><b>Logs explain more than the success curve.</b> They showed the early Q-value overestimation in FetchReach. In <code>push_baseline</code> seed 0, the critic loss peaked ({float(PEAK["critic_loss"]):.2f} at 260,000 steps) before evaluation success first rose (320,000 steps).</li>
<li><b>Time limits are not real endings.</b> Treating the 50-step limit as termination would bias the value estimates, so the critic target has no termination mask.</li>
<li><b>Check the environment, not only the agent.</b> A scripted controller exposed a reset bug in the simulator package itself (Section 3.3).</li>
<li><b>Check that a randomised parameter really changes the physics.</b> The mass value in the model was right, but the motion was wrong. I reported a “light block problem” that was my own bug. Comparing one sliding block with a textbook formula would have caught it before training.</li>
<li><b>Compute is the main limit.</b> At about {st.mean(sps):.0f} steps per second per run on a laptop CPU, three at a time, the 15 FetchPush runs took about 11 hours.</li>
</ul>

<h2>7&ensp;Conclusions</h2>
<ol>
<li><b>My SAC implementation works.</b> It solves FetchReach as reliably as SB3 with the same main settings, and it can learn FetchPush.</li>
<li><b>A policy trained on one physics setting is fragile to some changes, not all.</b> The two <code>push_baseline</code> policies that learned scored {rng(BASE, "default")} on default physics and {rng(BASE, "light_0.3x")} with a light block, but {rng(BASE, "slippery_0.3x")} on a slippery surface and {rng(BASE, "noisy")} with noise.</li>
<li><b>Policies trained with noise handled stronger noise.</b> This is the clearest effect in the study: the two groups do not overlap. It still rests on four runs against eight.</li>
<li><b>Randomisation did not fix everything.</b> Varying the friction from ×0.5 to ×1.5 did not make any policy reliable at ×0.3, and the policies handled mass changes without mass randomisation.</li>
<li><b>Learning itself is not yet reliable.</b> Three of the 15 runs did not reach {CUT} on default physics within 1,000,000 steps. This is the reliability problem behind my research plan: a learned model needs a way to tell when its inputs have moved outside what it was trained on, and a safe fallback when they have.</li>
</ol>
<p><b>Limits.</b> Three seeds per setup is few, and the spread between seeds is large, so differences between the averages are weak evidence. The comparison of 12 runs uses a cut-off chosen after seeing the results. With 50 test episodes, one episode is 0.02 of the success rate, so small differences should not be read as real. All results are in simulation.</p>
<p><b>Next experiments.</b> (1) Add more seeds, and fix the cut-off for “learned” in advance. (2) Train longer, to see whether the three runs that did not learn catch up. (3) Train with a wider friction range, since the slippery surface was the weakest condition for every noise-trained policy. (4) Start from a trained default-physics policy and widen the randomisation gradually (a curriculum). (5) Test whether a simple check on the input, such as its distance from the training data, can predict the episodes in which the policy will fail.</p>

<h2 style="break-before: page">Appendix: every FetchPush run</h2>
<p>Success rate over 50 test episodes, final policy after 1,000,000 steps.</p>
{T_SEEDS}
</body></html>"""

if __name__ == "__main__":
    page = HERE / "_report.html"
    page.write_text(HTML)
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={PDF}", page.as_uri()], check=True, capture_output=True, timeout=90)
    page.unlink()
    print(f"Wrote {PDF}")
