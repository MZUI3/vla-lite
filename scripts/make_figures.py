"""Build the README figures from result files.

uv run python scripts/make_figures.py

Reads results/profile/*.json, results/diag/** and results/exp/**, writes docs/figures/*.png.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vla_lite.stats import wilson_ci

OUT = ROOT / "docs" / "figures"

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, NEUTRAL = "#e1e0d9", "#c3c2b7", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3 (validated)

_KOREAN_FONTS = ["Malgun Gothic", "NanumGothic", "Noto Sans CJK KR"]
_installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update(
    {
        "font.family": [*(f for f in _KOREAN_FONTS if f in _installed), "sans-serif"],
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


def style_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)


def _block(ax, x, y, w, h, color, radius):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            linewidth=0,
            facecolor=color,
        )
    )


def _profile_parts(gpu_tag: str) -> tuple[float, list[float]]:
    """(total ms, [vision, language model, denoise, other]) of one profile run."""
    path = ROOT / f"results/profile/lerobot_smolvla_libero__{gpu_tag}.json"
    s = {k: v["ms_per_chunk"] for k, v in json.loads(path.read_text())["stages"].items()}
    total = s["sample_actions (total)"]
    vision = s["vision encoder"] + s["connector"]
    lm = s["prefix LM pass (KV cache)"]
    denoise = s["denoise_step"]
    return total, [vision, lm, denoise, total - vision - lm - denoise]


def latency_breakdown():
    """Where one action-chunk inference spends its time, per GPU (tall segmented bars)."""
    names = [
        "비전 인코더 (카메라 2대)",
        "언어 모델 (prefix 1회)",
        "action expert (denoise 10회)",
        "기타 (약 1%)",
    ]
    colors = [ORANGE, AQUA, BLUE, NEUTRAL]
    rows = [("RTX 3060", *_profile_parts("RTX3060")), ("RTX 5060 Ti", *_profile_parts("RTX5060Ti"))]
    shares = [parts[2] / total for _, total, parts in rows]

    width, height, gap = 900, 190, 2  # layout units; 100 units = 1 inch
    left, bar_w, bar_h = 150, 750, 28
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=200)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=1, bottom=0)

    ax.text(
        0,
        172,
        f"두 GPU 모두 추론 지연의 {min(shares):.0%}~{max(shares):.0%}는 action expert의 반복 계산",
        fontsize=11,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        0,
        152,
        "lerobot/smolvla_libero · 행동 chunk 1회 추론의 단계별 평균 지연 (막대 하나가 100%)",
        fontsize=8.5,
        color=MUTED,
        va="center",
    )

    for row, (gpu, total, parts) in enumerate(rows):
        y0 = 100 - row * 40
        ax.text(0, y0 + bar_h / 2 + 6, gpu, fontsize=9, fontweight="bold", color=INK, va="center")
        ax.text(0, y0 + bar_h / 2 - 8, f"{total:.0f}ms", fontsize=8.5, color=INK2, va="center")
        x = float(left)
        for ms, color in zip(parts, colors, strict=True):
            w = ms / total * bar_w
            _block(ax, x + gap / 2, y0, max(w - gap, 0.5), bar_h, color, 4)
            # print inside only what fits: full label, value only, or nothing
            label = f"{ms:.0f}ms · {ms / total:.0%}" if w > 95 else f"{ms:.0f}ms" if w > 45 else ""
            if label:
                ax.text(
                    x + 8,
                    y0 + bar_h / 2,
                    label,
                    fontsize=8.5,
                    color="#ffffff",
                    fontweight="bold",
                    va="center",
                )
            x += w

    legend_x = float(left)
    for name, color in zip(names, colors, strict=True):
        _block(ax, legend_x, 25, 10, 10, color, 2)
        t = ax.text(legend_x + 15, 30, name, fontsize=8.5, color=INK2, va="center")
        fig.canvas.draw()
        legend_x = t.get_window_extent().transformed(ax.transData.inverted()).x1 + 22

    fig.savefig(OUT / "latency_breakdown.png")
    plt.close(fig)


def _suite_rates(condition: str) -> dict[str, tuple[float, float, float, int]]:
    """suite -> (rate, ci_lo, ci_hi, n), rates in percent, from the eval-gap sweep."""
    path = ROOT / "results/diag/eval_gap" / condition / "episodes.jsonl"
    by_suite: dict[str, list[bool]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            by_suite.setdefault(r["suite"], []).append(r["success"])
    out = {}
    for suite, ok in by_suite.items():
        lo, hi = wilson_ci(sum(ok), len(ok))
        out[suite] = (100 * sum(ok) / len(ok), 100 * lo, 100 * hi, len(ok))
    return out


def eval_gap():
    """Offline chunk error is flat over the horizon, yet executing the whole chunk fails."""
    off = json.loads(
        (ROOT / "results/diag/offline_chunk_error__lerobot_smolvla_libero.json").read_text()
    )

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.15, wspace=0.24)
    marker = {"markersize": 6.5, "markeredgecolor": SURFACE, "markeredgewidth": 1.5}
    title = {"fontsize": 10.5, "fontweight": "bold", "color": INK, "loc": "left", "pad": 22}

    # left: offline error by position in the chunk (single series -> no legend)
    err = off["overall"]["motion_err_by_h"]
    a.plot(range(len(err)), err, color=BLUE, linewidth=1.6, solid_capstyle="round")
    a.plot(len(err) - 1, err[-1], "o", color=BLUE, **marker)
    mean = sum(err) / len(err)
    a.text(len(err) + 0.5, err[-1], f"평균 {mean:.2f}", fontsize=8.5, color=INK, va="center")
    a.set_xlim(-1, 59)
    a.set_ylim(0, 0.3)
    a.set_xticks([0, 10, 20, 30, 40, 49])
    a.set_yticks([0, 0.1, 0.2, 0.3])
    a.set_xlabel("chunk 안의 위치 (스텝)", fontsize=8.5, color=INK2)
    a.set_ylabel("예측 오차 (행동 표준편차 단위)", fontsize=8.5, color=INK2)
    a.set_title("오프라인: 예측은 chunk 끝까지 정확하다", **title)
    a.text(
        0,
        1.04,
        f"학습 데이터 관측 {off['overall']['n']}개, 예측한 50스텝과 데모 행동의 차이",
        transform=a.transAxes,
        fontsize=8,
        color=MUTED,
    )
    style_axes(a)

    # right: closed-loop success vs. executed steps per chunk, same episodes in every condition
    steps = {1: _suite_rates("nact1"), 10: _suite_rates("nact10"), 50: _suite_rates("base")}
    xs = list(steps)
    series = [("libero_spatial", "LIBERO-Spatial", BLUE), ("libero_10", "LIBERO-Long", ORANGE)]
    n_total = 0
    for suite, name, color in series:
        ys = [steps[x][suite][0] for x in xs]
        n_total += steps[10][suite][3]
        for x in xs:
            b.plot([x, x], steps[x][suite][1:3], color=color, linewidth=1.2, alpha=0.45)
        b.plot(
            xs, ys, "-o", color=color, linewidth=1.6, label=f"{name} (작업 3개 × 20회)", **marker
        )
        b.text(12, ys[1] + 5, f"{ys[1]:.0f}%", fontsize=8.5, color=INK, va="center")
        b.text(52, ys[2], f"{ys[2]:.0f}%", fontsize=8.5, color=INK, va="center")
    b.set_xlim(-3, 58)
    b.set_ylim(0, 100)
    b.set_xticks(xs)
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_xlabel("재관측 없이 실행하는 스텝 수 (n_action_steps)", fontsize=8.5, color=INK2)
    b.set_ylabel("성공률 (%)", fontsize=8.5, color=INK2)
    b.set_title("closed-loop: 통째로 실행하면 실패한다", **title)
    b.text(
        0,
        1.04,
        f"같은 {n_total}개 에피소드에서 실행 길이만 변경. 세로선은 95% 신뢰구간",
        transform=b.transAxes,
        fontsize=8,
        color=MUTED,
    )
    b.legend(
        loc="lower left",
        fontsize=8,
        frameon=False,
        labelcolor=INK2,
        handlelength=1.6,
        borderaxespad=0.3,
    )
    style_axes(b)

    fig.savefig(OUT / "eval_gap.png")
    plt.close(fig)


# --- sensitivity experiments (results/exp), each paired with the baseline episodes -------------

EXP = ROOT / "results/exp"
BASELINE = ROOT / "results/eval/lerobot_smolvla_libero__nact10/episodes.jsonl"
MARKER = {"markersize": 6.5, "markeredgecolor": SURFACE, "markeredgewidth": 1.5}
TITLE = {"fontsize": 10.5, "fontweight": "bold", "color": INK, "loc": "left", "pad": 22}
LEGEND = {"fontsize": 8, "frameon": False, "labelcolor": INK2, "borderaxespad": 0.3}


def _episodes(path: Path) -> dict[tuple, bool]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[(r["suite"], r["task_id"], r["init_state"])] = r["success"]
    return out


def _rate(ok: list[bool]) -> tuple[float, float, float, int]:
    """(rate, ci_lo, ci_hi) in percent, and n."""
    lo, hi = wilson_ci(sum(ok), len(ok))
    return 100 * sum(ok) / len(ok), 100 * lo, 100 * hi, len(ok)


def _conditions(names: list[str | None], suites: tuple[str, ...] | None = None) -> list[tuple]:
    """Success rate of each condition (None = baseline) on the episodes all of them have run.

    Conditions may hold different numbers of episodes (one extended to 800, another stopped
    early); a figure compares them on the common set only.
    """
    recs = [_episodes(BASELINE if n is None else EXP / n / "episodes.jsonl") for n in names]
    keys = set.intersection(*(set(r) for r in recs))
    keys = sorted(k for k in keys if suites is None or k[0] in suites)
    return [_rate([r[k] for k in keys]) for r in recs]


def _subtitle(ax, text):
    ax.text(0, 1.04, text, transform=ax.transAxes, fontsize=8, color=MUTED)


def _ci_series(ax, xs, rates, color, label=None):
    for x, (_, lo, hi, _) in zip(xs, rates, strict=True):
        ax.plot([x, x], [lo, hi], color=color, linewidth=1.2, alpha=0.45)
    ax.plot(xs, [r[0] for r in rates], "-o", color=color, linewidth=1.6, label=label, **MARKER)


def _vertical_grid(ax):
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)


def flow_steps():
    """Fewer denoise iterations: latency falls 3x, closed-loop success does not move."""
    counts = [10, 5, 3, 2, 1]
    tags = ["RTX5060Ti", *(f"RTX5060Ti__steps{n}" for n in counts[1:])]
    names = ["비전 인코더", "언어 모델", "action expert (denoise)", "기타"]
    colors = [ORANGE, AQUA, BLUE, NEUTRAL]

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.15, wspace=0.24)

    # left: latency by stage for each iteration count (stacked bars on a common baseline)
    ys = list(range(len(counts)))[::-1]
    medians = []
    for y, tag in zip(ys, tags, strict=True):
        _, parts = _profile_parts(tag)
        path = ROOT / f"results/profile/lerobot_smolvla_libero__{tag}.json"
        medians.append(json.loads(path.read_text())["end_to_end_ms"]["median"])
        x = 0.0
        for ms, color, name in zip(parts, colors, names, strict=True):
            a.barh(
                y,
                ms,
                left=x,
                height=0.42,
                color=color,
                edgecolor=SURFACE,
                linewidth=1.5,
                label=name if y == ys[0] else None,
            )
            x += ms
        a.text(x + 4, y, f"{medians[-1]:.0f}ms", fontsize=8.5, color=INK, va="center")
    a.set_yticks(ys, [f"{n}회" for n in counts])
    a.set_xlim(0, 235)
    a.set_ylim(-0.6, len(counts) - 0.4)
    a.set_xticks([0, 50, 100, 150, 200])
    a.set_xlabel(
        "chunk 1회 추론 지연 (ms). 세로선 간격 50ms가 제어 1스텝", fontsize=8.5, color=INK2
    )
    a.set_ylabel("denoise 반복 횟수", fontsize=8.5, color=INK2)
    a.set_title(f"지연: {medians[0]:.0f}ms가 {medians[-1]:.0f}ms로 줄어든다", **TITLE)
    _subtitle(a, "RTX 5060 Ti · 단계별 평균. 막대 끝 숫자는 전체 지연의 중앙값")
    _vertical_grid(a)
    a.legend(loc="lower right", handlelength=1.0, handleheight=0.9, **LEGEND)

    # right: closed-loop success on the same episodes
    rates = _conditions([None, *(f"steps{n}" for n in counts[1:])])
    xs = list(range(len(counts)))
    b.axhline(rates[0][0], color=AXIS, linewidth=1.0)
    _ci_series(b, xs, rates, BLUE)
    for i, ha in ((0, "left"), (len(xs) - 1, "right")):
        dx = 0.12 if ha == "left" else -0.12
        b.text(xs[i] + dx, rates[i][0] + 9, f"{rates[i][0]:.1f}%", fontsize=8.5, color=INK, ha=ha)
    b.set_xlim(-0.4, len(counts) - 0.6)
    b.set_ylim(0, 100)
    b.set_xticks(xs, [f"{n}회" for n in counts])
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_xlabel("denoise 반복 횟수", fontsize=8.5, color=INK2)
    b.set_ylabel("성공률 (%)", fontsize=8.5, color=INK2)
    b.set_title("성공률: 1회까지 줄여도 유지된다", **TITLE)
    _subtitle(b, f"같은 {rates[0][3]}개 에피소드. 세로선은 95% 신뢰구간, 가로선은 10회(기준선)")
    style_axes(b)

    fig.savefig(OUT / "flow_steps.png")
    plt.close(fig)


def delay():
    """Injected inference latency vs. closed-loop success."""
    conds = [(0, None), (100, "delay2"), (200, "delay4"), (500, "delay10")]
    xs = [ms for ms, _ in conds]
    ticks = ["0", "100ms", "200ms\n(RTX 5060 Ti)", "500ms\n(RTX 3060)"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.19, wspace=0.24)

    rates = _conditions([name for _, name in conds])
    _ci_series(a, xs, rates, BLUE)
    for i in (0, 2, 3):
        a.text(xs[i] + 12, rates[i][0] + 8, f"{rates[i][0]:.1f}%", fontsize=8.5, color=INK)
    a.set_title("지연이 길수록 성공률이 떨어진다", **TITLE)
    _subtitle(
        a, f"같은 {rates[0][3]}개 에피소드. 세로선은 95% 신뢰구간. 괄호는 그 지연이 나오는 GPU"
    )

    groups = [
        (("libero_spatial", "libero_object", "libero_goal"), "Spatial · Object · Goal", BLUE),
        (("libero_10",), "Long", ORANGE),
    ]
    for suites, name, color in groups:
        rs = _conditions([name for _, name in conds], suites)
        _ci_series(b, xs, rs, color, label=f"{name} ({rs[0][3]}개)")
        b.text(xs[-1] + 14, rs[-1][0], f"{rs[-1][0]:.0f}%", fontsize=8.5, color=INK, va="center")
    b.set_title("긴 작업이 더 많이 잃는다", **TITLE)
    _subtitle(b, "suite별. Long은 한 에피소드에서 두 가지 일을 이어서 하는 작업")
    b.legend(loc="lower left", handlelength=1.6, **LEGEND)

    for ax in (a, b):
        ax.set_xlim(-30, 580)
        ax.set_ylim(0, 100)
        ax.set_xticks(xs, ticks)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel("주입한 추론 지연", fontsize=8.5, color=INK2)
        ax.set_ylabel("성공률 (%)", fontsize=8.5, color=INK2)
        style_axes(ax)

    fig.savefig(OUT / "delay.png")
    plt.close(fig)


def quantization():
    """Per-component weight quantization: offline chunk error next to closed-loop success."""
    rows = [
        ("원본", None, ""),
        ("전체 8비트", "q_all8", "__q_all8"),
        ("action expert 4비트", "q_expert4", "__q_expert4"),
        ("비전 인코더 4비트", "q_vision4", "__q_vision4"),
        ("언어 모델 4비트", "q_lm4", "__q_lm4"),
    ]
    ys = list(range(len(rows)))[::-1]

    def offline(tag):
        path = ROOT / f"results/diag/offline_chunk_error__lerobot_smolvla_libero{tag}.json"
        d = json.loads(path.read_text())["overall"]
        return sum(d["motion_err_by_h"]) / len(d["motion_err_by_h"]), d["n"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.3), dpi=200)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.79, bottom=0.16, wspace=0.12)

    errs = [offline(tag) for _, _, tag in rows]
    a.barh(ys, [e for e, _ in errs], height=0.42, color=BLUE)
    box = {"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5}  # keeps gridlines off the text
    for y, (e, _) in zip(ys, errs, strict=True):
        a.text(e + 0.004, y, f"{e:.3f}", fontsize=8.5, color=INK, va="center", bbox=box)
    a.set_yticks(ys, [name for name, _, _ in rows])
    a.set_xlim(0, 0.3)
    a.set_xticks([0, 0.1, 0.2, 0.3])
    a.set_xlabel("오프라인 예측 오차 (행동 표준편차 단위)", fontsize=8.5, color=INK2)
    a.set_title("오프라인: 비전과 언어 모델이 함께 나빠진다", **TITLE)
    _subtitle(a, f"학습 데이터 관측 {errs[0][1]}개, 예측 chunk와 데모 행동의 차이")

    rates = _conditions([name for _, name, _ in rows])
    b.axvline(rates[0][0], color=AXIS, linewidth=1.0)
    for y, (rate, lo, hi, _) in zip(ys, rates, strict=True):
        b.plot([lo, hi], [y, y], color=BLUE, linewidth=1.2, alpha=0.45)
        b.plot(rate, y, "o", color=BLUE, **MARKER)
        b.text(rate, y + 0.28, f"{rate:.1f}%", fontsize=8.5, color=INK, ha="center")
    b.set_yticks(ys, [""] * len(rows))
    b.set_xlim(0, 100)
    b.set_xticks([0, 25, 50, 75, 100])
    b.set_xlabel("closed-loop 성공률 (%)", fontsize=8.5, color=INK2)
    b.set_title("closed-loop: 언어 모델만 무너진다", **TITLE)
    _subtitle(b, f"같은 {rates[0][3]}개 에피소드. 가로선은 95% 신뢰구간, 세로선은 원본")

    for ax in (a, b):
        ax.set_ylim(-0.6, len(rows) - 0.3)
        _vertical_grid(ax)
    a.tick_params(axis="y", labelsize=8.5, labelcolor=INK2)

    fig.savefig(OUT / "quantization.png")
    plt.close(fig)


def overview():
    """Cost next to sensitivity, per component: the expensive part is the robust one."""
    total, (vision, lm, denoise, _) = _profile_parts("RTX5060Ti")
    rows = [
        ("action expert", denoise, "q_expert4", BLUE),
        ("비전 인코더", vision, "q_vision4", ORANGE),
        ("언어 모델", lm, "q_lm4", AQUA),
    ]
    ys = list(range(len(rows)))[::-1]
    base, *rates = _conditions([None, *(cond for _, _, cond, _ in rows)])

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 2.9), dpi=200)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.76, bottom=0.19, wspace=0.12)

    # left: share of one chunk inference
    for y, (_, ms, _, color) in zip(ys, rows, strict=True):
        a.barh(y, 100 * ms / total, height=0.42, color=color)
        a.text(100 * ms / total + 1.5, y, f"{ms / total:.0%}", fontsize=8.5, color=INK, va="center")
    a.set_yticks(ys, [name for name, _, _, _ in rows])
    a.set_xlim(0, 100)
    a.set_xlabel("chunk 1회 추론 지연에서의 비중 (%)", fontsize=8.5, color=INK2)
    a.set_title("비용: 지연의 대부분은 action expert", **TITLE)
    _subtitle(a, f"RTX 5060 Ti, 전체 {total:.0f}ms. 나머지 약 1%는 기타")

    # right: closed-loop success with that component's weights at 4 bits
    b.axvline(base[0], color=AXIS, linewidth=1.0)
    b.text(base[0] + 1.5, ys[0] + 0.42, f"원본 {base[0]:.1f}%", fontsize=8, color=MUTED)
    for y, (_, _, _, color), (rate, lo, hi, _) in zip(ys, rows, rates, strict=True):
        b.plot([lo, hi], [y, y], color=color, linewidth=1.2, alpha=0.45)
        b.plot(rate, y, "o", color=color, **MARKER)
        b.text(lo - 2, y, f"{rate:.1f}%", fontsize=8.5, color=INK, ha="right", va="center")
    b.set_yticks(ys, [""] * len(rows))
    b.set_xlim(0, 100)
    b.set_xlabel(
        "그 구성요소의 가중치만 4비트일 때 closed-loop 성공률 (%)", fontsize=8.5, color=INK2
    )
    b.set_title("민감도: 무너지는 것은 언어 모델", **TITLE)
    _subtitle(b, f"같은 {base[3]}개 에피소드. 가로선은 95% 신뢰구간, 세로선은 원본")

    for ax in (a, b):
        ax.set_ylim(-0.6, len(rows) - 0.3)
        ax.set_xticks([0, 25, 50, 75, 100])
        _vertical_grid(ax)
    a.tick_params(axis="y", labelsize=8.5, labelcolor=INK2)

    fig.savefig(OUT / "overview.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    overview()
    latency_breakdown()
    eval_gap()
    flow_steps()
    delay()
    quantization()
    print(f"saved {sorted(p.name for p in OUT.glob('*.png'))} to {OUT.relative_to(ROOT)}")
