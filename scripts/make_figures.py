"""Build the README figures from result files.

uv run python scripts/make_figures.py

Reads results/profile/*.json and results/diag/** and writes docs/figures/*.png.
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


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    latency_breakdown()
    eval_gap()
    print(f"saved {sorted(p.name for p in OUT.glob('*.png'))} to {OUT.relative_to(ROOT)}")
