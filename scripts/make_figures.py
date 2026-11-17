"""Build the README figures from result files.

uv run python scripts/make_figures.py

Reads results/profile/*.json, results/diag/*.json and results/eval/*/summary.json and writes
docs/figures/*.png. Numbers quoted from the SmolVLA paper are marked as such below.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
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

# SmolVLA paper (arXiv 2506.01844), Table 13 "Action execution steps", LIBERO-Spatial column.
PAPER_EXEC_STEPS = {1: 89, 10: 89, 30: 76, 50: 54}


def style_axes(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)


def latency_breakdown():
    """Where one action-chunk inference spends its time (tall segmented bar)."""
    d = json.loads((ROOT / "results/profile/lerobot_smolvla_libero__RTX3060.json").read_text())
    s = {k: v["ms_per_chunk"] for k, v in d["stages"].items()}
    total = s["sample_actions (total)"]
    vision = s["vision encoder"] + s["connector"]
    lm = s["prefix LM pass (KV cache)"]
    denoise = s["denoise_step"]
    parts = [
        ("비전 인코더 (카메라 2대)", vision, ORANGE),
        ("언어 모델 (prefix 1회)", lm, AQUA),
        (f"action expert (denoise {d['num_steps']}회)", denoise, BLUE),
        ("기타", total - vision - lm - denoise, NEUTRAL),
    ]

    width, height, gap = 900, 150, 2  # layout units; 100 units = 1 inch
    fig, ax = plt.subplots(figsize=(width / 100, height / 100), dpi=200)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=1, bottom=0)

    ax.text(
        0,
        132,
        f"행동 chunk 1회 추론 {total:.0f}ms 중 {denoise / total:.0%}는 action expert의 반복 계산",
        fontsize=11,
        fontweight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        0,
        112,
        f"{d['model']} · {d['gpu'].replace('NVIDIA GeForce ', '')} · 단계별 평균 지연",
        fontsize=8.5,
        color=MUTED,
        va="center",
    )

    x, y0, bar_h = 0.0, 62, 28
    legend_x = 0.0
    for name, ms, color in parts:
        w = ms / total * width
        ax.add_patch(
            FancyBboxPatch(
                (x + gap / 2, y0),
                max(w - gap, 0.5),
                bar_h,
                boxstyle="round,pad=0,rounding_size=4",
                linewidth=0,
                facecolor=color,
            )
        )
        label = f"{ms:.0f}ms · {ms / total:.0%}"
        fits = w > 62
        if fits:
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
        # legend entry, in block order; a block too narrow for its label carries it here
        ax.add_patch(
            FancyBboxPatch(
                (legend_x, 30),
                10,
                10,
                boxstyle="round,pad=0,rounding_size=2",
                linewidth=0,
                facecolor=color,
            )
        )
        entry = name if fits else f"{name} {label}"
        t = ax.text(legend_x + 15, 35, entry, fontsize=8.5, color=INK2, va="center")
        fig.canvas.draw()
        bbox = t.get_window_extent().transformed(ax.transData.inverted())
        legend_x = bbox.x1 + 22

    fig.savefig(OUT / "latency_breakdown.png")
    plt.close(fig)


def eval_gap():
    """Offline chunk error is flat over the horizon, yet long open-loop execution fails."""
    off = json.loads(
        (ROOT / "results/diag/offline_chunk_error__lerobot_smolvla_libero.json").read_text()
    )
    ours = json.loads(
        (ROOT / "results/eval/lerobot_smolvla_libero__nact50_partial/summary.json").read_text()
    )["suites"]["libero_spatial"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.15, wspace=0.24)

    # left: offline error by position in the chunk (single series -> no legend)
    err = off["overall"]["motion_err_by_h"]
    a.plot(range(len(err)), err, color=BLUE, linewidth=1.6, solid_capstyle="round")
    a.plot(
        len(err) - 1,
        err[-1],
        "o",
        color=BLUE,
        markersize=6.5,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
    )
    mean = sum(err) / len(err)
    a.text(len(err) + 0.5, err[-1], f"평균 {mean:.2f}", fontsize=8.5, color=INK, va="center")
    a.set_xlim(-1, 59)
    a.set_ylim(0, 0.3)
    a.set_xticks([0, 10, 20, 30, 40, 49])
    a.set_yticks([0, 0.1, 0.2, 0.3])
    a.set_xlabel("chunk 안의 위치 (스텝)", fontsize=8.5, color=INK2)
    a.set_ylabel("예측 오차 (행동 표준편차 단위)", fontsize=8.5, color=INK2)
    a.set_title(
        "오프라인: 예측은 chunk 끝까지 정확하다",
        fontsize=10.5,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=22,
    )
    a.text(
        0,
        1.04,
        f"학습 데이터 관측 {off['overall']['n']}개, 예측한 50스텝과 데모 행동의 차이",
        transform=a.transAxes,
        fontsize=8,
        color=MUTED,
    )
    style_axes(a)

    # right: closed-loop success vs. how many steps of a chunk are executed before re-observing
    xs, ys = list(PAPER_EXEC_STEPS), list(PAPER_EXEC_STEPS.values())
    b.plot(
        xs,
        ys,
        "-o",
        color=BLUE,
        linewidth=1.6,
        markersize=6.5,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
        label="논문 보고치 (Table 13, 논문의 체크포인트)",
    )
    lo, hi = (100 * v for v in ours["ci95"])
    rate = 100 * ours["rate"]
    b.plot([50, 50], [lo, hi], color=ORANGE, linewidth=1.6, solid_capstyle="round")
    b.plot(
        50,
        rate,
        "o",
        color=ORANGE,
        markersize=6.5,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
        label=f"이 레포 측정 (공개 체크포인트, n={ours['n']}, 95% CI)",
    )
    b.text(1, ys[0] + 5, f"{ys[0]}%", fontsize=8.5, color=INK, ha="center")
    b.text(52, ys[-1], f"{ys[-1]}%", fontsize=8.5, color=INK, va="center")
    b.text(52, rate, f"{rate:.0f}%", fontsize=8.5, color=INK, va="center")
    b.set_xlim(-2, 58)
    b.set_ylim(0, 100)
    b.set_xticks(xs)
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_xlabel("재관측 없이 실행하는 스텝 수 (n_action_steps)", fontsize=8.5, color=INK2)
    b.set_ylabel("LIBERO-Spatial 성공률 (%)", fontsize=8.5, color=INK2)
    b.set_title(
        "closed-loop: 길게 실행할수록 실패한다",
        fontsize=10.5,
        fontweight="bold",
        color=INK,
        loc="left",
        pad=22,
    )
    b.text(
        0,
        1.04,
        "같은 chunk를 몇 스텝 실행하고 다시 관측하느냐에 따른 성공률",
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
