"""Environment check: GPU / PyTorch / LeRobot / LIBERO / MuJoCo rendering.

uv run python scripts/check_env.py
"""

import importlib.metadata as md
import platform
import sys
import traceback

results: list[tuple[str, bool, str]] = []


def check(name):
    def wrap(fn):
        try:
            detail = fn() or ""
            results.append((name, True, detail))
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            results.append((name, False, f"{type(e).__name__}: {e}"))
            traceback.print_exc()
        return fn

    return wrap


@check("python")
def _():
    return f"{sys.version.split()[0]} on {platform.system()} {platform.release()}"


@check("ASCII install path")
def _():
    # MuJoCo cannot open mesh files under non-ASCII paths on Windows (e.g. a Korean folder name).
    if platform.system() == "Windows" and not sys.prefix.isascii():
        raise RuntimeError(f"venv path has non-ASCII characters: {sys.prefix}")
    return sys.prefix


@check("torch + CUDA")
def _():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"torch {torch.__version__}: CUDA not available")
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"sm_{major}{minor}"
    if arch not in torch.cuda.get_arch_list():
        raise RuntimeError(f"{arch} not in this torch build {torch.cuda.get_arch_list()}")
    # Actually launch a kernel: an arch mismatch only shows up here.
    x = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16)
    (x @ x).sum().item()
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    return (
        f"torch {torch.__version__}, {torch.cuda.get_device_name(0)} ({arch}, {total:.1f} GB), "
        f"bf16 matmul ok"
    )


@check("lerobot + smolvla")
def _():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: F401

    return f"lerobot {md.version('lerobot')}, transformers {md.version('transformers')}"


@check("libero")
def _():
    sys.path.insert(0, "src")
    from vla_lite.libero_utils import prepare_libero

    cfg = prepare_libero()
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv  # noqa: F401 - pulls in robosuite

    suites = benchmark.get_benchmark_dict()
    names = [
        n for n in ("libero_spatial", "libero_object", "libero_goal", "libero_10") if n in suites
    ]
    n_tasks = {n: suites[n]().n_tasks for n in names}
    return f"config {cfg}, suites {n_tasks}"


@check("mujoco offscreen render")
def _():
    import mujoco
    import numpy as np

    xml = "<mujoco><worldbody><light pos='0 0 3'/><geom type='sphere' size='.1' rgba='1 0 0 1'/></worldbody></mujoco>"
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, 64, 64) as r:
        r.update_scene(data)
        img = r.render()
    if not np.any(img):
        raise RuntimeError("rendered image is all black")
    return f"mujoco {mujoco.__version__}, rendered {img.shape}"


print("\n=== environment check ===")
for name, ok, detail in results:
    print(f"[{'OK' if ok else 'FAIL'}] {name}: {detail}")

failures = " ".join(detail for _, ok, detail in results if not ok)
if "non-ASCII" in failures:
    print(
        "\n[hint] Clone the repo into a path with only English letters (e.g. C:\\dev\\vla-lite),"
        "\n       or keep the venv elsewhere: set UV_PROJECT_ENVIRONMENT=C:\\venvs\\vla-lite."
    )
if "4551" in failures or "torchvision::nms" in failures:
    print(
        "\n[hint] Windows Smart App Control is blocking unsigned DLLs (mujoco.dll, torchvision)."
        "\n       Turn it off in Windows Security > App & browser control, or use WSL2."
        "\n       See docs/SETUP.md."
    )
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
