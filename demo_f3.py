"""Автономная демонстрация скалярного регулятора F3 на записанных входах.

Вычислительное ядро (core/regulator.py, core/baselines.py, core/geometry.py)
не зависит от графических движков, run.py, C++/OpenMP и DLL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any

import numpy as np

# Используем неизменённые модули ядра из локального подкаталога core/.
HERE = pathlib.Path(__file__).resolve().parent
CORE_DIR = HERE / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from geometry import Geometry  # noqa: E402
from regulator import step as f3_step  # noqa: E402


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_frame_slice(spec: str | None, total_frames: int) -> range:
    if spec is None or spec.lower() == "all":
        return range(total_frames)
    parts = spec.split(":")
    if len(parts) not in (2, 3):
        raise ValueError(f"Неверный диапазон кадров {spec!r}; ожидается start:end или all")
    start = int(parts[0]) if parts[0] else 0
    stop = int(parts[1]) if parts[1] else total_frames
    step_sz = int(parts[2]) if len(parts) == 3 and parts[2] else 1
    if step_sz != 1:
        raise ValueError("Демонстрация переноса истории требует шага по кадрам 1")
    if not (0 <= start < stop <= total_frames):
        raise ValueError(f"Диапазон {start}:{stop} вне [0, {total_frames}]")
    return range(start, stop)


def load_sequence(
    npz_path: pathlib.Path,
    stream: int = 0,
    frames_spec: str | None = None,
) -> dict[str, Any]:
    """Адаптер чтения .npz входа в формат, независимый от движка."""
    with np.load(npz_path) as data:
        required = ("raw", "flow", "surface")
        for key in required:
            if key not in data.files:
                raise ValueError(f"Во входном файле отсутствует обязательный массив {key!r}")
        raw_all = data["raw"]
        if raw_all.ndim == 4:
            if not (0 <= stream < raw_all.shape[0]):
                raise ValueError(f"Индекс потока {stream} вне [0, {raw_all.shape[0] - 1}]")
            raw_seq = raw_all[stream]
            stream_count = int(raw_all.shape[0])
        elif raw_all.ndim == 3:
            if stream != 0:
                raise ValueError("Однопоточный вход поддерживает только --stream 0")
            raw_seq = raw_all
            stream_count = 1
        else:
            raise ValueError(f"Ожидается raw формы (T,H,W) или (S,T,H,W), получено {raw_all.shape}")

        flow_all = data["flow"]
        surface_all = data["surface"]
        valid_all = data["valid"] if "valid" in data.files else None
        total_frames, height, width = raw_seq.shape
        if flow_all.shape != (total_frames, height, width, 2):
            raise ValueError(f"Неверная форма flow: {flow_all.shape}")
        if surface_all.shape != (total_frames, height, width):
            raise ValueError(f"Неверная форма surface: {surface_all.shape}")
        if valid_all is not None and valid_all.shape != (total_frames, height, width):
            raise ValueError(f"Неверная форма valid: {valid_all.shape}")

        frame_range = parse_frame_slice(frames_spec, total_frames)
        idx = list(frame_range)
        return {
            "raw": np.asarray(raw_seq[idx], dtype=np.float32),
            "flow": np.asarray(flow_all[idx], dtype=np.float32),
            "surface": np.asarray(surface_all[idx]),
            "valid": np.asarray(valid_all[idx], dtype=bool) if valid_all is not None else None,
            "frame_indices": np.asarray(idx, dtype=np.int32),
            "stream_count": stream_count,
            "keys": list(data.files),
        }


def build_geometry(
    flow_2d: np.ndarray,
    sid_2d: np.ndarray,
    old_sid_2d: np.ndarray,
    *,
    first: bool,
    valid_in: np.ndarray | None = None,
) -> Geometry:
    """Преобразование 2D полей flow/surface в одноосевой контракт core.geometry.Geometry."""
    h, w = sid_2d.shape
    if flow_2d.shape != (h, w, 2):
        raise ValueError(f"Ожидается flow формы ({h}, {w}, 2), получено {flow_2d.shape}")
    if not np.isfinite(flow_2d).all():
        raise ValueError("Входной flow содержит неконечные значения")

    # Проверяем, является ли поле одноосевым профилем вдоль X (axis=1) или Y (axis=0).
    x_ok = (
        np.all(flow_2d[:, :, 1] == 0)
        and np.all(flow_2d[:, :, 0] == flow_2d[:1, :, 0])
        and np.all(sid_2d == sid_2d[:1, :])
        and np.all(old_sid_2d == old_sid_2d[:1, :])
    )
    y_ok = (
        np.all(flow_2d[:, :, 0] == 0)
        and np.all(flow_2d[:, :, 1] == flow_2d[:, :1, 1])
        and np.all(sid_2d == sid_2d[:, :1])
        and np.all(old_sid_2d == old_sid_2d[:, :1])
    )
    if x_ok:
        geo = Geometry((h, w), 1, sid_2d[0], old_sid_2d[0], flow_2d[0, :, 0], first=first)
    elif y_ok:
        geo = Geometry((h, w), 0, sid_2d[:, 0], old_sid_2d[:, 0], flow_2d[:, 0, 1], first=first)
    else:
        raise ValueError(
            "Входной flow/surface не сводится к одноосевому профилю core.geometry.Geometry "
            "(требуется постоянство вдоль ортогональной оси и нулевая ортогональная компонента)"
        )

    if valid_in is not None and not np.array_equal(geo.valid, valid_in):
        raise ValueError("Маска valid во входе не совпадает с маской переноса Geometry.valid")
    return geo


def run_f3_sequence(seq: dict[str, Any], cfg: dict[str, Any]) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    """Последовательный запуск F3 с переносом состояния между кадрами."""
    raw_seq = seq["raw"]
    flow_seq = seq["flow"]
    sid_seq = seq["surface"]
    valid_seq = seq["valid"]
    frame_indices = seq["frame_indices"]

    row = {"method": cfg["method"], "params": cfg.get("params", {})}
    defaults = cfg["defaults"]
    t_len, h, w = raw_seq.shape

    out_keys = ("C", "H", "alpha", "H_cap", "tau", "w", "eta", "H_kin", "H_rec", "H_stat", "signal", "zeta")
    outputs: dict[str, np.ndarray] = {k: np.empty((t_len, h, w), dtype=np.float64) for k in out_keys}
    outputs["valid"] = np.empty((t_len, h, w), dtype=bool)
    outputs["count"] = np.empty((t_len, h, w), dtype=np.int16)
    outputs["raw"] = raw_seq.astype(np.float64, copy=True)
    outputs["frame_indices"] = frame_indices.copy()

    previous: dict[str, np.ndarray] | None = None
    per_frame: list[dict[str, Any]] = []

    for i in range(t_len):
        raw_t = raw_seq[i]
        sid_t = sid_seq[i]
        old_sid_t = sid_seq[i - 1] if i > 0 else sid_t
        valid_in = valid_seq[i] if valid_seq is not None else None
        geo = build_geometry(
            flow_seq[i],
            sid_t,
            old_sid_t,
            first=(i == 0),
            valid_in=valid_in,
        )

        # Снимок предыдущего состояния для проверки неизменности входов.
        prev_snapshot = {k: v.copy() for k, v in previous.items()} if previous is not None else None
        diag: dict[str, Any] = {}
        state, alpha = f3_step(geo, raw_t, previous, row, defaults, diagnostics=diag)

        # Контрактные проверки после каждого кадра.
        if prev_snapshot is not None and previous is not None:
            for k in previous:
                if not np.array_equal(previous[k], prev_snapshot[k]):
                    raise AssertionError(f"Поле previous[{k!r}] было изменено на кадре {frame_indices[i]}")
                if np.shares_memory(state[k], previous[k]):
                    raise AssertionError(f"state[{k!r}] делит память с previous[{k!r}]")

        v = np.asarray(diag["valid"], dtype=bool)
        if v.shape != (h, w):
            raise AssertionError(f"Неверная форма valid: {v.shape}")
        for name, arr in (
            ("C", state["C"]),
            ("H", state["H"]),
            ("alpha", alpha),
            ("H_cap", diag["H_cap"]),
            ("tau", diag["tau"]),
            ("w", diag["w"]),
            ("eta", diag["eta"]),
        ):
            if arr.shape != (h, w):
                raise AssertionError(f"Неверная форма {name}: {arr.shape}")
            if not np.isfinite(arr).all():
                raise AssertionError(f"Неконечные значения в {name} на кадре {frame_indices[i]}")

        # Проверка границ F3 и сброса на невалидных пикселях.
        if not np.all((state["H"] >= 1.0) & (state["H"] <= defaults["h_max"] + 1e-12)):
            raise AssertionError(f"Выход H за [1, {defaults['h_max']}] на кадре {frame_indices[i]}")
        if not np.all((alpha > 0.0) & (alpha <= 1.0)):
            raise AssertionError(f"Выход alpha за (0, 1] на кадре {frame_indices[i]}")
        if v.any():
            if not np.all(state["H"][v] <= diag["H_cap"][v] + 1e-12):
                raise AssertionError(f"H > H_cap на валидных пикселях на кадре {frame_indices[i]}")
        inv = ~v
        if inv.any():
            raw_f64 = raw_t.astype(np.float64)
            if not np.array_equal(state["H"][inv], np.ones(inv.sum(), dtype=np.float64)):
                raise AssertionError("На невалидных пикселях H != 1")
            if not np.array_equal(state["C"][inv], raw_f64[inv]):
                raise AssertionError("На невалидных пикселях C != raw")
            if not np.array_equal(alpha[inv], np.ones(inv.sum(), dtype=np.float64)):
                raise AssertionError("На невалидных пикселях alpha != 1")
            if not np.array_equal(diag["eta"][inv], np.zeros(inv.sum(), dtype=np.float64)):
                raise AssertionError("На невалидных пикселях eta != 0")

        outputs["C"][i] = state["C"]
        outputs["H"][i] = state["H"]
        outputs["alpha"][i] = alpha
        outputs["H_cap"][i] = diag["H_cap"]
        outputs["tau"][i] = diag["tau"]
        outputs["w"][i] = diag["w"]
        outputs["eta"][i] = diag["eta"]
        outputs["H_kin"][i] = np.broadcast_to(diag["H_kin"], (h, w))
        outputs["H_rec"][i] = diag["H_rec"]
        outputs["H_stat"][i] = diag["H_stat"]
        outputs["signal"][i] = diag["signal"]
        outputs["zeta"][i] = diag["zeta"]
        outputs["valid"][i] = v
        outputs["count"][i] = diag["count"]

        stats: dict[str, Any] = {
            "frame": int(frame_indices[i]),
            "valid_pixels": int(v.sum()),
            "total_pixels": int(v.size),
            "reset_pixels": int(inv.sum()),
            "raw_mean": float(raw_t.astype(np.float64).mean()),
            "raw_max": float(raw_t.astype(np.float64).max()),
            "C_mean": float(state["C"].mean()),
            "C_max": float(state["C"].max()),
            "H_min_all": float(state["H"].min()),
            "H_max_all": float(state["H"].max()),
        }
        if v.any():
            hv = state["H"][v]
            hcv = diag["H_cap"][v]
            tv = diag["tau"][v]
            wv = diag["w"][v]
            av = alpha[v]
            ev = diag["eta"][v]
            stats.update(
                H_valid_min=float(hv.min()),
                H_valid_q05=float(np.quantile(hv, 0.05)),
                H_valid_median=float(np.median(hv)),
                H_valid_q95=float(np.quantile(hv, 0.95)),
                H_valid_max=float(hv.max()),
                H_cap_valid_min=float(hcv.min()),
                H_cap_valid_q05=float(np.quantile(hcv, 0.05)),
                H_cap_valid_median=float(np.median(hcv)),
                H_cap_valid_q95=float(np.quantile(hcv, 0.95)),
                H_cap_valid_max=float(hcv.max()),
                tau_valid_min=float(tv.min()),
                tau_valid_q05=float(np.quantile(tv, 0.05)),
                tau_valid_median=float(np.median(tv)),
                tau_valid_q95=float(np.quantile(tv, 0.95)),
                tau_valid_max=float(tv.max()),
                w_valid_min=float(wv.min()),
                w_valid_median=float(np.median(wv)),
                w_valid_max=float(wv.max()),
                alpha_valid_median=float(np.median(av)),
                alpha_valid_min=float(av.min()),
                alpha_valid_max=float(av.max()),
                eta_pos_fraction=float((ev > 0).mean()),
                eta_pos_pixels=int((ev > 0).sum()),
                history_used_fraction=float((hv > 1.0).mean()),
            )
        else:
            stats.update(
                H_valid_min=None,
                H_valid_q05=None,
                H_valid_median=None,
                H_valid_q95=None,
                H_valid_max=None,
                H_cap_valid_min=None,
                H_cap_valid_q05=None,
                H_cap_valid_median=None,
                H_cap_valid_q95=None,
                H_cap_valid_max=None,
                tau_valid_min=None,
                tau_valid_q05=None,
                tau_valid_median=None,
                tau_valid_q95=None,
                tau_valid_max=None,
                w_valid_min=None,
                w_valid_median=None,
                w_valid_max=None,
                alpha_valid_median=None,
                alpha_valid_min=None,
                alpha_valid_max=None,
                eta_pos_fraction=0.0,
                eta_pos_pixels=0,
                history_used_fraction=0.0,
            )
        per_frame.append(stats)
        previous = state

    return outputs, per_frame


def render_figures(
    outputs: dict[str, np.ndarray],
    per_frame: list[dict[str, Any]],
    cfg: dict[str, Any],
    out_dir: pathlib.Path,
    display_idx: int,
    input_label: str,
) -> list[str]:
    """Создание сопоставимых иллюстраций с общей шкалой и легендами параметров."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "savefig.facecolor": "white",
        }
    )
    png_opts = {"dpi": 150, "pil_kwargs": {"compress_level": 9}, "metadata": {"Software": "F3_demo"}}

    p = {**cfg["defaults"], **cfg.get("params", {})}
    frame_no = int(outputs["frame_indices"][display_idx])
    raw_im = outputs["raw"][display_idx]
    c_im = outputs["C"][display_idx]
    h_im = outputs["H"][display_idx]
    hcap_im = outputs["H_cap"][display_idx]
    tau_im = outputs["tau"][display_idx]
    w_im = outputs["w"][display_idx]
    eta_im = outputs["eta"][display_idx]
    valid_im = outputs["valid"][display_idx]

    param_line = (
        f"F3: ψ={p['psi']}, z₀={p['z0']}, H_min={p['h_min']}, H_max={p['h_max']}, "
        f"τ_base={p['tau_base']}, τ_add={p['tau_add']}, β={p['beta']}, окно={p['window']}×{p['window']}, "
        f"λ={p['lambda_per_s']}/с, Δt={p['dt_s']} с"
    )
    saved: list[str] = []

    # 1. Вход, выход (общая шкала) и карта H.
    vmax = float(max(raw_im.max(), c_im.max(), 1e-6))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.85), constrained_layout=True)

    im0 = axes[0].imshow(raw_im, cmap="inferno", vmin=0.0, vmax=vmax, origin="upper", interpolation="nearest")
    axes[0].set_title(f"Исходное освещение raw (t={frame_no}, 1 SPP)")
    axes[0].set_xlabel("x, пиксели")
    axes[0].set_ylabel("y, пиксели")

    axes[1].imshow(c_im, cmap="inferno", vmin=0.0, vmax=vmax, origin="upper", interpolation="nearest")
    axes[1].set_title(f"Результат фильтрации F3: C (t={frame_no})")
    axes[1].set_xlabel("x, пиксели")
    axes[1].set_yticks([])

    cb_lum = fig.colorbar(im0, ax=axes[:2], fraction=0.032, pad=0.02, shrink=0.92)
    cb_lum.set_label("Линейная яркость (общая шкала, усл. ед.)")

    im2 = axes[2].imshow(h_im, cmap="viridis", vmin=1.0, vmax=float(max(h_im.max(), 2.0)), origin="upper", interpolation="nearest")
    axes[2].set_title(f"Длина истории H (t={frame_no}, правый край H=1)")
    axes[2].set_xlabel("x, пиксели")
    axes[2].set_yticks([])
    cb_h = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.03, shrink=0.92)
    cb_h.set_label("H (кадров); сброс при valid=False → H=1")

    fig.suptitle(f"{input_label} · кадр t={frame_no} · {param_line}", fontsize=9.5, fontweight="bold")
    p1 = out_dir / "f3_demo_comparison.png"
    fig.savefig(p1, **png_opts)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Автоматически изменяемые параметры на отображаемом кадре.
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.2), constrained_layout=True)

    im_hc = axes[0, 0].imshow(
        np.where(valid_im, hcap_im, np.nan), cmap="plasma", vmin=float(p["h_min"]), vmax=float(p["h_max"]), origin="upper", interpolation="nearest"
    )
    axes[0, 0].set_facecolor("#d9d9d9")
    axes[0, 0].set_title(f"Верхняя граница H_cap (t={frame_no})")
    axes[0, 0].set_ylabel("y, пиксели")
    cb_hc = fig.colorbar(im_hc, ax=axes[0, 0], fraction=0.046, pad=0.03)
    cb_hc.set_label("H_cap (кадров); серый = valid=False")

    im_tau = axes[0, 1].imshow(
        np.where(valid_im, tau_im, np.nan),
        cmap="magma",
        vmin=float(p["tau_base"]),
        vmax=float(p["tau_base"] + p["tau_add"]),
        origin="upper",
        interpolation="nearest",
    )
    axes[0, 1].set_facecolor("#d9d9d9")
    axes[0, 1].set_title(f"Порог сброса τ (t={frame_no})")
    cb_tau = fig.colorbar(im_tau, ax=axes[0, 1], fraction=0.046, pad=0.03)
    cb_tau.set_label("τ (безразмерный); серый = valid=False")

    im_w = axes[1, 0].imshow(
        np.where(valid_im, w_im, np.nan), cmap="cividis", vmin=0.0, vmax=1.0, origin="upper", interpolation="nearest"
    )
    axes[1, 0].set_facecolor("#d9d9d9")
    axes[1, 0].set_title(f"Коэффициент доверия истории w (t={frame_no})")
    axes[1, 0].set_xlabel("x, пиксели")
    axes[1, 0].set_ylabel("y, пиксели")
    cb_w = fig.colorbar(im_w, ax=axes[1, 0], fraction=0.046, pad=0.03)
    cb_w.set_label("w ∈ [0, 1]; серый = valid=False")

    # Дискретная маска: 0 = невалидный пиксель (сброс), 1 = валидный (η = 0), 2 = валидный (η > 0).
    mask_code = np.zeros_like(valid_im, dtype=np.uint8)
    mask_code[valid_im & (eta_im == 0.0)] = 1
    mask_code[valid_im & (eta_im > 0.0)] = 2
    cmap_mask = ListedColormap(["#d62728", "#2b5c8f", "#f0a500"])
    axes[1, 1].imshow(mask_code, cmap=cmap_mask, vmin=0, vmax=2, origin="upper", interpolation="nearest")
    axes[1, 1].set_title(f"Маска переноса valid и срабатывание сброса η > 0 (t={frame_no})")
    axes[1, 1].set_xlabel("x, пиксели")
    legend_items = [
        Patch(facecolor="#d62728", label=f"valid=False, сброс ({int((~valid_im).sum())} пикс.)"),
        Patch(facecolor="#2b5c8f", label=f"valid=True, η=0 ({int((valid_im & (eta_im == 0)).sum())} пикс.)"),
        Patch(facecolor="#f0a500", label=f"valid=True, η>0 ({int((valid_im & (eta_im > 0)).sum())} пикс.)"),
    ]
    axes[1, 1].legend(handles=legend_items, loc="lower left", fontsize=7.5, framealpha=0.92)

    fig.suptitle(f"Автоматическое изменение параметров F3 · {input_label} · кадр t={frame_no}\n{param_line}", fontsize=9.5, fontweight="bold")
    p2 = out_dir / "f3_demo_params.png"
    fig.savefig(p2, **png_opts)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Динамика параметров по кадрам (только валидные пиксели, для t=0 — сброс).
    t_vals = np.array([row["frame"] for row in per_frame], dtype=np.int32)
    valid_mask = np.array([row["valid_pixels"] > 0 for row in per_frame], dtype=bool)
    tv = t_vals[valid_mask]

    def series(key: str) -> np.ndarray:
        return np.array([row[key] for row, ok in zip(per_frame, valid_mask) if ok], dtype=np.float64)

    fig, axes = plt.subplots(3, 1, figsize=(9.6, 6.8), sharex=True, constrained_layout=True)

    if len(tv) > 0:
        axes[0].fill_between(tv, series("H_cap_valid_q05"), series("H_cap_valid_q95"), color="#9b59b6", alpha=0.2, label="H_cap (5–95%)")
        axes[0].plot(tv, series("H_cap_valid_median"), color="#8e44ad", lw=1.8, linestyle="--", label="H_cap (медиана)")
        axes[0].fill_between(tv, series("H_valid_q05"), series("H_valid_q95"), color="#1f77b4", alpha=0.25, label="H (5–95%)")
        axes[0].plot(tv, series("H_valid_median"), color="#1f77b4", lw=2.0, marker="o", ms=3, label="H (медиана)")
    axes[0].axhline(1.0, color="#7f8c8d", lw=0.8, linestyle=":")
    axes[0].set_ylim(0.0, 76.0)
    axes[0].set_ylabel("Длина истории, кадров")
    axes[0].set_title("Динамика H и верхней границы H_cap на валидных пикселях")
    axes[0].legend(loc="upper center", ncol=4, fontsize=8, framealpha=0.95)
    axes[0].grid(True, alpha=0.25)

    if len(tv) > 0:
        axes[1].fill_between(tv, series("tau_valid_q05"), series("tau_valid_q95"), color="#e67e22", alpha=0.22, label="τ (5–95%)")
        axes[1].plot(tv, series("tau_valid_median"), color="#d35400", lw=2.0, marker="s", ms=3, label="τ (медиана)")
        ax_w = axes[1].twinx()
        ax_w.plot(tv, series("w_valid_median"), color="#16a085", lw=1.6, linestyle="-.", marker="^", ms=3, label="w (медиана)")
        ax_w.set_ylabel("Доверие w ∈ [0, 1]", color="#16a085")
        ax_w.set_ylim(-0.05, 1.25)
        ax_w.tick_params(axis="y", labelcolor="#16a085")
        lines1, labels1 = axes[1].get_legend_handles_labels()
        lines2, labels2 = ax_w.get_legend_handles_labels()
        axes[1].legend(lines1 + lines2, labels1 + labels2, loc="upper center", ncol=3, fontsize=8, framealpha=0.95)
    axes[1].set_ylim(10.5, 17.5)
    axes[1].set_ylabel("Порог сброса τ")
    axes[1].set_title("Автоматическое изменение порога τ и доверия w")
    axes[1].grid(True, alpha=0.25)

    if len(tv) > 0:
        axes[2].plot(tv, series("alpha_valid_median"), color="#2c3e50", lw=2.0, marker="o", ms=3, label="α = 1/H (медиана)")
        ax_e = axes[2].twinx()
        ax_e.bar(tv, series("eta_pos_fraction") * 100.0, width=0.55, color="#f0a500", alpha=0.45, label="Доля пикселей с η > 0, %")
        ax_e.set_ylabel("Доля η > 0, %", color="#b07500")
        ax_e.tick_params(axis="y", labelcolor="#b07500")
        lines1, labels1 = axes[2].get_legend_handles_labels()
        lines2, labels2 = ax_e.get_legend_handles_labels()
        axes[2].legend(lines1 + lines2, labels1 + labels2, loc="upper right", ncol=2, fontsize=8)
    axes[2].set_xlabel("Номер кадра t (на t=0 перенос отсутствует, выполняется полный сброс H=1)")
    axes[2].set_ylabel("Вес текущего кадра α = 1/H")
    axes[2].set_title("Вес текущего отсчёта α и доля пикселей со сработавшим подавлением истории (η > 0)")
    axes[2].set_xticks(t_vals[:: max(1, len(t_vals) // 12)])
    axes[2].grid(True, alpha=0.25)

    fig.suptitle(f"Последовательный запуск F3 с переносом истории · {input_label}\n{param_line}", fontsize=9.5, fontweight="bold")
    p3 = out_dir / "f3_demo_timeline.png"
    fig.savefig(p3, **png_opts)
    plt.close(fig)
    saved.append(p3.name)
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Автономная демонстрация алгоритма F3 на записанных входах.")
    parser.add_argument("--input", type=pathlib.Path, default=HERE / "data" / "ceiling01_s0_f0_f23.npz")
    parser.add_argument("--params", type=pathlib.Path, default=CORE_DIR / "f3_params.json")
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "outputs")
    parser.add_argument("--stream", type=int, default=0, help="Индекс потока при 4D raw (S, T, H, W).")
    parser.add_argument("--frames", type=str, default="all", help="Диапазон кадров start:end или all.")
    parser.add_argument("--display-frame", type=int, default=-1, help="Индекс кадра в обработанной последовательности (-1 = последний).")
    parser.add_argument("--no-plots", action="store_true", help="Не сохранять PNG-изображения.")
    args = parser.parse_args(argv)

    input_path = args.input.resolve()
    params_path = args.params.resolve()
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(params_path.read_text(encoding="utf-8"))
    seq = load_sequence(input_path, stream=args.stream, frames_spec=args.frames)
    outputs, per_frame = run_f3_sequence(seq, cfg)

    t_len, h, w = outputs["raw"].shape
    display_idx = args.display_frame if args.display_frame >= 0 else t_len + args.display_frame
    if not (0 <= display_idx < t_len):
        raise ValueError(f"--display-frame {args.display_frame} вне диапазона [0, {t_len - 1}]")

    # Проверяем, что история реально используется и параметры автоматически меняются.
    post_first = per_frame[1:]
    history_used_any = any((r["history_used_fraction"] or 0.0) > 0.0 for r in post_first)
    params_varied_spatial = any(
        r["valid_pixels"] > 0
        and (
            (r["H_cap_valid_max"] - r["H_cap_valid_min"]) > 1e-6
            or (r["tau_valid_max"] - r["tau_valid_min"]) > 1e-6
        )
        for r in post_first
    )
    if t_len > 1 and not history_used_any:
        raise AssertionError("История не использовалась ни на одном валидном пикселе после кадра 0")

    npz_out = out_dir / "f3_outputs.npz"
    np.savez_compressed(npz_out, **outputs)

    input_label = f"{input_path.name} (поток {args.stream}, {h}×{w}, кадры {int(outputs['frame_indices'][0])}–{int(outputs['frame_indices'][-1])})"
    plots: list[str] = []
    if not args.no_plots:
        plots = render_figures(outputs, per_frame, cfg, out_dir, display_idx, input_label)

    # Относительные имена/хеши вместо абсолютных путей для воспроизводимости из чистой копии.
    import matplotlib

    summary = {
        "demo": "F3_demo (С3-1)",
        "engine_independent_core": True,
        "core_files_sha256": {
            fn: sha256_file(CORE_DIR / fn) for fn in ("regulator.py", "baselines.py", "geometry.py")
        },
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "input": {
            "file": input_path.name,
            "sha256": sha256_file(input_path),
            "keys": seq["keys"],
            "stream_index": int(args.stream),
            "stream_count": int(seq["stream_count"]),
            "resolution_hw": [int(h), int(w)],
            "frame_indices": [int(outputs["frame_indices"][0]), int(outputs["frame_indices"][-1])],
            "frame_count": int(t_len),
        },
        "f3_config": {
            "method": cfg["method"],
            "params": cfg.get("params", {}),
            "defaults": cfg["defaults"],
        },
        "checks": {
            "all_outputs_finite": True,
            "shapes_match": True,
            "previous_immutable_and_no_shared_memory": True,
            "invalid_pixels_reset_to_raw_and_H1": True,
            "history_used_after_first_frame": bool(history_used_any),
            "parameters_varied_automatically": bool(params_varied_spatial),
        },
        "display_frame": per_frame[display_idx],
        "outputs": {
            "arrays": npz_out.name,
            "arrays_sha256": sha256_file(npz_out),
            "plots": plots,
        },
        "per_frame": per_frame,
        "limitations": [
            "Демонстрация подтверждает только работу реализации на записанном 1 SPP входе плоской сцены ceiling01.",
            "Без перекрытий и дробного движения; вывод об эффективности и преимуществе над аналогами требует отдельного исследования (глава 5 НИР).",
            "Стоимость на GPU и поведение в полноценном игровом движке не измерялись.",
        ],
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    disp = per_frame[display_idx]
    print(f"F3 demo OK: frames {int(outputs['frame_indices'][0])}..{int(outputs['frame_indices'][-1])}, {h}x{w}, stream={args.stream}")
    print(
        f"Display frame t={disp['frame']}: valid={disp['valid_pixels']}/{disp['total_pixels']}, "
        f"raw_mean={disp['raw_mean']:.4f}, C_mean={disp['C_mean']:.4f}, "
        f"H_valid=[{disp['H_valid_min']:.3f}, med={disp['H_valid_median']:.3f}, {disp['H_valid_max']:.3f}], "
        f"H_cap=[{disp['H_cap_valid_min']:.3f}, {disp['H_cap_valid_max']:.3f}], "
        f"tau=[{disp['tau_valid_min']:.3f}, {disp['tau_valid_max']:.3f}], "
        f"eta>0={disp['eta_pos_pixels']} ({disp['eta_pos_fraction']*100:.2f}%)"
    )
    print(f"Saved: {summary_path.name}, {npz_out.name}" + (", " + ", ".join(plots) if plots else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
