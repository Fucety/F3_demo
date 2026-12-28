"""Базовые фильтры. step принимает строку selection.grid и plan["defaults"]."""
import numpy as np

from geometry import prepare


def kinetic_length(speed, params):
    """Формула (2.13), скорость в пикселях за кадр."""
    lo, hi = params["h_min"], params["h_max"]
    v = np.hypot(speed, params["delta_v"]) / params["v_ref"]
    return lo + (hi - lo) / (1 + v ** params["gamma"])


def philippi_weight(geo, raw, history, size=3, floor=0.):
    """(1.1)–(1.2). Суммы разностей относительно одной истории центра."""
    first = np.zeros_like(raw, dtype=float)
    second = np.zeros_like(first)
    count = np.zeros(geo.shape, dtype=np.int16)
    for center, other, mask in geo.neighbors(size):
        dst = (..., *center)
        diff = raw[(..., *other)] - history[dst]
        np.add(first[dst], diff, out=first[dst], where=mask)
        np.add(second[dst], diff*diff, out=second[dst], where=mask)
        count[center] += mask
    # (mean X - h)^2 / Q = (sum diff)^2 / (K sum diff²).
    # При Q=0 выбираем текущий отсчёт. Центр всегда входит в окно.
    alpha = np.ones_like(first)
    np.divide(first*first, count*second, out=alpha, where=second > 0)
    return np.clip(alpha, floor, 1., out=alpha)


def step(geo, raw, previous, row, defaults):
    """Вернуть состояние {"C": ...} и фактический вес R, включая единицу на сбросах."""
    method = row["method"]
    p = {**defaults, **row["params"]}
    raw = geo.field(raw)
    state, valid = prepare(geo, method, raw, previous)
    h = state["C"]
    if method == "kinematic":
        alpha = 1. / kinetic_length(geo.speed, p)
    elif method in ("philippi", "philippi_floor"):
        floor = 1. / p["floor_den"] if method == "philippi_floor" else 0.
        alpha = philippi_weight(geo, raw, h, p["window"], floor)
    else:
        raise ValueError(f"Неизвестный базовый фильтр {method}")
    alpha = np.broadcast_to(np.where(valid, alpha, 1.), raw.shape)
    return {"C": (1. - alpha)*h + alpha*raw}, alpha
