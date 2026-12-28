"""Скалярные регуляторы по (2.21)–(2.22), (3.1)–(3.5) с масками § 3.3."""
from fractions import Fraction
import math

import numpy as np

from baselines import kinetic_length
from geometry import prepare, reset_invalid


def dual_means(color, fast, raw, slow_den, fast_den):
    """Два средних до выбора H по § 5.2. Первое используется только в этом шаге."""
    if not 1 <= fast_den < slow_den:
        raise ValueError("Требуется 0 < alpha_s < alpha_f <= 1")
    slow = color + (raw - color)/slow_den
    return slow, fast + (raw - fast)/fast_den


def statistics(geo, raw, old, size):
    """Каждый сосед использует собственные перенесённые моменты и H."""
    h = old["H"]
    mean, _ = geo.mean(raw, size)
    second, _ = geo.mean(raw*raw, size)
    local = np.where(h < 4, second - mean*mean, old["mu2"] - old["mu1"]**2)
    np.maximum(local, 0., out=local)
    d, count = geo.mean(raw - old["C"], size, residual=True)
    avg, _ = geo.mean(local, size, residual=True)
    variance, _ = geo.mean(local * (1 + 1/h), size, residual=True)
    # Среднее уже содержит один множитель 1/K. Для суммы с a_i² нужен второй.
    np.divide(variance, count, out=variance, where=count > 0)
    return local, d, avg, variance, count


def step(geo, raw, previous, row, defaults, *, diagnostics=None):
    """Интерфейс baselines.step. Передайте пустой словарь для промежуточных полей.

    valid — двумерная маска обновления. Вне неё решение регулятора не применяется,
    eta обнуляется, вес текущего отсчёта равен единице.
    """
    method = row["method"]
    if method not in ("f3", "constant", "neither", "only_threshold", "dual"):
        raise ValueError(f"Неизвестный регулятор {method}")
    p = {**defaults, **row["params"]}
    raw = geo.field(raw)
    old, valid = prepare(geo, method, raw, previous)
    h = old["H"]
    local, d, avg, sd, count = statistics(geo, raw, old, p["window"])
    valid = valid & (count > 0)
    beta, eps = p["beta"], p["epsilon"]
    sm = beta / (2-beta) * sd
    if method == "dual":
        slow, fast = dual_means(old["C"], old["F"], raw, p["slow_den"], p["fast_den"])
        signal, _ = geo.mean(fast - slow, p["window"], residual=True)
        auxiliary = {"F": fast}
    else:
        signal = (1-beta)*old["m"] + beta*d
        auxiliary = {"m": signal}
    zeta = signal*signal / (sm + eps)
    w = 1 / (1 + (zeta/p["z0"])**p["psi"])
    kin = kinetic_length(geo.speed, p)
    cap = np.broadcast_to(kin, raw.shape)
    if method in ("f3", "constant", "dual"):
        cap = kin + w*(p["h_max"] - kin)
    if method in ("f3", "only_threshold", "dual"):
        tau = p["tau_base"] + p["tau_add"]*w
    else:
        tau = np.broadcast_to(float(p["tau"]), raw.shape)

    eta = np.where(valid, np.maximum(d*d - tau*sd, 0.) / (avg + eps), 0.)
    recovery = -math.expm1(-p["lambda_per_s"] * float(Fraction(p["dt_s"])))
    rec = h + np.minimum(1., recovery*np.maximum(cap-h, 0.))
    stat = 1 + (rec-1) / (1 + (rec-1)*eta)
    length = np.maximum(1., np.minimum(cap, stat))
    color = old["C"] + (raw - old["C"])/length
    # Вес моментов определяется H до коррекции, даже при резком сокращении.
    a = np.maximum(1/h, 0.2)
    updated = dict(C=color, H=length, **auxiliary,
                   mu1=old["mu1"] + a*(raw - old["mu1"]),
                   mu2=old["mu2"] + a*(raw*raw - old["mu2"]))
    state = reset_invalid(method, raw, updated, valid)
    if diagnostics is not None:
        diagnostics.update(valid=valid, count=count, s_L=local, D=d, mean_s_L=avg,
                           s_D=sd, s_m=sm, signal=signal, zeta=zeta, w=w, H_kin=kin, H_cap=cap,
                           tau=tau, eta=eta, H_rec=rec, H_stat=stat, alpha_mu=a)
    return state, 1/state["H"]
