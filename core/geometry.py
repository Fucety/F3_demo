"""Перенос для одноосевых сцен stream.py, без зависимости от рендерера.

Поля имеют форму (..., высота, ширина). Ведущие индексы независимы.
На кадр создать Geometry.for_scene один раз. prepare возвращает перенесённые
поля и маску обновления. После вычисления новых полей вызвать reset_invalid
с той же маской. Для постоянной истории достаточно fixed_step.
"""
import numpy as np


class Geometry:
    def __init__(self, shape, axis, sid, old, flow, *, first=False):
        self.shape = tuple(shape)
        if axis not in (0, 1) or len(self.shape) != 2 or min(self.shape) < 1:
            raise ValueError("Ожидаются (высота, ширина) и ось 0 или 1")
        self.axis = axis
        n = self.shape[axis]
        self.sid = np.array(sid, copy=True)
        self.flow = np.array(flow, copy=True)
        old = np.asarray(old)
        if any(a.shape != (n,) for a in (self.sid, old, self.flow)):
            raise ValueError("Размер профиля не совпадает с осью переноса")
        if not np.isfinite(self.flow).all():
            raise ValueError("Неконечное движение")
        src = np.arange(n, dtype=float) + self.flow
        lo = np.floor(src).astype(int)
        a = src - lo
        self.i = lo.clip(0, n-1)
        self.j = (lo+1).clip(0, n-1)
        u = (1-a) * (old[self.i] == self.sid) * (lo >= 0) * (lo < n)
        v = a * (old[self.j] == self.sid) * (lo+1 >= 0) * (lo+1 < n)
        z = u + v
        self.ok = (z > 0) & (src >= 0) & (src <= n-1) & (not first)
        profile = (1, n) if axis else (n, 1)
        self.u, self.v = u.reshape(profile), v.reshape(profile)
        self.divisor = np.where(self.ok, z, 1).reshape(profile)
        self.valid = np.broadcast_to(self.ok.reshape(profile), self.shape)
        self.surface = np.broadcast_to(self.sid.reshape(profile), self.shape)
        self.speed = np.broadcast_to(abs(self.flow).reshape(profile), self.shape)

    @classmethod
    def for_scene(cls, scene, t, shape, p=None, oldp=None):
        """Для sharp передать stream.params для t и t−1. На t=0 достаточно p."""
        axis = scene["axis"]
        n = shape[axis]
        # Тип входит в хеш входов. При целочисленном speed_px стенд
        # отбрасывает дробную часть сдвига панели при присваивании.
        flow = np.full(n, scene["speed_px"] if t else 0.)
        sid = old = np.zeros(n, np.uint8)
        if scene["family"] == "sharp":
            if axis != 1 or p is None or (t and oldp is None):
                raise ValueError("Для sharp нужны ось X и параметры панели")
            w = shape[1]
            x = (np.arange(w, dtype=float) + .5 - w*.5)*4/w
            sid = (abs(x-p[6]) < p[7]).astype(np.uint8)
            old = sid
            if t:
                old = (abs(x-oldp[6]) < oldp[7]).astype(np.uint8)
                flow[sid == 1] = (oldp[6]-p[6])*w/4
        return cls(shape, axis, sid, old, flow, first=t == 0)

    def field(self, values):
        a = np.asarray(values, dtype=np.float64)
        if a.shape[-2:] != self.shape:
            raise ValueError("Размер поля не совпадает с геометрией")
        return a

    def warp(self, values, fallback=0.):
        """Общий P_t. Порядок умножений и деления сохранён для H=16."""
        a = self.field(values)
        axis = self.axis - 2
        hist = np.take(a, self.i, axis)*self.u + np.take(a, self.j, axis)*self.v
        hist /= self.divisor
        return np.where(self.valid, hist, fallback)

    def neighbors(self, size=3, *, residual=False):
        """Возвращает срезы центра, соседа и маску соседа без циклического переноса."""
        if size not in (3, 5, 7):
            raise ValueError("Допустимы окна 3, 5, 7")
        radius = size // 2
        h, w = self.shape
        for dy in range(-radius, radius+1):
            for dx in range(-radius, radius+1):
                if abs(dy) >= h or abs(dx) >= w:
                    continue
                center = (slice(max(0, -dy), min(h, h-dy)),
                          slice(max(0, -dx), min(w, w-dx)))
                other = (slice(max(0, dy), min(h, h+dy)),
                         slice(max(0, dx), min(w, w+dx)))
                mask = self.surface[center] == self.surface[other]
                if residual:
                    mask &= self.valid[other]
                yield center, other, mask

    def mean(self, values, size=3, *, residual=False):
        """Среднее и число соседей. Пустая разность даёт 0 и требует сброса."""
        a = self.field(values)
        total = np.zeros_like(a)
        count = np.zeros(self.shape, dtype=np.int16)
        for center, other, mask in self.neighbors(size, residual=residual):
            count[center] += mask
            dest = total[(..., *center)]
            np.add(dest, a[(..., *other)], out=dest, where=mask)
        np.divide(total, count, out=total, where=count > 0)
        if not residual:
            np.copyto(total, a, where=count == 0)
        return total, count


def fields(method):
    if method in ("fixed", "kinematic", "philippi", "philippi_floor"):
        return ("C",)
    if method in ("f3", "constant", "neither", "only_threshold", "dual"):
        return ("C", "H", "mu1", "mu2", "F" if method == "dual" else "m")
    raise ValueError(f"Неизвестный метод {method}")


def initial(name, raw):
    if name == "H":
        return 1.
    if name == "m":
        return 0.
    if name == "mu2":
        return raw * raw
    return raw


def reset_invalid(method, raw, updated, valid):
    """Зафиксировать сброс после расчёта кандидатов. Входные массивы не изменяются."""
    raw = np.asarray(raw, dtype=float)
    names = fields(method)
    if set(updated) != set(names) or np.shape(valid) != raw.shape[-2:]:
        raise ValueError("Неверные поля состояния или маска")
    if any(np.shape(updated[k]) != raw.shape for k in names):
        raise ValueError("Несовместимые состояния потоков")
    return {k: np.where(valid, updated[k], initial(k, raw)) for k in names}


def prepare(geo, method, raw, previous=None):
    """Возвращает прошлые поля с инициализацией на сбросах и маску обновления.

    Для валидного центра окно разностей всегда содержит хотя бы сам центр.
    Если истории ещё нет, сбрасывается весь кадр даже при старте с t > 0.
    """
    raw = geo.field(raw)
    names = fields(method)
    if previous is None:
        return ({k: np.broadcast_to(initial(k, raw), raw.shape).copy() for k in names},
                np.zeros(geo.shape, dtype=bool))
    if set(previous) != set(names) or any(np.shape(previous[k]) != raw.shape for k in names):
        raise ValueError("Поля или потоки предыдущего кадра не совпадают")
    state = {k: geo.warp(previous[k], initial(k, raw)) for k in names}
    if "H" in state:
        np.maximum(state["H"], 1., out=state["H"])
    return state, geo.valid


def fixed_step(geo, raw, previous=None, H=16):
    """Постоянная история. previous и результат — массивы C."""
    if not np.isfinite(H) or H < 1:
        raise ValueError("Неверная длина истории")
    raw = geo.field(raw)
    if previous is None:
        return raw.copy()
    if np.shape(previous) != raw.shape:
        raise ValueError("Неверная форма истории")
    return np.where(geo.valid, ((H-1)*geo.warp(previous) + raw)/H, raw)
