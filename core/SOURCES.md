# Происхождение модулей вычислительного ядра (`core/`)

Все три Python-модуля скопированы без изменений (побайтно) из `03_Эксперименты/f3_trace/stream/tuning_01/`.
Файлы не зависят от графического движка, `run.py`, DLL, C++/OpenMP и WinAPI.
Единственная внешняя зависимость — `numpy`.

| Файл | Исходник | SHA-256 | Назначение |
|---|---|---|---|
| `core/regulator.py` | `03_Эксперименты/f3_trace/stream/tuning_01/regulator.py` | `8a13e3cba59d79389f325fa64255a25ca694b276d9f3a449764fc52363f03095` | Скалярный регулятор F3 и диагностические поля (`valid`, `count`, `H_cap`, `tau`, `w`, `eta`, `zeta`, `signal`, `H_rec`, `H_stat`, `alpha_mu` и др.) |
| `core/baselines.py` | `03_Эксперименты/f3_trace/stream/tuning_01/baselines.py` | `408c3676b1d9e71d68b98e0c0714fa1e87766f38a3fb16853b248001b40b455d` | Используется `kinetic_length` для вычисления `H_kin` |
| `core/geometry.py` | `03_Эксперименты/f3_trace/stream/tuning_01/geometry.py` | `441e2c7d744eeaac07aac1b7467ff585b7a6ca1236c36386ff79958ab93eda1c` | Одноосевой перенос истории `Geometry`, маски `prepare` и `reset_invalid` |
| `core/f3_params.json` | Параметры `defaults` из `03_Эксперименты/f3_trace/stream/tuning_01/plan.json` (`971028e9b9cc63e81abea4d6303056a4c12e0ff4699fa7643404bc6cf6f31e37`) | — | Конфигурация кандидата F3 (`psi = 1`, `z0 = 2`) |

## Независимость от движка

Проверка импортов: в `regulator.py`, `baselines.py` и `geometry.py` используются только стандартная библиотека Python (`fractions`, `math`) и `numpy`.
Скрипт `run.py` из `f3_trace` (загружающий `trace.dll`) не импортируется и не используется.
Вся связь с конкретным источником данных ограничена адаптером загрузки `.npz` в `demo_f3.py`.
