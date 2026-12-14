"""
Нормировка каждого спектра 6P отдельно (по строке данных).

Строка — 5427 каналов: 27 возбуждений (280–410 нм, шаг 5) по 201 испусканию
(375–575 нм, шаг 1), возбуждение меняется медленно.

Линии рассеяния Рэлея (|испускание − возбуждение| ≤ 10 нм и
|испускание − 2·возбуждение| ≤ 15 нм, 224 канала) в статистики нормировок не
входят: их интенсивность на порядки выше флуоресценции и определялась бы ими.
Делятся при этом все каналы, включая рассеяние.
В режиме max_rayleigh_7nm полосы ±7 нм зануляются и в выходной матрице.

  raw     — без изменений;
  max     — на максимум спектра вне линий рассеяния;
  area    — на сумму спектра вне линий рассеяния;
  snv     — минус среднее и деление на std спектра вне линий рассеяния;
  row_max — каждая строка возбуждения на свой максимум модуля вне линий
            рассеяния (в строках 280–300 нм почти шум, обычный максимум бывает < 0).
"""
from __future__ import annotations

import numpy as np

N_EXC = 27
N_EM = 201
EXC_NM = np.array([280 + 5 * i for i in range(N_EXC)])
EM_NM = np.arange(375, 576)
SPECTRUM_NORMS = ("raw", "max", "area", "snv", "row_max")
LAB_RAYLEIGH_HALF_WIDTH_NM = 7
WATER_RAMAN_SHIFT_CM_INV = (3200, 3600)


def fluorescence_mask(first_order_nm: int = 10, second_order_nm: int = 15) -> np.ndarray:
    """True для каналов вне линий рассеяния, форма (5427,)."""
    excitation, emission = np.meshgrid(EXC_NM, EM_NM, indexing="ij")
    scatter = (np.abs(emission - excitation) <= first_order_nm) | (
        np.abs(emission - 2 * excitation) <= second_order_nm
    )
    return ~scatter.ravel()


def water_raman_mask() -> np.ndarray:
    """True для расчётной стоксовой полосы КР воды."""
    shift = 1e7 / EXC_NM[:, None] - 1e7 / EM_NM[None, :]
    lower, upper = WATER_RAMAN_SHIFT_CM_INV
    return ((shift >= lower) & (shift <= upper)).ravel()


def _positive(denominator: np.ndarray, what: str) -> np.ndarray:
    """Делить можно только на положительное: иначе спектр меняет знак или улетает в бесконечность."""
    bad = int((denominator <= 0).sum())
    if bad:
        raise ValueError(f"{what} спектра ≤ 0 у {bad} строк, нормировка не определена")
    return denominator


INTENSITY_TRANSFORMS = ("none", "asinh", "log")


def transform_intensity(X: np.ndarray, method: str, scale: float = 10.0) -> np.ndarray:
    """
    Нелинейное преобразование интенсивностей перед нормировкой спектров.

    Ослабление сигнала поглощением (внутренний фильтр, закон Бугера–Ламберта–Бера)
    мультипликативно: I = I₀·10^(−A), A линейна по концентрациям. После логарифма оно
    становится аддитивным, а линейная модель внутри отбора — ближе к физике.
      none  — без изменений;
      asinh — arcsinh(I / scale): при |I| ≫ scale это log(2I/scale), около нуля — линейно,
              поэтому отрицательные значения после вычитания фона допустимы;
      log   — log(max(I, scale)): отрицательные и малые значения прижимаются к scale.
    """
    X = np.asarray(X, dtype=float)
    if not scale > 0:
        raise ValueError("scale должен быть > 0")
    if method == "none":
        return X.copy()
    if method == "asinh":
        return np.arcsinh(X / scale)
    if method == "log":
        return np.log(np.maximum(X, scale))
    raise ValueError(f"преобразование должно быть одним из {INTENSITY_TRANSFORMS}")


def normalize_spectra(X: np.ndarray, method: str, n_train: int) -> np.ndarray:
    """
    X — (строки, 5427). Все нормировки построчные; n_train оставлен для
    совместимости вызовов и сейчас не используется.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != N_EXC * N_EM:
        raise ValueError(f"ожидалась матрица (*, {N_EXC * N_EM})")
    if method == "max_rayleigh_7nm":
        mask = fluorescence_mask(LAB_RAYLEIGH_HALF_WIDTH_NM, LAB_RAYLEIGH_HALF_WIDTH_NM)
        masked = np.where(mask, X, 0.0)
        maximum = masked.max(axis=1, keepdims=True)
        return masked / _positive(maximum, "максимум")
    mask = fluorescence_mask()
    if method == "raw":
        return X.copy()
    if method == "max_no_raman":
        mask = mask & ~water_raman_mask()
    if method in ("max", "max_all", "max_no_raman"):
        region = X if method == "max_all" else X[:, mask]
        return X / _positive(region.max(axis=1, keepdims=True), "максимум")
    if method == "area":
        return X / _positive(X[:, mask].sum(axis=1, keepdims=True), "площадь")
    if method == "snv":
        inside = X[:, mask]
        return (X - inside.mean(axis=1, keepdims=True)) / inside.std(axis=1, keepdims=True)
    if method == "row_max":
        cube = X.reshape(len(X), N_EXC, N_EM)
        inside = np.where(mask.reshape(N_EXC, N_EM)[None], np.abs(cube), 0.0)
        return (cube / _positive(inside.max(axis=2, keepdims=True), "максимум строки")).reshape(len(X), -1)
    allowed = (*SPECTRUM_NORMS, "max_all", "max_no_raman", "max_rayleigh_7nm")
    raise ValueError(f"нормировка по спектру должна быть одной из {allowed}")
