from __future__ import annotations

"""
WaveClimateModel — климатическая модель волнового воздействия на береговую точку.

Версия 2.0 — реализует методику, описанную в отчёте:

  Источники данных
  ----------------
  • point_trace.csv  — направленный fetch (расстояние до берега по каждому азимуту).
  • all_wind_data.csv — суточный ряд ветра ERA5 (1940–2026, open-meteo API,
                        скорости в КМ/Ч).

  Физические модели
  -----------------
  1. Перевод единиц: км/ч → м/с (/ 3.6), поправка над водой k_ow = 1.1.
  2. SMB (Sverdrup-Munk-Bretschneider): fetch-limited Hs, Tp.
  3. Ограничение Hs по глубине: H_s ≤ γ_b · h, γ_b = 0.55.
  4. Волновая мощность (глубокая вода): P = ρg²/(64π) · Hs² · Tp.
  5. Проекция на нормаль к берегу: cos(Δθ).
  6. CWEF = среднесуточный поток волновой энергии к берегу (Вт/м).
  7. Экстремальная статистика: квантили Hs, годовые максимумы.

  Совместимые форматы входных данных
  -----------------------------------
  • Розы ветров (CSV с колонками направление + доли по скоростным классам):
    используется для быстрого режима (wind_rose_csv) если суточных данных нет.
  • Суточный ряд ERA5 (all_wind_data.csv): основной режим расчёта.
"""

import re
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


# ============================================================== #
#  Константы                                                       #
# ============================================================== #

SECTOR_LABELS_16 = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]


# ============================================================== #
#  Класс модели                                                    #
# ============================================================== #

@dataclass
class WaveClimateModel:
    """
    Климатическая модель волнового воздействия на береговую точку.

    Параметры
    ----------
    trace_df        : pd.DataFrame
        Fetch-трассировка: минимум две колонки — азимут (°) и расстояние (м).
    wind_ts_df      : pd.DataFrame, optional
        Суточный ряд ветра ERA5 (open-meteo). Обязательные колонки:
        'date', 'wind_speed_10m_max' (км/ч), 'wind_direction_10m_dominant' (°).
        Если передан — используется как основной источник.
    wind_rose_df    : pd.DataFrame, optional
        Роза ветров (агрегированная). Используется только если wind_ts_df=None.
    depth_m         : float
        Характерная глубина у берега (м). Используется для ограничения Hs.
    overwater_factor: float
        Поправка скорости ветра над водой (ERA5 суша → море). По умолчанию 1.1.
    speed_unit      : str
        Единицы скорости в wind_ts_df: 'kmh' (по умолчанию, open-meteo) или 'ms'.
    breaking_coeff  : float
        Коэффициент разрушения волны γ_b. По умолчанию 0.55 (нерег. волнение).
    u_max_ms        : float
        Ограничение скорости ветра (м/с). По умолчанию 28 м/с (шторм 10 бф).
    rho_water       : float
        Плотность морской воды, кг/м³. По умолчанию 1025.
    g               : float
        Ускорение свободного падения, м/с². По умолчанию 9.81.
    """

    trace_df:         pd.DataFrame
    wind_ts_df:       Optional[pd.DataFrame] = None
    wind_rose_df:     Optional[pd.DataFrame] = None
    depth_m:          float = 10.0
    overwater_factor: float = 1.1
    speed_unit:       str   = "kmh"
    breaking_coeff:   float = 0.55
    u_max_ms:         float = 28.0
    rho_water:        float = 1025.0
    g:                float = 9.81

    # внутренние, заполняются в __post_init__
    _trace:     pd.DataFrame = field(default=None, init=False, repr=False)
    _wind_ts:   Optional[pd.DataFrame] = field(default=None, init=False, repr=False)
    _wind_rose: Optional[pd.DataFrame] = field(default=None, init=False, repr=False)
    _speed_bins: Optional[pd.DataFrame] = field(default=None, init=False, repr=False)
    _shore_normal: Optional[float] = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self._trace = self._prepare_trace(self.trace_df.copy())
        if self.wind_ts_df is not None:
            self._wind_ts = self._prepare_wind_ts(self.wind_ts_df.copy())
        if self.wind_rose_df is not None:
            self._wind_rose = self._prepare_wind_rose(self.wind_rose_df.copy())
            self._speed_bins = self._infer_speed_bins(self._wind_rose)
        if self._wind_ts is None and self._wind_rose is None:
            raise ValueError(
                "Необходимо передать хотя бы один источник данных ветра: "
                "wind_ts_df (суточный ряд ERA5) или wind_rose_df (роза ветров)."
            )

    # ------------------------------------------------------------------ #
    #  Фабричные методы                                                    #
    # ------------------------------------------------------------------ #

    @classmethod
    def from_csv(
        cls,
        trace_csv: str,
        wind_ts_csv: Optional[str] = None,
        wind_rose_csv: Optional[str] = None,
        **kwargs,
    ) -> "WaveClimateModel":
        """
        Загружает данные из CSV-файлов.

        Parameters
        ----------
        trace_csv     : путь к point_trace.csv
        wind_ts_csv   : путь к all_wind_data.csv (суточный ряд ERA5)
        wind_rose_csv : путь к wind_rose_data.csv (роза ветров, опционально)
        **kwargs      : передаются в конструктор WaveClimateModel
        """
        ts_df   = pd.read_csv(wind_ts_csv)   if wind_ts_csv   else None
        rose_df = pd.read_csv(wind_rose_csv) if wind_rose_csv else None
        return cls(
            trace_df=pd.read_csv(trace_csv),
            wind_ts_df=ts_df,
            wind_rose_df=rose_df,
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    #  Подготовка fetch-трассировки                                        #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _norm_col(c: str) -> str:
        return re.sub(r"[_\-\s°]", "", str(c)).lower()

    def _prepare_trace(self, df: pd.DataFrame) -> pd.DataFrame:
        mapping = {self._norm_col(c): c for c in df.columns}
        az_col   = (mapping.get("azimuthdeg") or mapping.get("azimuth")
                    or mapping.get("direction") or mapping.get("bearing"))
        dist_col = (mapping.get("distance")   or mapping.get("distancem")
                    or mapping.get("fetch")    or mapping.get("fetchm"))
        if az_col is None or dist_col is None:
            raise ValueError(
                f"Trace CSV: не найдены колонки азимута/расстояния.\n"
                f"Доступные: {list(df.columns)}"
            )
        out = df[[az_col, dist_col]].copy()
        out.columns = ["direction", "fetch_m"]
        out["direction"] = (
            np.mod(pd.to_numeric(out["direction"], errors="coerce")
                   .round().fillna(0), 360).astype(int)
        )
        out["fetch_m"] = pd.to_numeric(out["fetch_m"], errors="coerce").fillna(0.0)
        out = out.groupby("direction", as_index=False)["fetch_m"].max()
        return out.sort_values("direction").reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Подготовка суточного ряда ERA5                                      #
    # ------------------------------------------------------------------ #

    def _prepare_wind_ts(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Приводит суточный ряд ERA5 к стандартному виду.
        Ожидаемые колонки (по умолчанию open-meteo): date, wind_speed_10m_max,
        wind_direction_10m_dominant.
        """
        # Нормализуем имена колонок
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

        # Ищем колонки скорости и направления
        spd_col = next(
            (c for c in df.columns if "wind_speed" in c and "max" in c), None
        ) or next((c for c in df.columns if "wind_speed" in c), None)
        dir_col = next(
            (c for c in df.columns if "wind_direction" in c and "dominant" in c), None
        ) or next((c for c in df.columns if "wind_direction" in c), None)
        date_col = next((c for c in df.columns if "date" in c), None)

        missing = [n for n, c in [("скорость", spd_col), ("направление", dir_col),
                                  ("дата", date_col)] if c is None]
        if missing:
            raise ValueError(
                f"all_wind_data.csv: не найдены колонки: {missing}.\n"
                f"Доступные: {list(df.columns)}"
            )

        out = df[[date_col, spd_col, dir_col]].copy()
        out.columns = ["date", "wind_speed_raw", "wind_dir"]
        out["date"]       = pd.to_datetime(out["date"], errors="coerce")
        out["wind_speed_raw"] = pd.to_numeric(out["wind_speed_raw"], errors="coerce")
        out["wind_dir"]   = pd.to_numeric(out["wind_dir"], errors="coerce")
        out = out.dropna(subset=["date", "wind_speed_raw", "wind_dir"]).copy()

        # Перевод единиц и поправка над водой
        if self.speed_unit == "kmh":
            out["wind_speed_ms"] = out["wind_speed_raw"] / 3.6
        else:
            out["wind_speed_ms"] = out["wind_speed_raw"].copy()
        out["wind_speed_ms"] = out["wind_speed_ms"] * self.overwater_factor
        out["wind_speed_ms"] = out["wind_speed_ms"].clip(0.5, self.u_max_ms)

        out["wind_dir"] = np.mod(out["wind_dir"].round(), 360).astype(int)
        out["year"]     = out["date"].dt.year
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Подготовка розы ветров                                              #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _clean_col_header(c: str) -> str:
        s = (str(c).strip()
             .replace("–", "-").replace("—", "-")
             .replace("≥", "").replace(">=", "").replace(">", "")
             .replace("+", "").replace("°", ""))
        if re.match(r"^\s*\d+\s*-\s*\d+\s*$", s):
            lo, hi = re.split(r"\s*-\s*", s.strip())
            return f"u_{lo}_{hi}"
        if re.match(r"^\s*\d+\s*$", s.strip()):
            v = int(s.strip())
            return f"u_{v}_{v + 5}"
        if "direction" in str(c).lower():
            return "direction"
        return re.sub(r"[^\w]", "_", str(c)).strip("_").lower()

    def _prepare_wind_rose(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.rename(columns={c: self._clean_col_header(c) for c in df.columns})
        if "direction" not in df.columns:
            df = df.rename(columns={df.columns[0]: "direction"})
        df["direction"] = (
            pd.to_numeric(df["direction"].astype(str).str.replace("°", "", regex=False),
                          errors="coerce")
            .round().fillna(-1).astype(int)
        )
        df = df[df["direction"] >= 0].copy()
        df["direction"] = np.mod(df["direction"], 360)
        speed_cols = [c for c in df.columns if c != "direction"]
        for c in speed_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        df = df.groupby("direction", as_index=False).sum()
        return df.sort_values("direction").reset_index(drop=True)

    @staticmethod
    def _infer_speed_bins(df: pd.DataFrame) -> pd.DataFrame:
        speed_cols = [c for c in df.columns if c != "direction"]
        records = []
        for c in speed_cols:
            m = re.match(r"u_(\d+)_(\d+)", c)
            if m:
                lo, hi = float(m.group(1)), float(m.group(2))
                records.append({"col": c, "u_lo": lo, "u_hi": hi,
                                 "u_mid": (lo + hi) / 2.0})
        if not records:
            raise ValueError(
                f"Не удалось распознать скоростные классы.\n"
                f"Колонки: {speed_cols}"
            )
        return pd.DataFrame(records).sort_values("u_lo").reset_index(drop=True)

    @property
    def speed_columns(self) -> list:
        if self._speed_bins is None:
            return []
        return self._speed_bins["col"].tolist()

    # ------------------------------------------------------------------ #
    #  Нормаль к берегу                                                    #
    # ------------------------------------------------------------------ #

    @property
    def shore_normal(self) -> float:
        """Азимут нормали к берегу (° от севера), направленный в открытое море."""
        if self._shore_normal is None:
            self._shore_normal = self._estimate_shore_normal()
        return self._shore_normal

    def _estimate_shore_normal(self, window: int = 15) -> float:
        """
        Оценивает нормаль к берегу как направление максимального fetch
        (сглаженный ряд по fetch).
        """
        df = self._trace.sort_values("direction").reset_index(drop=True)
        fetch  = df["fetch_m"].to_numpy(dtype=float)
        dirs   = df["direction"].to_numpy()
        smooth = pd.Series(fetch).rolling(window=window, center=True,
                                          min_periods=1).mean().to_numpy()
        idx = int(np.argmax(smooth))
        return float(dirs[idx])

    # ------------------------------------------------------------------ #
    #  SMB модель волнения                                                 #
    # ------------------------------------------------------------------ #

    def _smb(self, U: np.ndarray, F: np.ndarray) -> tuple:
        """
        Формулы SMB (fetch-limited, глубокая вода).

        H_s = 0.283 * (U²/g) * tanh(0.53 * X^0.75)
        T_p = 7.54  * (U/g)  * tanh(0.833 * X^0.375)
        где X = g·F / U² — безразмерный fetch.

        Источник: Shore Protection Manual, USACE, 1984.
        """
        U = np.where(U < 0.5, 0.5, U)
        F = np.maximum(F, 0.0)
        X  = self.g * F / U ** 2
        Hs = 0.283 * (U ** 2 / self.g) * np.tanh(0.53  * X ** 0.75)
        Tp = 7.54  * (U      / self.g) * np.tanh(0.833 * X ** 0.375)
        return Hs, Tp

    def _limit_hs(self, Hs: np.ndarray) -> np.ndarray:
        """Ограничение Hs по критерию разрушения волны: Hs ≤ γ_b · h."""
        return np.minimum(Hs, self.breaking_coeff * self.depth_m)

    # ------------------------------------------------------------------ #
    #  Косинусный множитель (проекция на нормаль к берегу)                #
    # ------------------------------------------------------------------ #

    def _cos_shore(self, directions: np.ndarray) -> np.ndarray:
        """
        cos(Δθ) — проекция волновой мощности на нормаль к берегу.
        Δθ = угол между направлением прихода волны и нормалью к берегу.
        Отрицательные значения (волны из-за «спины») заменяются нулём.
        """
        delta = np.abs(((directions - self.shore_normal + 180) % 360) - 180)
        return np.clip(np.cos(np.deg2rad(delta)), 0.0, None)

    # ------------------------------------------------------------------ #
    #  Мощность волны                                                      #
    # ------------------------------------------------------------------ #

    def _wave_power(self, Hs: np.ndarray, Tp: np.ndarray) -> np.ndarray:
        """
        P = ρ·g²·Hs²·Tp / (64·π)   [Вт/м гребня]
        Применимо для глубокой воды (h > λ/2).
        Источник: Dean & Dalrymple (1991), Holthuijsen (2007).
        """
        return (self.rho_water * self.g ** 2) / (64.0 * np.pi) * Hs ** 2 * Tp

    # ------------------------------------------------------------------ #
    #  ОСНОВНОЙ РАСЧЁТ: суточный ряд ERA5                                 #
    # ------------------------------------------------------------------ #

    def _calc_from_ts(self) -> pd.DataFrame:
        """
        Расчёт на основе суточного ряда ERA5 (all_wind_data.csv).

        Возвращает DataFrame с суточными значениями:
        date, wind_dir, wind_speed_ms, fetch_m,
        Hs_deep, Hs_nearshore, Tp_s, Cg_mps, WavePower_Wm, cos_shore, CWEF_Wm.
        """
        ts = self._wind_ts.copy()

        # Привязываем fetch к направлению ветра
        fetch_map = dict(zip(self._trace["direction"], self._trace["fetch_m"]))

        # Округляем направление до ближайшего целого, ищем fetch
        ts["fetch_m"] = ts["wind_dir"].map(fetch_map).fillna(0.0)

        U = ts["wind_speed_ms"].to_numpy()
        F = ts["fetch_m"].to_numpy()

        Hs_deep, Tp = self._smb(U, F)
        Hs_near     = self._limit_hs(Hs_deep)
        Cg          = self.g * Tp / (4.0 * np.pi)
        P           = self._wave_power(Hs_near, Tp)
        cos_s       = self._cos_shore(ts["wind_dir"].to_numpy())

        ts = ts.copy()
        ts["Hs_deep_m"]    = Hs_deep
        ts["Hs_nearshore_m"] = Hs_near
        ts["Tp_s"]         = Tp
        ts["Cg_mps"]       = Cg
        ts["WavePower_Wm"] = P
        ts["cos_shore"]    = cos_s
        ts["CWEF_Wm"]      = P * cos_s
        return ts

    # ------------------------------------------------------------------ #
    #  ОСНОВНОЙ РАСЧЁТ: роза ветров (агрегированный режим)               #
    # ------------------------------------------------------------------ #

    def _calc_from_rose(self) -> pd.DataFrame:
        """
        Расчёт по агрегированной розе ветров.
        Использует условное ожидание скорости E[U], E[U²], E[U³].
        """
        merged = pd.merge(self._trace, self._wind_rose,
                          on="direction", how="outer").fillna(0.0)
        merged = merged.sort_values("direction").reset_index(drop=True)

        mids = self._speed_bins["u_mid"].to_numpy(dtype=float)
        records = []
        for _, row in merged.iterrows():
            p_raw  = np.clip(row[self.speed_columns].to_numpy(dtype=float), 0.0, None)
            p_dir  = float(p_raw.sum())
            p      = p_raw / p_dir if p_dir > 1e-12 else np.zeros_like(p_raw)
            eu     = float(np.sum(p * mids))
            eu2    = float(np.sum(p * mids ** 2))
            eu3    = float(np.sum(p * mids ** 3))
            records.append({
                "direction": int(row["direction"]),
                "fetch_m":   float(row["fetch_m"]),
                "p_dir":     p_dir,
                "E_U":  eu, "E_U2": eu2, "E_U3": eu3,
            })

        df = pd.DataFrame(records)
        U    = df["E_U"].to_numpy()
        F    = df["fetch_m"].to_numpy()
        Hs_deep, Tp = self._smb(U, F)
        Hs_near     = self._limit_hs(Hs_deep)
        Cg          = self.g * Tp / (4.0 * np.pi)
        P           = self._wave_power(Hs_near, Tp)
        cos_s       = self._cos_shore(df["direction"].to_numpy())

        df["fetch_km"]       = df["fetch_m"] / 1000.0
        df["Hs_deep_m"]      = Hs_deep
        df["Hs_nearshore_m"] = Hs_near
        df["Tp_s"]           = Tp
        df["Cg_mps"]         = Cg
        df["WavePower_Wm"]   = P
        df["cos_shore"]      = cos_s
        df["CWEF_Wm"]        = df["p_dir"] * P * cos_s

        # Дополнительные индексы экспозиции (Keddy 1982, NOAA WEMo)
        df["WEI"] = df["E_U3"] * df["fetch_m"]
        df["SEI"] = df["E_U2"] * df["fetch_m"]
        df["CWI"] = df["p_dir"] * df["SEI"]
        return df

    # ------------------------------------------------------------------ #
    #  Публичные расчётные методы                                          #
    # ------------------------------------------------------------------ #

    def calculate(self) -> pd.DataFrame:
        """
        Возвращает DataFrame с расчётными параметрами для каждого
        направления (роза ветров) или для каждого дня (суточный ряд).

        Предпочтительный источник: суточный ряд ERA5 (wind_ts_df).
        Если он не задан, используется роза ветров (wind_rose_df).
        """
        if self._wind_ts is not None:
            return self._calc_from_ts()
        return self._calc_from_rose()

    def cwef_stats(self) -> pd.DataFrame:
        """
        Статистика CWEF из суточного ряда ERA5:
        среднее, медиана, p90, p95, p99, максимум.
        Требует wind_ts_df.
        """
        if self._wind_ts is None:
            raise RuntimeError("cwef_stats() требует суточного ряда ERA5 (wind_ts_df).")
        ts = self.calculate()
        cwef = ts["CWEF_Wm"]
        return pd.DataFrame([{
            "mean_CWEF_Wm":   cwef.mean(),
            "median_CWEF_Wm": cwef.median(),
            "p90_CWEF_Wm":    cwef.quantile(0.90),
            "p95_CWEF_Wm":    cwef.quantile(0.95),
            "p99_CWEF_Wm":    cwef.quantile(0.99),
            "max_CWEF_Wm":    cwef.max(),
            "mean_Hs_near_m": ts["Hs_nearshore_m"].mean(),
            "median_Hs_near_m": ts["Hs_nearshore_m"].median(),
            "p90_Hs_near_m":  ts["Hs_nearshore_m"].quantile(0.90),
            "p99_Hs_near_m":  ts["Hs_nearshore_m"].quantile(0.99),
            "max_Hs_near_m":  ts["Hs_nearshore_m"].max(),
        }])

    def annual_maxima(self) -> pd.DataFrame:
        """
        Годовые максимумы Hs (у берега), Tp и CWEF.
        Используется для экстремальной статистики.
        Требует wind_ts_df.
        """
        if self._wind_ts is None:
            raise RuntimeError("annual_maxima() требует суточного ряда ERA5 (wind_ts_df).")
        ts = self.calculate()
        return (
            ts.groupby("year", as_index=False)
            .agg(
                Hs_max=("Hs_nearshore_m", "max"),
                Tp_max=("Tp_s", "max"),
                CWEF_max=("CWEF_Wm", "max"),
            )
        )

    def sector_summary(
        self,
        metric: str = "CWEF_Wm",
        agg: str = "mean",
    ) -> pd.DataFrame:
        """
        Сводка по 16 румбам.
        Для суточного ряда — агрегирует по дням, в которые ветер дул из сектора.
        Для розы ветров — по направлениям.

        Parameters
        ----------
        metric : имя колонки для агрегирования
        agg    : 'mean', 'sum', 'max'
        """
        df = self.calculate().copy()
        dir_col = "wind_dir" if "wind_dir" in df.columns else "direction"
        if metric not in df.columns:
            raise ValueError(
                f"Метрика '{metric}' не найдена. Доступные: {list(df.columns)}"
            )
        idx = (((df[dir_col] + 11.25) % 360) // 22.5).astype(int) % 16
        df["sector"] = [SECTOR_LABELS_16[i] for i in idx]
        order = {lab: i for i, lab in enumerate(SECTOR_LABELS_16)}

        agg_dict = {metric: agg}
        if "Hs_nearshore_m" in df.columns:
            agg_dict["Hs_nearshore_m"] = "mean"
        if "Tp_s" in df.columns:
            agg_dict["Tp_s"] = "mean"
        if "fetch_m" in df.columns:
            agg_dict["fetch_m"] = "mean"

        out = df.groupby("sector", as_index=False).agg(agg_dict)
        # Добавим количество дней / направлений
        counts = df.groupby("sector").size().reset_index(name="n_obs")
        out = out.merge(counts, on="sector")
        out["_order"] = out["sector"].map(order)
        return out.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    def top_directions(
        self,
        metric: str = "CWEF_Wm",
        n: int = 10,
    ) -> pd.DataFrame:
        """
        Топ-N направлений / дней по выбранной метрике.
        """
        df = self.calculate()
        if metric not in df.columns:
            raise ValueError(
                f"Метрика '{metric}' не найдена. Доступные: {list(df.columns)}"
            )
        return df.nlargest(n, metric).reset_index(drop=True)

    def mean_conditions(self) -> dict:
        """
        Средние климатические условия в точке.
        Для суточного ряда ERA5 — простое среднее по дням.
        Для розы ветров — взвешенное на p_dir.
        """
        df = self.calculate()
        if self._wind_ts is not None:
            hs_col = "Hs_nearshore_m"
            return {
                "mean_Hs_m":      float(df[hs_col].mean()),
                "median_Hs_m":    float(df[hs_col].median()),
                "mean_Tp_s":      float(df["Tp_s"].mean()),
                "mean_power_Wm":  float(df["WavePower_Wm"].mean()),
                "mean_CWEF_Wm":   float(df["CWEF_Wm"].mean()),
                "shore_normal_deg": float(self.shore_normal),
                "depth_m":        float(self.depth_m),
                "n_days":         len(df),
            }
        else:
            w = df["p_dir"].to_numpy()
            W = w.sum()
            if W < 1e-12:
                return {}
            return {
                "mean_Hs_m":     float(np.average(df["Hs_nearshore_m"], weights=w)),
                "mean_Tp_s":     float(np.average(df["Tp_s"], weights=w)),
                "mean_power_Wm": float(np.average(df["WavePower_Wm"], weights=w)),
                "total_CWEF_Wm": float(df["CWEF_Wm"].sum()),
                "shore_normal_deg": float(self.shore_normal),
                "depth_m":       float(self.depth_m),
            }


# ============================================================== #
#  Точка входа                                                     #
# ============================================================== #

# if __name__ == "__main__":
#     import os
#
#     def _find(name: str) -> str:
#         base = os.path.dirname(os.path.abspath(__file__))
#         for root in [base, os.path.join(base, "..", ".."), os.getcwd()]:
#             p = os.path.join(root, name)
#             if os.path.exists(p):
#                 return os.path.abspath(p)
#         raise FileNotFoundError(f"Файл {name!r} не найден")
#
#     trace_path = _find("point_trace.csv")
#     ts_path    = _find("all_wind_data.csv")
#
#     print(f"Trace  : {trace_path}")
#     print(f"Wind TS: {ts_path}\n")
#
#     model = WaveClimateModel.from_csv(
#         trace_csv   = trace_path,
#         wind_ts_csv = ts_path,
#         depth_m          = 10.0,
#         overwater_factor = 1.1,
#         speed_unit       = "kmh",
#         breaking_coeff   = 0.55,
#     )
#
#     print(f"Нормаль к берегу : {model.shore_normal:.0f}°")
#     print(f"Глубина у берега : {model.depth_m} м")
#     print(f"H_s_max (по глубине): {model.breaking_coeff * model.depth_m:.2f} м\n")
#
#     # Средние условия
#     print("=== Средние климатические условия ===")
#     for k, v in model.mean_conditions().items():
#         print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
#
#     # Статистика CWEF
#     print("\n=== Статистика CWEF (Вт/м) ===")
#     print(model.cwef_stats().T.to_string(header=False))
#
#     # Топ-10 штормовых дней
#     print("\n=== Топ-10 дней по CWEF ===")
#     cols = ["date", "wind_dir", "wind_speed_ms", "Hs_nearshore_m", "Tp_s", "CWEF_Wm"]
#     print(model.top_directions("CWEF_Wm", 10)[cols].to_string(index=False))
#
#     # Сводка по секторам
#     print("\n=== Сводка по 16 румбам (mean CWEF) ===")
#     print(model.sector_summary("CWEF_Wm", "mean").to_string(index=False))
#
#     # Годовые максимумы
#     print("\n=== Первые 10 годовых максимумов Hs ===")
#     print(model.annual_maxima().head(10).to_string(index=False))


if __name__ == "__main__":

    # Пути к CSV с fetch и розой ветров
    TRACE_CSV = "point_trace.csv"
    WIND_ROSE_CSV = "wind_rose_data.csv"

    # Создаём модель ТОЛЬКО из розы ветров (без суточного ряда)
    model = WaveClimateModel.from_csv(
        trace_csv=TRACE_CSV,
        wind_ts_csv=None,  # важно оставить None
        wind_rose_csv=WIND_ROSE_CSV,
        depth_m=10.0,  # глубина у берега, м
        breaking_coeff=0.55,  # γ_b
        overwater_factor=1.1,  # поправка над водой (на розу не влияет напрямую)
    )

    # Полный расчёт по направлениям
    df = model.calculate()
    print("=== Первые 10 направлений ===")
    cols = [
        "direction", "fetch_m",
        "p_dir", "E_U", "E_U2", "E_U3",
        "Hs_deep_m", "Hs_nearshore_m", "Tp_s",
        "WavePower_Wm", "cos_shore", "CWEF_Wm",
        "WEI", "SEI", "CWI",
    ]
    print(df[cols].head(10).to_string(index=False))

    # Сводка по 16 румбам (например, по CWEF)
    print("\n=== Сводка по 16 румбам (CWEF_Wm, sum) ===")
    sector = model.sector_summary(metric="CWEF_Wm", agg="sum")
    print(sector.to_string(index=False))

    # Средние условия (весовые по p_dir)
    print("\n=== Средние климатические условия (по розе) ===")
    for k, v in model.mean_conditions().items():
        print(f"{k}: {v}")