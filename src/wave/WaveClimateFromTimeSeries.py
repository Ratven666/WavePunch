from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import re
import numpy as np
import pandas as pd


@dataclass
class WaveClimateFromTimeSeries:
    """
    Климатическая модель волнового воздействия на береговую точку.

    Корректировки относительно «сырой» SMB
    ----------------------------------------
    1. Автодетект единиц скорости ветра (км/ч → м/с, если медиана > 8).
    2. Пересчёт скорости с 10 м на стандартные 10 м (уже сделано) +
       опциональный пересчёт на эффективную «шторм-высоту» (overwater,
       коэффициент 1.17 по умолчанию для приводного слоя над водой vs суша).
    3. Верхний предел Hs по критерию разрушения волны на заданной глубине
       (Hs_break = breaking_coeff * depth_m).
    4. Опциональное ограничение U_max (отсечка нереалистичных выбросов).
    5. Все параметры документированы; результаты адекватны берегу.

    Параметры
    ----------
    trace_df           : DataFrame с fetch по направлениям (point_trace.csv)
    wind_ts_df         : DataFrame ежедневного ряда ветра
    wind_speed_col     : имя колонки скорости ветра
    wind_direction_col : имя колонки направления ветра
    date_col           : имя колонки даты
    wind_unit          : 'auto' | 'kmh' | 'ms'
                         'auto' — определяет по медиане (если > 8 → км/ч)
    overwater_factor   : коэффициент пересчёта скорости ветра над сушей
                         на ветер над водой (рекомендовано 1.1–1.2, default 1.0 = без коррекции)
    u_max_ms           : максимально допустимая скорость ветра, м/с
                         (отсечка выбросов; None = без ограничения)
    depth_m            : глубина воды у берега, м (для ограничения Hs по брейкингу)
                         None = без ограничения
    breaking_coeff     : коэффициент брейкинга Hs_max = breaking_coeff * depth_m
                         (0.5–0.78; 0.55 — умеренно-консервативно для пологого дна)
    rho_water          : плотность воды, кг/м³
    g                  : ускорение свободного падения, м/с²
    sector_width_deg   : ширина директального бина для directional_climate()
    """

    trace_df:           pd.DataFrame
    wind_ts_df:         pd.DataFrame
    wind_speed_col:     str   = "wind_speed_10m_max"
    wind_direction_col: str   = "wind_direction_10m_dominant"
    date_col:           str   = "date"
    wind_unit:          str   = "auto"
    overwater_factor:   float = 1.0
    u_max_ms:           Optional[float] = None
    depth_m:            Optional[float] = None
    breaking_coeff:     float = 0.55
    rho_water:          float = 1025.0
    g:                  float = 9.81
    sector_width_deg:   float = 1.0

    _trace: pd.Series   = field(default=None, init=False, repr=False)
    _ts:    pd.DataFrame = field(default=None, init=False, repr=False)
    _unit_factor: float  = field(default=1.0, init=False, repr=False)

    def __post_init__(self):
        self._trace = self._prepare_trace(self.trace_df.copy())
        self._ts    = self._prepare_ts(self.wind_ts_df.copy())

    # ------------------------------------------------------------------ #
    #  Фабричный метод                                                     #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_csv(cls, trace_csv: str, wind_ts_csv: str, **kwargs) -> "WaveClimateFromTimeSeries":
        return cls(
            trace_df=pd.read_csv(trace_csv),
            wind_ts_df=pd.read_csv(wind_ts_csv),
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    #  Подготовка trace                                                    #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _norm(c: str) -> str:
        return re.sub(r"[_\-\s°]", "", str(c)).lower()

    def _prepare_trace(self, df: pd.DataFrame) -> pd.Series:
        m = {self._norm(c): c for c in df.columns}
        az   = (m.get("azimuthdeg") or m.get("azimuth") or
                m.get("direction")  or m.get("bearing"))
        dist = (m.get("distance") or m.get("distancem") or
                m.get("fetch")    or m.get("fetchm"))
        if az is None or dist is None:
            raise ValueError(f"Trace CSV: нет колонок азимута/расстояния. Есть: {list(df.columns)}")
        out = df[[az, dist]].copy()
        out.columns = ["direction", "fetch_m"]
        out["direction"] = np.mod(
            pd.to_numeric(out["direction"], errors="coerce").round().fillna(0), 360
        ).astype(int)
        out["fetch_m"] = pd.to_numeric(out["fetch_m"], errors="coerce").fillna(0.0)
        return out.groupby("direction")["fetch_m"].max()

    # ------------------------------------------------------------------ #
    #  Подготовка временного ряда + автодетект единиц                      #
    # ------------------------------------------------------------------ #
    def _prepare_ts(self, df: pd.DataFrame) -> pd.DataFrame:
        m = {self._norm(c): c for c in df.columns}
        date_c  = (m.get(self._norm(self.date_col)) or
                   next((v for k, v in m.items() if "date" in k), None))
        speed_c = (m.get(self._norm(self.wind_speed_col)) or
                   next((v for k, v in m.items() if "speed" in k), None))
        dir_c   = (m.get(self._norm(self.wind_direction_col)) or
                   next((v for k, v in m.items() if "direction" in k or "dominant" in k), None))

        if speed_c is None or dir_c is None:
            raise ValueError(
                f"Wind TS: не найдены колонки скорости/направления.\nДоступные: {list(df.columns)}"
            )
        out = df[[date_c, speed_c, dir_c]].copy()
        out.columns = ["date", "wind_speed_raw", "wind_direction"]
        out["date"]          = pd.to_datetime(out["date"], errors="coerce")
        out["wind_speed_raw"]= pd.to_numeric(out["wind_speed_raw"], errors="coerce")
        out["wind_direction"] = pd.to_numeric(out["wind_direction"], errors="coerce")
        out = out.dropna(subset=["wind_speed_raw", "wind_direction"]).copy()
        out["wind_direction"] = np.mod(out["wind_direction"].round(), 360).astype(int)
        out["year"] = out["date"].dt.year

        # --- Определяем единицы ---
        median_raw = out["wind_speed_raw"].median()
        if self.wind_unit == "auto":
            is_kmh = median_raw > 8.0   # м/с медиана > 8 м/с ежедневно — нереально
        elif self.wind_unit == "kmh":
            is_kmh = True
        else:
            is_kmh = False

        self._unit_factor = (1.0 / 3.6) if is_kmh else 1.0
        unit_label = "км/ч" if is_kmh else "м/с"
        print(f"[WaveClimate] Единицы скорости: {unit_label}  "
              f"(медиана={median_raw:.1f})  overwater_factor={self.overwater_factor}")

        # м/с после конвертации и overwater-поправки
        out["wind_speed_ms"] = out["wind_speed_raw"] * self._unit_factor * self.overwater_factor

        # Отсечка выбросов
        if self.u_max_ms is not None:
            clipped = (out["wind_speed_ms"] > self.u_max_ms).sum()
            if clipped > 0:
                print(f"[WaveClimate] Отсечено {clipped} дней с U > {self.u_max_ms} м/с")
            out["wind_speed_ms"] = out["wind_speed_ms"].clip(upper=self.u_max_ms)

        if self.depth_m is not None:
            print(f"[WaveClimate] Ограничение Hs по брейкингу: "
                  f"Hs ≤ {self.breaking_coeff}×{self.depth_m} = {self.breaking_coeff*self.depth_m:.2f} м")

        return out.reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Fetch — ближайший сосед                                             #
    # ------------------------------------------------------------------ #
    def _fetch_for(self, directions: np.ndarray) -> np.ndarray:
        dirs_int  = np.mod(np.round(directions).astype(int), 360)
        fetch_idx = self._trace.index.to_numpy()
        fetch_val = self._trace.to_numpy()
        result = np.zeros(len(dirs_int), dtype=float)
        for i, d in enumerate(dirs_int):
            diff = np.abs(((fetch_idx - d + 180) % 360) - 180)
            result[i] = fetch_val[np.argmin(diff)]
        return result

    # ------------------------------------------------------------------ #
    #  SMB fetch-limited (глубокая вода)                                   #
    # ------------------------------------------------------------------ #
    def _smb(self, U: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        U = np.where(U < 0.5, 0.5, U)
        F = np.maximum(F, 0.0)
        X  = self.g * F / U**2
        Hs = 0.283 * (U**2 / self.g) * np.tanh(0.53 * X**0.75)
        Tp = 7.54  * (U   / self.g) * np.tanh(0.833 * X**0.375)
        return Hs, Tp

    # ------------------------------------------------------------------ #
    #  Ограничение Hs по разрушению волны у берега                         #
    # ------------------------------------------------------------------ #
    def _apply_breaking(self, Hs: np.ndarray) -> np.ndarray:
        if self.depth_m is not None and self.depth_m > 0:
            Hs_break = self.breaking_coeff * self.depth_m
            return np.minimum(Hs, Hs_break)
        return Hs

    # ------------------------------------------------------------------ #
    #  Поэлементный расчёт                                                 #
    # ------------------------------------------------------------------ #
    def daily_waves(self) -> pd.DataFrame:
        """
        Параметры волн для каждого дня временного ряда.

        Столбцы
        -------
        date, year, wind_direction, wind_speed_ms, fetch_m,
        Hs_m, Hs_nearshore_m, Tp_s, WavePower_Wm
        """
        ts   = self._ts.copy()
        U    = ts["wind_speed_ms"].to_numpy()
        dirs = ts["wind_direction"].to_numpy()
        F    = self._fetch_for(dirs)

        Hs_deep, Tp = self._smb(U, F)
        Hs_near     = self._apply_breaking(Hs_deep)

        ts["fetch_m"]          = F
        ts["Hs_deep_m"]        = Hs_deep
        ts["Hs_nearshore_m"]   = Hs_near
        ts["Tp_s"]             = Tp
        ts["WavePower_Wm"]     = (
            self.rho_water * self.g**2 / (64.0 * np.pi) * Hs_near**2 * Tp
        )
        return ts[[
            "date", "year", "wind_direction", "wind_speed_ms",
            "fetch_m", "Hs_deep_m", "Hs_nearshore_m", "Tp_s", "WavePower_Wm"
        ]].copy()

    # ------------------------------------------------------------------ #
    #  Направленная климатология                                           #
    # ------------------------------------------------------------------ #
    def directional_climate(self, sector_width: Optional[float] = None) -> pd.DataFrame:
        """
        Средняя климатология Hs_nearshore по направлениям.

        Столбцы: direction_bin, n_days, freq,
                 Hs_mean, Hs_median, Hs_p90, Hs_max,
                 Tp_mean, WavePower_mean, Impact_Wm, fetch_m
        """
        dw = self.daily_waves()
        w  = sector_width or self.sector_width_deg
        bins   = np.arange(0, 360 + w, w)
        labels = (bins[:-1] + w / 2).astype(int) % 360
        dw["dir_bin"] = pd.cut(
            dw["wind_direction"], bins=bins, labels=labels,
            include_lowest=True, right=False,
        ).astype(float)

        grp = dw.groupby("dir_bin", observed=True)
        out = pd.DataFrame({
            "direction_bin":   grp["wind_direction"].mean().round(1),
            "n_days":          grp["Hs_nearshore_m"].count(),
            "Hs_mean":         grp["Hs_nearshore_m"].mean(),
            "Hs_median":       grp["Hs_nearshore_m"].median(),
            "Hs_p90":          grp["Hs_nearshore_m"].quantile(0.90),
            "Hs_max":          grp["Hs_nearshore_m"].max(),
            "Tp_mean":         grp["Tp_s"].mean(),
            "WavePower_mean":  grp["WavePower_Wm"].mean(),
            "wind_speed_mean": grp["wind_speed_ms"].mean(),
            "fetch_m":         grp["fetch_m"].mean(),
        }).reset_index(drop=True)
        total = out["n_days"].sum()
        out["freq"]      = (out["n_days"] / total).round(5)
        out["Impact_Wm"] = out["freq"] * out["WavePower_mean"]
        return out.sort_values("direction_bin").reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Годовые максимумы                                                   #
    # ------------------------------------------------------------------ #
    def annual_maxima(self) -> pd.DataFrame:
        """
        Годовые максимумы Hs_nearshore.

        Столбцы: year, date_of_max, wind_dir_at_max,
                 wind_speed_at_max, Hs_deep_m, Hs_nearshore_m, Tp_at_max
        """
        dw  = self.daily_waves()
        idx = dw.groupby("year")["Hs_nearshore_m"].idxmax()
        out = dw.loc[idx, [
            "year", "date", "wind_direction", "wind_speed_ms",
            "Hs_deep_m", "Hs_nearshore_m", "Tp_s"
        ]].copy()
        out.columns = [
            "year", "date_of_max", "wind_dir_at_max", "wind_speed_at_max",
            "Hs_deep_m", "Hs_nearshore_m", "Tp_at_max"
        ]
        return out.sort_values("year").reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Квантили Hs                                                          #
    # ------------------------------------------------------------------ #
    def hs_quantiles(self, quantiles: Optional[list[float]] = None) -> pd.Series:
        """
        Квантили Hs_nearshore по всему ряду.
        """
        q  = quantiles or [0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
        dw = self.daily_waves()
        qs = dw["Hs_nearshore_m"].quantile(q)
        qs.index = [f"Hs_p{int(v*100)}" for v in q]
        return qs

    # ------------------------------------------------------------------ #
    #  Сводка по 16 румбам                                                 #
    # ------------------------------------------------------------------ #
    def sector_summary(self) -> pd.DataFrame:
        """
        Сводка Hs_nearshore по 16 румбам.

        Столбцы: sector, n_days, freq, Hs_mean, Hs_median,
                 Hs_p90, Hs_max, Tp_mean, WavePower_Wm, Impact_Wm, fetch_m
        """
        LABELS = [
            "N","NNE","NE","ENE","E","ESE","SE","SSE",
            "S","SSW","SW","WSW","W","WNW","NW","NNW",
        ]
        ORDER = {lab: i for i, lab in enumerate(LABELS)}
        dw = self.daily_waves()
        idx = (((dw["wind_direction"] + 11.25) % 360) // 22.5).astype(int) % 16
        dw["sector"] = [LABELS[i] for i in idx]

        grp = dw.groupby("sector", observed=True)
        total = len(dw)
        out = pd.DataFrame({
            "n_days":          grp["Hs_nearshore_m"].count(),
            "Hs_mean":         grp["Hs_nearshore_m"].mean(),
            "Hs_median":       grp["Hs_nearshore_m"].median(),
            "Hs_p90":          grp["Hs_nearshore_m"].quantile(0.90),
            "Hs_max":          grp["Hs_nearshore_m"].max(),
            "Tp_mean":         grp["Tp_s"].mean(),
            "WavePower_Wm":    grp["WavePower_Wm"].mean(),
            "wind_speed_mean": grp["wind_speed_ms"].mean(),
            "fetch_m":         grp["fetch_m"].mean(),
        }).reset_index()
        out["freq"]      = out["n_days"] / total
        out["Impact_Wm"] = out["freq"] * out["WavePower_Wm"]
        out["_o"] = out["sector"].map(ORDER)
        return out.sort_values("_o").drop(columns="_o").reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Суммарное резюме                                                    #
    # ------------------------------------------------------------------ #
    def summary(self) -> dict:
        dw   = self.daily_waves()
        ymax = self.annual_maxima()
        return {
            "years_covered":            int(dw["year"].nunique()),
            "total_days":               int(len(dw)),
            "wind_unit_auto_detected":  "km/h" if self._unit_factor < 0.99 else "m/s",
            "overwater_factor":         self.overwater_factor,
            "depth_m":                  self.depth_m,
            "Hs_nearshore_mean_m":      round(float(dw["Hs_nearshore_m"].mean()),   2),
            "Hs_nearshore_p50_m":       round(float(dw["Hs_nearshore_m"].median()), 2),
            "Hs_nearshore_p90_m":       round(float(dw["Hs_nearshore_m"].quantile(0.90)), 2),
            "Hs_nearshore_p99_m":       round(float(dw["Hs_nearshore_m"].quantile(0.99)), 2),
            "Hs_nearshore_max_m":       round(float(dw["Hs_nearshore_m"].max()),     2),
            "annual_Hs_max_mean_m":     round(float(ymax["Hs_nearshore_m"].mean()),  2),
            "annual_Hs_max_p50_m":      round(float(ymax["Hs_nearshore_m"].median()),2),
            "mean_wave_power_Wm":       round(float(dw["WavePower_Wm"].mean()),      1),
        }


# ======================================================================== #
#  Пример запуска                                                           #
# ======================================================================== #

    # ------------------------------------------------------------------ #
    #  CWEF — Coastal Wave Energy Flux (главный индекс воздействия)       #
    # ------------------------------------------------------------------ #
    def cwef(
        self,
        shore_normal_deg: Optional[float] = None,
    ) -> dict:
        """
        Coastal Wave Energy Flux — интегральный индекс волнового воздействия
        на береговую линию, Вт/м гребня.

        Формула (для каждого дня):
            CWEF_day = WavePower_Wm × max(cos(Δθ), 0)
            где Δθ = угол между направлением волны и нормалью к берегу

        Итоговый индекс:
            CWEF = mean(CWEF_day) — средний поток энергии на берег

        Параметры
        ----------
        shore_normal_deg : нормаль к берегу (°), направление «вглубь моря».
                           None = автоопределение по максимальному fetch.

        Возвращает dict с ключами
        -------------------------
        shore_normal_deg   : использованная нормаль к берегу
        CWEF_mean_Wm       : средний поток энергии на берег (главный показатель)
        CWEF_p50_Wm        : медиана (типичный шторм)
        CWEF_p90_Wm        : p90 (сильный шторм)
        CWEF_p99_Wm        : p99 (экстремальный шторм)
        CWEF_max_Wm        : максимум за весь ряд
        sector_df          : DataFrame с вкладом каждого из 16 румбов
        daily_df           : DataFrame с CWEF по каждому дню
        """
        dw = self.daily_waves()

        # Нормаль к берегу: берём направление максимального fetch
        if shore_normal_deg is None:
            shore_normal_deg = float(self._trace.idxmax())

        dirs      = dw["wind_direction"].to_numpy()
        delta     = np.abs(((dirs - shore_normal_deg + 180) % 360) - 180)
        cos_shore = np.maximum(np.cos(np.radians(delta)), 0.0)

        dw = dw.copy()
        dw["cos_shore"]   = cos_shore
        dw["CWEF_day_Wm"] = dw["WavePower_Wm"] * cos_shore

        # --- По 16 румбам ---
        LABELS = ["N","NNE","NE","ENE","E","ESE","SE","SSE",
                  "S","SSW","SW","WSW","W","WNW","NW","NNW"]
        ORDER  = {lab: i for i, lab in enumerate(LABELS)}
        idx    = (((dw["wind_direction"] + 11.25) % 360) // 22.5).astype(int) % 16
        dw["sector"] = [LABELS[i] for i in idx]

        total = len(dw)
        grp = dw.groupby("sector", observed=True)
        sec = pd.DataFrame({
            "n_days":          grp["CWEF_day_Wm"].count(),
            "Hs_mean":         grp["Hs_nearshore_m"].mean(),
            "Hs_p90":          grp["Hs_nearshore_m"].quantile(0.90),
            "CWEF_mean":       grp["CWEF_day_Wm"].mean(),
            "CWEF_p90":        grp["CWEF_day_Wm"].quantile(0.90),
            "CWEF_max":        grp["CWEF_day_Wm"].max(),
            "cos_shore_mean":  grp["cos_shore"].mean(),
        }).reset_index()
        sec["freq"]         = sec["n_days"] / total
        sec["CWEF_contrib"] = sec["freq"] * sec["CWEF_mean"]
        sec["pct_of_total"] = sec["CWEF_contrib"] / sec["CWEF_contrib"].sum() * 100
        sec["_o"] = sec["sector"].map(ORDER)
        sec = sec.sort_values("_o").drop(columns="_o").reset_index(drop=True)

        return {
            "shore_normal_deg": shore_normal_deg,
            "CWEF_mean_Wm":     round(float(dw["CWEF_day_Wm"].mean()), 2),
            "CWEF_p50_Wm":      round(float(dw["CWEF_day_Wm"].median()), 2),
            "CWEF_p90_Wm":      round(float(dw["CWEF_day_Wm"].quantile(0.90)), 2),
            "CWEF_p99_Wm":      round(float(dw["CWEF_day_Wm"].quantile(0.99)), 2),
            "CWEF_max_Wm":      round(float(dw["CWEF_day_Wm"].max()), 2),
            "sector_df":        sec,
            "daily_df":         dw[["date","year","wind_direction","Hs_nearshore_m",
                                    "Tp_s","cos_shore","CWEF_day_Wm"]].reset_index(drop=True),
        }


if __name__ == "__main__":
    import os
    from pathlib import Path

    def find_csv(name: str) -> str:
        base = Path(__file__).parent
        for root in [base, base / ".." / "..", Path(os.getcwd())]:
            p = (root / name).resolve()
            if p.exists():
                return str(p)
        raise FileNotFoundError(f"Файл {name!r} не найден")

    trace_path = find_csv("point_trace.csv")
    wind_path  = find_csv("all_wind_data.csv")

    # print(f"Trace  : {trace_path}")
    # print(f"Wind TS: {wind_path}")
    # print()
    #
    # # --- Базовый расчёт (км/ч → авто, без ограничений) ---
    # model = WaveClimateFromTimeSeries.from_csv(
    #     trace_path, wind_path,
    #     wind_unit="auto",       # автоматически определит км/ч
    #     overwater_factor=1.0,   # без поправки на суша→вода
    #     u_max_ms=None,          # без отсечки
    #     depth_m=None,           # без брейкинга
    # )
    # print("=== Без ограничений (глубокая вода) ===")
    # for k, v in model.summary().items():
    #     print(f"  {k:35s}: {v}")
    # print()
    #
    # # --- Реалистичный береговой вариант ---
    # model_shore = WaveClimateFromTimeSeries.from_csv(
    #     trace_path, wind_path,
    #     wind_unit="auto",
    #     overwater_factor=1.1,   # +10% для ветра над водой
    #     u_max_ms=28.0,          # отсечка на уровне сильного шторма
    #     depth_m=10.0,           # глубина у берега 10 м
    #     breaking_coeff=0.55,    # Hs_max = 5.5 м
    # )
    # print("=== Береговой вариант (depth=10м, u_max=28 м/с) ===")
    # for k, v in model_shore.summary().items():
    #     print(f"  {k:35s}: {v}")
    # print()
    # print("=== 16 румбов ===")
    # cols = ["sector","n_days","freq","Hs_mean","Hs_p90","Hs_max","Impact_Wm"]
    # print(model_shore.sector_summary()[cols].to_string(index=False))
    # print()
    # print("=== Квантили ===")
    # print(model_shore.hs_quantiles().to_string())

    model = WaveClimateFromTimeSeries.from_csv(
        "point_trace.csv", "all_wind_data.csv",
        wind_unit="auto", overwater_factor=1.1,
        u_max_ms=28.0, depth_m=10.0
    )

    # или с явной нормалью:
    result = model.cwef(shore_normal_deg=318)

    print(result["CWEF_mean_Wm"])  # главный показатель
    print(result["sector_df"])  # вклад по 16 румбам
    # print(result["daily_df"])  # ряд по дням

    print("Нормаль к берегу, °:", result["shore_normal_deg"])
    print("Средний CWEF, Вт/м:", result["CWEF_mean_Wm"])
    print("Медиана, Вт/м:", result["CWEF_p50_Wm"])
    print("p90, Вт/м:", result["CWEF_p90_Wm"])
    print("p99, Вт/м:", result["CWEF_p99_Wm"])
    print("Максимум, Вт/м:", result["CWEF_max_Wm"])
