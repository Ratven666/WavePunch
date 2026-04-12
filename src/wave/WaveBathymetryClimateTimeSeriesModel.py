from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

try:
    import rasterio
    from pyproj import Geod
    _RASTERIO_OK = True
except ImportError:
    _RASTERIO_OK = False

try:
    from __WaveClimateModel_v3 import BathymetryReader
    _BATHY_OK = True
except ImportError:
    _BATHY_OK = False


# ──────────────────────────────────────────────────────────────────────────────
#  WaveClimateTimeSeriesModel v2
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class WaveClimateTimeSeriesModel:
    """Модель климата волнового воздействия по суточному ряду ветра.

    Входные данные
    --------------
    trace_df : DataFrame
        point_trace.csv — колонки direction (°) и fetch_m.
    wind_ts_df : DataFrame
        all_wind_data.csv — суточный ряд: date, wind_speed_10m_max (км/ч),
        wind_direction_10m_dominant (°).
    bathymetry_path : str | None
        GeoTIFF батиметрии (GEBCO или EMODnet). Опционально.
    origin_lon, origin_lat : float
        Координаты точки расчёта — нужны при bathymetry_path.
    shore_normal_deg : float | None
        Нормаль к берегу (°). Если None — определяется автоматически
        по направлению максимального fetch.
    bathy_radius_m : float
        Радиус луча батиметрии (м).
    bathy_n_steps : int
        Число точек вдоль каждого луча.
    sign_convention : str
        "positive_water" (EMODnet) или "negative_water" (GEBCO).
    breaking_coeff : float
        Коэффициент γ_b критерия разрушения волны H ≤ γ_b·h.
    overwater_factor : float
        Поправка скорости ветра над водой (обычно 1.1).
    rho_water : float
        Плотность воды (кг/м³).
    g : float
        Ускорение свободного падения (м/с²).
    """

    trace_df: pd.DataFrame
    wind_ts_df: pd.DataFrame
    bathymetry_path: Optional[str] = None
    origin_lon: float = 0.0
    origin_lat: float = 0.0
    shore_normal_deg: Optional[float] = None   # если None — считается автоматически
    bathy_radius_m: float = 20_000.0
    bathy_n_steps: int = 200
    sign_convention: str = "positive_water"
    breaking_coeff: float = 0.55
    overwater_factor: float = 1.1
    rho_water: float = 1025.0
    g: float = 9.81

    _bathy_reader: Optional[object] = field(default=None, init=False, repr=False)
    _shore_normal: float = field(default=0.0, init=False, repr=False)
    _fetch_lookup: dict = field(default_factory=dict, init=False, repr=False)
    _profile_cache: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.trace_df = self._prepare_trace(self.trace_df.copy())
        self.wind_ts_df = self._prepare_wind_ts(self.wind_ts_df.copy())

        # кэш fetch по направлению
        self._fetch_lookup = dict(zip(
            self.trace_df["direction"].astype(int),
            self.trace_df["fetch_m"].astype(float),
        ))

        # нормаль к берегу
        if self.shore_normal_deg is not None:
            self._shore_normal = float(self.shore_normal_deg)
        else:
            self._shore_normal = self._auto_shore_normal()

        # батиметрия
        if self.bathymetry_path and os.path.exists(self.bathymetry_path):
            if not _RASTERIO_OK or not _BATHY_OK:
                raise ImportError("Для батиметрии нужны rasterio, pyproj и __WaveClimateModel_v3.py")
            self._bathy_reader = BathymetryReader(
                tif_path=self.bathymetry_path,
                origin_lon=self.origin_lon,
                origin_lat=self.origin_lat,
                max_radius_m=self.bathy_radius_m,
                n_steps=self.bathy_n_steps,
                sign_convention=self.sign_convention,
            )

    # ── Конструктор из CSV ───────────────────────────────────────────────────

    @classmethod
    def from_csv(
        cls,
        trace_csv: str,
        wind_ts_csv: str,
        bathymetry_path: Optional[str] = None,
        origin_lon: float = 0.0,
        origin_lat: float = 0.0,
        **kwargs,
    ) -> "WaveClimateTimeSeriesModel":
        return cls(
            trace_df=pd.read_csv(trace_csv),
            wind_ts_df=pd.read_csv(wind_ts_csv),
            bathymetry_path=bathymetry_path,
            origin_lon=origin_lon,
            origin_lat=origin_lat,
            **kwargs,
        )

    # ── Подготовка входов ────────────────────────────────────────────────────

    @staticmethod
    def _prepare_trace(df: pd.DataFrame) -> pd.DataFrame:
        cols = {c.lower().replace(" ", "_"): c for c in df.columns}
        az = cols.get("direction") or cols.get("azimuth") or cols.get("azimuth_deg")
        dist = cols.get("fetch_m") or cols.get("distance_m") or cols.get("distance")
        if az is None or dist is None:
            raise ValueError(f"Trace: нужны direction и fetch_m, есть {list(df.columns)}")
        out = df[[az, dist]].copy()
        out.columns = ["direction", "fetch_m"]
        out["direction"] = (
            pd.to_numeric(out["direction"], errors="coerce")
            .round().fillna(0).astype(int) % 360
        )
        out["fetch_m"] = pd.to_numeric(out["fetch_m"], errors="coerce").fillna(0.0)
        return out.groupby("direction", as_index=False)["fetch_m"].max().sort_values("direction")

    @staticmethod
    def _prepare_wind_ts(df: pd.DataFrame) -> pd.DataFrame:
        lower = {c.lower(): c for c in df.columns}
        c_date = lower.get("date")
        c_ws = lower.get("wind_speed_10m_max")
        c_dir = lower.get("wind_direction_10m_dominant")
        if not all([c_date, c_ws, c_dir]):
            raise ValueError(
                f"all_wind_data: нужны date, wind_speed_10m_max, "
                f"wind_direction_10m_dominant. Есть: {list(df.columns)}"
            )
        out = df[[c_date, c_ws, c_dir]].copy()
        out.columns = ["date", "ws_kmh", "direction"]
        out["date"] = pd.to_datetime(out["date"])
        out["ws_kmh"] = pd.to_numeric(out["ws_kmh"], errors="coerce").fillna(0.0)
        out["direction"] = (
            pd.to_numeric(out["direction"], errors="coerce")
            .round().fillna(np.nan)
        )
        out = out.dropna(subset=["direction"]).copy()
        out["direction"] = out["direction"].astype(int) % 360
        return out.sort_values("date").reset_index(drop=True)

    # ── Нормаль к берегу ─────────────────────────────────────────────────────

    def _auto_shore_normal(self, window: int = 11) -> float:
        """Нормаль к берегу — направление максимального сглаженного fetch."""
        df = self.trace_df.sort_values("direction")
        fetch = df["fetch_m"].to_numpy(dtype=float)
        dirs = df["direction"].to_numpy()
        smooth = pd.Series(fetch).rolling(window=window, center=True, min_periods=1).mean().to_numpy()
        idx = int(np.argmax(smooth))
        return float(dirs[idx])

    # ── Fetch по направлению ─────────────────────────────────────────────────

    def _get_fetch(self, direction: int) -> float:
        if direction in self._fetch_lookup:
            return self._fetch_lookup[direction]
        dirs = np.array(list(self._fetch_lookup.keys()))
        idx = int(np.abs(dirs - direction).argmin())
        return float(self._fetch_lookup[dirs[idx]])

    # ── SMB ──────────────────────────────────────────────────────────────────

    def _smb(self, U: float, F: float) -> tuple[float, float]:
        """SMB: Hs (м), Tp (с). U в м/с, F в м."""
        U = max(U, 0.5)
        F = max(F, 1.0)
        X = self.g * F / U ** 2
        Hs = 0.283 * U ** 2 / self.g * np.tanh(0.53 * X ** 0.75)
        Tp = 7.54 * U / self.g * np.tanh(0.833 * X ** 0.375)
        return float(Hs), float(Tp)

    # ── Батиметрическая трансформация ─────────────────────────────────────────

    def _bathy_correction(
        self, direction: int, Hs_off: float, Tp: float
    ) -> tuple[float, float, float, float]:
        """Возвращает (Hs_near, Ks, h_break, cos_refracted).

        cos_refracted — cos угла между скорректированным направлением
        волны (рефракция) и нормалью к берегу.
        """
        if self._bathy_reader is None:
            # без батиметрии: ограничение по фиксированной глубине 10 м
            h = 10.0
            Hs_near = min(Hs_off, self.breaking_coeff * h)
            # косинус без рефракции
            delta = ((direction - self._shore_normal + 180) % 360) - 180
            cos_s = float(np.clip(np.cos(np.deg2rad(delta)), 0.0, None))
            return Hs_near, 1.0, h, cos_s

        if direction not in self._profile_cache:
            self._profile_cache[direction] = self._bathy_reader.get_profile(direction)
        profile = self._profile_cache[direction]
        depths = profile.depths_m
        valid = depths[np.isfinite(depths) & (depths > 0)]

        if valid.size == 0:
            h = 10.0
            Hs_near = min(Hs_off, self.breaking_coeff * h)
            delta = ((direction - self._shore_normal + 180) % 360) - 180
            cos_s = float(np.clip(np.cos(np.deg2rad(delta)), 0.0, None))
            return Hs_near, 1.0, h, cos_s

        h_deep = float(np.nanmax(valid))
        h_point = float(depths[0]) if (np.isfinite(depths[0]) and depths[0] > 0) else float(valid[0])

        # Шоулинг (Green's law)
        Ks = (h_deep / max(h_point, 0.1)) ** 0.25
        Hs_shoaled = Hs_off * Ks

        # Breaking — проходим от глубокой воды к мелкой
        Hs_break = Hs_shoaled
        h_break = h_point
        for h in np.sort(valid)[::-1]:
            H_here = Hs_off * (h_deep / h) ** 0.25
            if H_here >= self.breaking_coeff * h:
                Hs_break = self.breaking_coeff * h
                h_break = float(h)
                break

        # ── Рефракция по закону Снеллиуса ────────────────────────────────────
        # θ_in — угол волны к нормали берега в глубокой воде
        # C = sqrt(g·h) (мелководное приближение)
        delta_in = ((direction - self._shore_normal + 180) % 360) - 180
        theta_in = np.deg2rad(abs(delta_in))
        C1 = np.sqrt(self.g * h_deep)
        C2 = np.sqrt(self.g * max(h_point, 0.1))
        sin_out = np.clip(np.sin(theta_in) * C2 / C1, -1.0, 1.0)
        theta_out = np.arcsin(sin_out)          # скорректированный угол
        cos_refracted = float(np.clip(np.cos(theta_out), 0.0, None))

        return float(Hs_break), float(Ks), float(h_break), cos_refracted

    # ── Основной суточный расчёт ─────────────────────────────────────────────

    def calculate_daily(self) -> pd.DataFrame:
        """Расчёт Hs, Tp, мощности волны и CWEF для каждого дня.

        Ключевые колонки результата
        ---------------------------
        date              : дата
        direction         : господствующее направление ветра (°)
        U10_ms            : скорость ветра (м/с, с поправкой над водой)
        fetch_m           : fetch для данного направления (м)
        Hs_offshore_m     : Hs в глубокой воде по SMB (м)
        Hs_nearshore_m    : Hs у берега (shoaling + breaking) (м)
        Tp_s              : пиковый период (с)
        Ks                : коэффициент шоулинга
        h_breaking_m      : глубина разрушения волны (м)
        WavePower_Wm      : мощность волны P = ρg²Hs²Tp/(64π) (Вт/м)
        cos_shore         : cos(θ) угла прихода волны к нормали берега
                            (с учётом рефракции, если есть батиметрия)
        CWEF_Wm           : климатически взвешенный поток энергии
                            CWEF = P × cos(θ) (Вт/м)
                            Для годовой/многолетней статистики используйте
                            sum(CWEF_Wm) или mean(CWEF_Wm).
        """
        records = []
        for _, row in self.wind_ts_df.iterrows():
            U_kmh = float(row["ws_kmh"])
            if U_kmh <= 0.1:
                continue
            U_ms = U_kmh / 3.6 * self.overwater_factor
            direction = int(row["direction"])
            F = self._get_fetch(direction)

            Hs_off, Tp = self._smb(U_ms, F)
            Hs_near, Ks, h_break, cos_shore = self._bathy_correction(
                direction, Hs_off, Tp
            )

            # P = ρ·g²·Hs²·Tp / (64π)
            P = self.rho_water * self.g ** 2 * Hs_near ** 2 * Tp / (64.0 * np.pi)

            # CWEF — реальный поток энергии на нормаль берега за данный день
            CWEF = P * cos_shore

            records.append({
                "date": row["date"],
                "direction": direction,
                "fetch_m": F,
                "U10_ms": round(U_ms, 3),
                "Hs_offshore_m": round(Hs_off, 4),
                "Hs_nearshore_m": round(Hs_near, 4),
                "Tp_s": round(Tp, 4),
                "Ks": round(Ks, 4),
                "h_breaking_m": round(h_break, 3),
                "WavePower_Wm": round(P, 3),
                "cos_shore": round(cos_shore, 4),
                "CWEF_Wm": round(CWEF, 3),
            })

        return pd.DataFrame(records)

    # ── Статистика CWEF ──────────────────────────────────────────────────────

    def cwef_stats(self, daily: Optional[pd.DataFrame] = None) -> dict:
        """Полная статистика CWEF (Вт/м) по всему ряду.

        Параметры
        ---------
        daily : DataFrame | None
            Если передан — используется; иначе вызывается calculate_daily().

        Возвращает dict с ключами:
          mean, median, std, p75, p90, p95, p99, max,
          n_days, n_storm_days (CWEF > p90),
          total_energy_MJm (сумма × 86400 / 1e6),
          shore_normal_deg.
        """
        if daily is None:
            daily = self.calculate_daily()
        c = daily["CWEF_Wm"]
        n = len(c)
        return {
            "shore_normal_deg": round(self._shore_normal, 1),
            "mean_Wm": round(float(c.mean()), 2),
            "median_Wm": round(float(c.median()), 2),
            "std_Wm": round(float(c.std()), 2),
            "p75_Wm": round(float(c.quantile(0.75)), 2),
            "p90_Wm": round(float(c.quantile(0.90)), 2),
            "p95_Wm": round(float(c.quantile(0.95)), 2),
            "p99_Wm": round(float(c.quantile(0.99)), 2),
            "max_Wm": round(float(c.max()), 2),
            "n_days": n,
            "n_storm_days_p90": int((c > c.quantile(0.90)).sum()),
            "total_energy_MJm": round(float(c.sum() * 86400 / 1e6), 1),
        }

    def cwef_by_direction(self, daily: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Средний CWEF (Вт/м) и суммарный CWEF по каждому направлению (°)."""
        if daily is None:
            daily = self.calculate_daily()
        out = (
            daily.groupby("direction", as_index=False)
            .agg(
                mean_CWEF_Wm=("CWEF_Wm", "mean"),
                sum_CWEF_Wm=("CWEF_Wm", "sum"),
                mean_Hs_near=("Hs_nearshore_m", "mean"),
                max_Hs_near=("Hs_nearshore_m", "max"),
                n_days=("CWEF_Wm", "count"),
            )
            .sort_values("sum_CWEF_Wm", ascending=False)
            .reset_index(drop=True)
        )
        return out

    SECTOR_LABELS = [
        "N","NNE","NE","ENE","E","ESE","SE","SSE",
        "S","SSW","SW","WSW","W","WNW","NW","NNW",
    ]

    def cwef_by_sector(self, daily: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Суммарный и средний CWEF (Вт/м) по 16 румбам."""
        if daily is None:
            daily = self.calculate_daily()
        df = daily.copy()
        df["sector"] = [
            self.SECTOR_LABELS[int((d + 11.25) / 22.5) % 16]
            for d in df["direction"]
        ]
        order = {lab: i for i, lab in enumerate(self.SECTOR_LABELS)}
        out = (
            df.groupby("sector", as_index=False)
            .agg(
                sum_CWEF_Wm=("CWEF_Wm", "sum"),
                mean_CWEF_Wm=("CWEF_Wm", "mean"),
                mean_Hs_near=("Hs_nearshore_m", "mean"),
                max_Hs_near=("Hs_nearshore_m", "max"),
                mean_cos_shore=("cos_shore", "mean"),
                n_days=("CWEF_Wm", "count"),
            )
        )
        out["o"] = out["sector"].map(order)
        return out.sort_values("o").drop(columns="o").reset_index(drop=True)

    def annual_extremes(self, daily: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Годовые максимумы Hs и CWEF."""
        if daily is None:
            daily = self.calculate_daily()
        df = daily.copy()
        df["year"] = df["date"].dt.year
        return df.groupby("year", as_index=False).agg(
            Hs_max_m=("Hs_nearshore_m", "max"),
            CWEF_max_Wm=("CWEF_Wm", "max"),
            mean_CWEF_Wm=("CWEF_Wm", "mean"),
        )


# ──────────────────────────────────────────────────────────────────────────────
#  Пример
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    BASE = os.path.dirname(os.path.abspath(__file__))

    def _find(name: str) -> str:
        for root in [BASE, os.path.join(BASE, "..", ".."), os.getcwd()]:
            p = os.path.join(root, name)
            if os.path.exists(p):
                return os.path.abspath(p)
        raise FileNotFoundError(name)

    trace_path  = _find("point_trace.csv")
    wind_path   = _find("all_wind_data.csv")
    BATHY_FILE = "E8_2024.tif"  # поменяйте на свой файл
    ORIGIN_LAT = 44.6705683
    ORIGIN_LON = 37.80218

    print("trace  :", trace_path)
    print("wind_ts:", wind_path)

    if os.path.exists(BATHY_FILE):
        model = WaveClimateTimeSeriesModel.from_csv(
            trace_csv=trace_path,
            wind_ts_csv=wind_path,
            bathymetry_path=BATHY_FILE,
            origin_lon=ORIGIN_LON,
            origin_lat=ORIGIN_LAT,
            bathy_radius_m=15_000.0,
            bathy_n_steps=150,
            sign_convention="positive_water",
        )
        print("Режим: с батиметрией")
    else:
        model = WaveClimateTimeSeriesModel.from_csv(
            trace_csv=trace_path,
            wind_ts_csv=wind_path,
        )
        print("Режим: без батиметрии")

    print(f"Нормаль к берегу: {model._shore_normal:.1f}°")

    # вычисляем один раз
    daily = model.calculate_daily()

    print(f"\nПервые 5 дней ({len(daily)} всего):")
    print(daily[["date","direction","U10_ms","Hs_nearshore_m",
                 "Tp_s","cos_shore","CWEF_Wm"]].head().to_string(index=False))

    print("\n─── Статистика CWEF (Вт/м) ──────────────────────────────────────")
    for k, v in model.cwef_stats(daily).items():
        print(f"  {k:<30}: {v}")

    print("\n─── CWEF по 16 румбам ────────────────────────────────────────────")
    print(model.cwef_by_sector(daily).to_string(index=False))

    print("\n─── Годовые экстремы (первые 10) ─────────────────────────────────")
    print(model.annual_extremes(daily).head(10).to_string(index=False))

    print("\n─── Топ-10 направлений по суммарному CWEF ────────────────────────")
    print(model.cwef_by_direction(daily).head(10).to_string(index=False))
