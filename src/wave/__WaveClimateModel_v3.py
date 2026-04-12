from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

try:
    import rasterio
    from rasterio.crs import CRS
    from pyproj import Geod
    _RASTERIO_OK = True
except ImportError:
    _RASTERIO_OK = False


# ──────────────────────────────────────────────────────────────────────────────
#  Вспомогательный класс: профиль батиметрии по одному лучу
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class BathymetryProfile:
    """Профиль глубин (м, > 0 — под водой) вдоль одного луча.

    Атрибуты
    --------
    distances_m : ndarray
        Расстояния от точки расчёта (м), по возрастанию.
    depths_m : ndarray
        Глубины (м, положительные под водой, отрицательные — суша).
    azimuth_deg : float
        Азимут луча (0–360°).
    """

    distances_m: np.ndarray
    depths_m: np.ndarray
    azimuth_deg: float

    def deep_water_distance_m(self, min_depth: float = 50.0) -> float:
        """Расстояние до первой точки, где глубина ≥ min_depth (м)."""
        idx = np.where(self.depths_m >= min_depth)[0]
        return float(self.distances_m[idx[-1]]) if idx.size else float(self.distances_m[-1])

    def breaking_depth_m(
        self,
        Hs_offshore: float,
        breaking_coeff: float = 0.55,
        min_depth_m: float = 0.5,
    ) -> tuple[float, float]:
        """Итерационный поиск точки разрушения волны с учётом шоулинга.

        Алгоритм: идём от глубины к берегу, на каждом шаге вычисляем Hs с
        шоулингом (Green's law), проверяем критерий H ≥ γ·h.

        Возвращает (Hs_breaking_m, h_breaking_m).
        """
        # Глубокая вода — первая точка с максимальной глубиной
        h0 = float(np.nanmax(self.depths_m))
        h0 = max(h0, 1.0)

        Hs = Hs_offshore
        h_break = max(float(self.depths_m[self.depths_m > min_depth_m][-1])
                      if np.any(self.depths_m > min_depth_m) else min_depth_m,
                      min_depth_m)
        Hs_break = Hs

        # Идём с шагом от глубокой воды к мелководью (убывание h)
        sorted_idx = np.argsort(self.depths_m)[::-1]  # от глубокого к мелкому
        depths_sorted = self.depths_m[sorted_idx]
        h_prev = h0

        for h in depths_sorted:
            if h < min_depth_m:
                break
            # Green's law: Hs ∝ h^(-1/4)
            Hs_here = Hs_offshore * (h0 / h) ** 0.25
            if Hs_here >= breaking_coeff * h:
                h_break = float(h)
                Hs_break = float(breaking_coeff * h)
                break
            h_prev = h

        return Hs_break, h_break

    def shoaling_coefficient(self, h_target: float, h0: Optional[float] = None) -> float:
        """Коэффициент шоулинга Ks = (h0/h)^0.25 (Green's law).

        h_target : глубина в точке расчёта (м)
        h0       : глубина «глубокой воды»; если None — берётся max(depths_m)
        """
        if h0 is None:
            h0 = float(np.nanmax(self.depths_m))
        h0 = max(h0, 1e-3)
        h_target = max(h_target, 1e-3)
        return (h0 / h_target) ** 0.25

    def refraction_angle_deg(
        self,
        azimuth_wave_deg: float,
        shore_normal_deg: float,
        h_offshore: float = 50.0,
        h_nearshore: float = 5.0,
        g: float = 9.81,
        T: float = 8.0,
    ) -> float:
        """Оценка рефракции по закону Снеллиуса для мелководья.

        Возвращает скорректированный угол (в градусах) между направлением
        волны и нормалью к берегу после рефракции.
        """
        theta_in = float(np.deg2rad(abs(azimuth_wave_deg - shore_normal_deg)))
        # Фазовые скорости: C = sqrt(g*h) (мелководное приближение)
        C1 = np.sqrt(g * max(h_offshore, 1.0))
        C2 = np.sqrt(g * max(h_nearshore, 1.0))
        sin_out = np.clip(np.sin(theta_in) * C2 / C1, -1.0, 1.0)
        theta_out_rad = np.arcsin(sin_out)
        return float(np.rad2deg(theta_out_rad))


# ──────────────────────────────────────────────────────────────────────────────
#  Вспомогательный класс: читает GeoTIFF, строит профили по азимутам
# ──────────────────────────────────────────────────────────────────────────────

class BathymetryReader:
    """Читает GeoTIFF (GEBCO / EMODnet) и строит профили глубин по лучам.

    Параметры
    ---------
    tif_path : str
        Путь к файлу GeoTIFF с батиметрией.
    origin_lon : float
        Долгота точки расчёта (°).
    origin_lat : float
        Широта точки расчёта (°).
    max_radius_m : float
        Максимальная длина луча (м). По умолчанию 20 000 м (20 км).
    n_steps : int
        Количество точек вдоль каждого луча.
    sign_convention : str
        "negative_water" — в файле вода отрицательная (GEBCO),
        "positive_water" — вода положительная (EMODnet DTM mean).
    """

    def __init__(
        self,
        tif_path: str,
        origin_lon: float,
        origin_lat: float,
        max_radius_m: float = 20_000.0,
        n_steps: int = 200,
        sign_convention: str = "negative_water",
    ):
        if not _RASTERIO_OK:
            raise ImportError(
                "Для работы BathymetryReader требуются пакеты: rasterio, pyproj. "
                "Установите: pip install rasterio pyproj"
            )
        self.tif_path = tif_path
        self.origin_lon = origin_lon
        self.origin_lat = origin_lat
        self.max_radius_m = max_radius_m
        self.n_steps = n_steps
        self.sign_convention = sign_convention

        # Открываем файл и кэшируем данные
        with rasterio.open(tif_path) as src:
            self._data = src.read(1).astype(np.float32)
            self._data[self._data == src.nodata] = np.nan
            self._transform = src.transform
            self._crs = src.crs
            self._width = src.width
            self._height = src.height

        self._geod = Geod(ellps="WGS84")

    def _to_depth(self, raw: float) -> float:
        """Переводит значение растра в глубину (м, > 0 под водой)."""
        if self.sign_convention == "negative_water":
            return -float(raw)   # GEBCO: вода < 0 → глубина > 0
        else:
            return float(raw)    # EMODnet mean: вода > 0 → глубина > 0

    def _sample_point(self, lon: float, lat: float) -> float:
        """Возвращает глубину (м) в точке (lon, lat). NaN если вне растра."""
        col, row = ~self._transform * (lon, lat)
        col, row = int(round(col)), int(round(row))
        if 0 <= row < self._height and 0 <= col < self._width:
            raw = float(self._data[row, col])
            return np.nan if np.isnan(raw) else self._to_depth(raw)
        return np.nan

    def get_profile(self, azimuth_deg: float) -> BathymetryProfile:
        """Строит профиль глубин вдоль луча заданного азимута.

        Возвращает BathymetryProfile с расстояниями (м) и глубинами (м).
        """
        distances = np.linspace(0, self.max_radius_m, self.n_steps)
        depths = np.empty(self.n_steps)

        for i, dist in enumerate(distances):
            if dist == 0:
                depths[i] = self._sample_point(self.origin_lon, self.origin_lat)
                continue
            lon2, lat2, _ = self._geod.fwd(
                self.origin_lon, self.origin_lat,
                azimuth_deg, dist
            )
            depths[i] = self._sample_point(lon2, lat2)

        # Заполняем NaN интерполяцией
        mask = np.isnan(depths)
        if mask.any() and not mask.all():
            xp = np.where(~mask)[0]
            depths[mask] = np.interp(np.where(mask)[0], xp, depths[xp])

        return BathymetryProfile(
            distances_m=distances,
            depths_m=depths,
            azimuth_deg=float(azimuth_deg),
        )

    def get_depth_at_point(self) -> float:
        """Глубина непосредственно в точке расчёта (м)."""
        return self._sample_point(self.origin_lon, self.origin_lat)


# ──────────────────────────────────────────────────────────────────────────────
#  Основной класс WaveClimateModel v3 — с батиметрией
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class WaveClimateModel:
    """Расчёт климата волнового воздействия на точку берега.

    Входные данные
    --------------
    trace_df : pd.DataFrame
        Таблица трасс fetch: колонки «azimuth/direction» (°) и
        «distance/fetch» (м). Читается из point_trace.csv.
    wind_df : pd.DataFrame
        Роза ветров: колонки «direction» (°) и классы скорости.
        Читается из wind_rose_data.csv.
    bathymetry_path : str | None
        Путь к GeoTIFF-файлу батиметрии (GEBCO или EMODnet).
        Если None — батиметрия не используется (режим без трансформации).
    origin_lon, origin_lat : float
        Координаты точки расчёта (градусы). Обязательны при bathymetry_path ≠ None.
    bathy_radius_m : float
        Радиус луча батиметрии в метрах (по умолчанию 20 000).
    bathy_n_steps : int
        Число точек вдоль луча батиметрии.
    sign_convention : str
        "negative_water" (GEBCO: вода отрицательная) или
        "positive_water" (EMODnet DTM mean: вода положительная).
    depth_m : float
        Фиксированная глубина в точке (м) — используется ТОЛЬКО при
        bathymetry_path=None как запасной вариант.
    breaking_coeff : float
        Коэффициент γ_b для критерия разрушения H ≤ γ_b·h (обычно 0.55).
    overwater_factor : float
        Поправка скорости ветра над водой (обычно 1.1).
    rho_water : float
        Плотность воды (кг/м³).
    g : float
        Ускорение свободного падения (м/с²).
    """

    trace_df: pd.DataFrame
    wind_df: pd.DataFrame
    bathymetry_path: Optional[str] = None
    origin_lon: float = 0.0
    origin_lat: float = 0.0
    bathy_radius_m: float = 20_000.0
    bathy_n_steps: int = 200
    sign_convention: str = "negative_water"
    depth_m: float = 10.0
    breaking_coeff: float = 0.55
    overwater_factor: float = 1.1
    rho_water: float = 1025.0
    g: float = 9.81

    # Внутренние поля
    _speed_bins: pd.DataFrame = field(default=None, init=False, repr=False)
    _data: pd.DataFrame = field(default=None, init=False, repr=False)
    _bathy_reader: Optional[BathymetryReader] = field(default=None, init=False, repr=False)
    _profiles: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.trace_df = self._prepare_trace(self.trace_df.copy())
        self.wind_df = self._prepare_wind(self.wind_df.copy())
        self._speed_bins = self._infer_speed_bins(self.wind_df)
        self._data = self._merge_inputs()

        # Инициализируем ридер батиметрии, если файл задан
        if self.bathymetry_path and os.path.exists(self.bathymetry_path):
            self._bathy_reader = BathymetryReader(
                tif_path=self.bathymetry_path,
                origin_lon=self.origin_lon,
                origin_lat=self.origin_lat,
                max_radius_m=self.bathy_radius_m,
                n_steps=self.bathy_n_steps,
                sign_convention=self.sign_convention,
            )
            # Уточняем глубину в точке расчёта из файла
            h_from_tif = self._bathy_reader.get_depth_at_point()
            if not np.isnan(h_from_tif) and h_from_tif > 0:
                self.depth_m = h_from_tif

    # ── Альтернативный конструктор ────────────────────────────────────────────

    @classmethod
    def from_csv(
        cls,
        trace_csv: str,
        wind_csv: str,
        bathymetry_path: Optional[str] = None,
        origin_lon: float = 0.0,
        origin_lat: float = 0.0,
        **kwargs,
    ) -> "WaveClimateModel":
        """Создаёт модель из CSV-файлов.

        Параметры
        ---------
        trace_csv : str
            Путь к point_trace.csv.
        wind_csv : str
            Путь к wind_rose_data.csv.
        bathymetry_path : str | None
            Путь к GeoTIFF-файлу батиметрии (опционально).
        origin_lon, origin_lat : float
            Координаты точки расчёта (обязательны при bathymetry_path ≠ None).
        **kwargs
            Прочие параметры конструктора (depth_m, breaking_coeff и т.д.).
        """
        return cls(
            trace_df=pd.read_csv(trace_csv),
            wind_df=pd.read_csv(wind_csv),
            bathymetry_path=bathymetry_path,
            origin_lon=origin_lon,
            origin_lat=origin_lat,
            **kwargs,
        )

    # ── Вспомогательные статические методы ───────────────────────────────────

    @staticmethod
    def _norm_col(c: str) -> str:
        return re.sub(r"[-\s.]", "_", str(c).lower())

    @staticmethod
    def _clean_col_header(c: str) -> str:
        substitutions = {
            " ": " ", "–": "-", "—": "-",
            ",": ".", "−": "-", "–": "-",
        }
        s = str(c).strip()
        for k, v in substitutions.items():
            s = s.replace(k, v)
        if re.match(r"^-?\d", s):
            lo, hi = re.split(r"[-–—]", s.strip())
            return f"u{lo}_{hi}"
        if re.match(r"^\d+$", s.strip()):
            v = int(s.strip())
            return f"u{v}_{v + 5}"
        if "direction" in str(c).lower():
            return "direction"
        return re.sub(r"\s+", "_", s.strip().lower())

    def _prepare_trace(self, df: pd.DataFrame) -> pd.DataFrame:
        mapping = {self._norm_col(c): c for c in df.columns}
        az_col = (mapping.get("azimuth_deg") or mapping.get("azimuth")
                  or mapping.get("direction") or mapping.get("bearing"))
        dist_col = (mapping.get("distance") or mapping.get("distance_m")
                    or mapping.get("fetch") or mapping.get("fetch_m"))
        if az_col is None or dist_col is None:
            raise ValueError(
                f"Trace CSV: не найдены колонки азимута/дистанции. "
                f"Доступные колонки: {list(df.columns)}"
            )
        out = df[[az_col, dist_col]].copy()
        out.columns = ["direction", "fetch_m"]
        out["direction"] = (
            pd.to_numeric(out["direction"], errors="coerce")
            .round(0).fillna(0).astype(int) % 360
        )
        out["fetch_m"] = pd.to_numeric(out["fetch_m"], errors="coerce").fillna(0.0)
        out = out.groupby("direction", as_index=False)["fetch_m"].max()
        return out.sort_values("direction").reset_index(drop=True)

    def _prepare_wind(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.rename(columns={c: self._clean_col_header(c) for c in df.columns})
        if "direction" not in df.columns:
            df = df.rename(columns={df.columns[0]: "direction"})
        df["direction"] = (
            pd.to_numeric(df["direction"].astype(str).str.replace(",", "."),
                          errors="coerce")
            .round(0).fillna(-1).astype(int)
        )
        df = df[df["direction"] >= 0].copy()
        df["direction"] %= 360
        speed_cols = [c for c in df.columns if c != "direction"]
        for c in speed_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        df = df.groupby("direction", as_index=False).sum()
        return df.sort_values("direction").reset_index(drop=True)

    def _infer_speed_bins(self, df: pd.DataFrame) -> pd.DataFrame:
        speed_cols = [c for c in df.columns if c != "direction"]
        records = []
        for c in speed_cols:
            m = re.match(r"u(\d+\.?\d*)_(\d+\.?\d*)", c)
            if m:
                lo, hi = float(m.group(1)), float(m.group(2))
                records.append({"col": c, "u_lo": lo, "u_hi": hi, "u_mid": (lo + hi) / 2.0})
        if not records:
            raise ValueError(
                f"Не найдено ни одной колонки скорости ветра формата uX_Y. "
                f"Колонки: {speed_cols}"
            )
        bins = pd.DataFrame(records).sort_values("u_lo").reset_index(drop=True)
        return bins

    @property
    def speed_columns(self) -> list[str]:
        return self._speed_bins["col"].tolist()

    def _merge_inputs(self) -> pd.DataFrame:
        df = pd.merge(self.trace_df, self.wind_df, on="direction", how="outer").fillna(0.0)
        return df.sort_values("direction").reset_index(drop=True)

    # ── Ветровые моменты ──────────────────────────────────────────────────────

    def _expected_wind(self) -> pd.DataFrame:
        """Вычисляет E[U], E[U²], E[U³] и p_dir для каждого направления."""
        mids = self._speed_bins["u_mid"].to_numpy(dtype=float) * self.overwater_factor
        records = []
        for _, row in self._data.iterrows():
            p_raw = np.clip(row[self.speed_columns].to_numpy(dtype=float), 0.0, None)
            p_dir = float(p_raw.sum())
            p = p_raw / p_dir if p_dir > 1e-12 else np.zeros_like(p_raw)
            eu = float(np.sum(p * mids))
            eu2 = float(np.sum(p * mids ** 2))
            eu3 = float(np.sum(p * mids ** 3))
            records.append({
                "direction": int(row["direction"]),
                "fetch_m": float(row["fetch_m"]),
                "p_dir": p_dir,
                "EU": eu,
                "EU2": eu2,
                "EU3": eu3,
                "fetch_km": float(row["fetch_m"]) / 1000.0,
            })
        return pd.DataFrame(records)

    # ── SMB‑модель ────────────────────────────────────────────────────────────

    def _smb(
        self,
        U: np.ndarray,
        F: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """SMB‑формулы для глубокой воды.

        Hs = 0.283 · U²/g · tanh(0.53 · X^0.75)
        Tp = 7.54  · U/g  · tanh(0.833 · X^0.375)
        X  = g·F / U²   — безразмерный fetch
        """
        U = np.where(U < 0.5, 0.5, U)
        F = np.maximum(F, 0.0)
        X = self.g * F / U ** 2
        Hs = 0.283 * U ** 2 / self.g * np.tanh(0.53 * X ** 0.75)
        Tp = 7.54 * U / self.g * np.tanh(0.833 * X ** 0.375)
        return Hs, Tp

    # ── Батиметрическая трансформация ─────────────────────────────────────────

    def _get_profile(self, azimuth_deg: int) -> Optional[BathymetryProfile]:
        """Возвращает кэшированный профиль или строит новый."""
        if self._bathy_reader is None:
            return None
        if azimuth_deg not in self._profiles:
            self._profiles[azimuth_deg] = self._bathy_reader.get_profile(azimuth_deg)
        return self._profiles[azimuth_deg]

    def _apply_bathymetry(
        self,
        azimuth_deg: int,
        Hs_offshore: float,
        Tp: float,
    ) -> tuple[float, float, float, float]:
        """Применяет батиметрическую трансформацию к одному направлению.

        Возвращает:
            Hs_nearshore : float — Hs у берега (м)
            Ks           : float — коэффициент шоулинга
            h_break_m    : float — глубина разрушения (м)
            angle_refracted_deg : float — угол между волной и нормалью к берегу после рефракции (°)
        """
        profile = self._get_profile(azimuth_deg)
        if profile is None:
            # Без батиметрии — старая логика: только ограничение по глубине
            Hs_lim = float(np.minimum(Hs_offshore, self.breaking_coeff * self.depth_m))
            return Hs_lim, 1.0, self.depth_m, float(abs(azimuth_deg - self._shore_normal))

        # Глубина в точке расчёта (первый элемент профиля)
        h_point = float(profile.depths_m[0])
        if np.isnan(h_point) or h_point <= 0:
            h_point = self.depth_m

        # Шоулинг
        h_deep = float(np.nanmax(profile.depths_m))
        Ks = profile.shoaling_coefficient(h_point, h0=h_deep)
        Hs_shoaled = Hs_offshore * Ks

        # Breaking
        Hs_break, h_break = profile.breaking_depth_m(
            Hs_shoaled, self.breaking_coeff
        )

        # Рефракция — средняя глубина на шельфе как h_offshore
        depths_positive = profile.depths_m[profile.depths_m > 0]
        h_mid = float(np.nanmedian(depths_positive)) if depths_positive.size else h_deep
        angle_refracted = profile.refraction_angle_deg(
            azimuth_wave_deg=float(azimuth_deg),
            shore_normal_deg=self._shore_normal,
            h_offshore=h_deep,
            h_nearshore=h_point,
            g=self.g,
            T=Tp,
        )

        return Hs_break, Ks, h_break, angle_refracted

    # ── Направление нормали к берегу ─────────────────────────────────────────

    def _estimate_shore_normal(self, window: int = 11) -> float:
        """Оценивает нормаль к берегу по максимуму сглаженного fetch."""
        df = self.trace_df.sort_values("direction").reset_index(drop=True)
        fetch = df["fetch_m"].to_numpy(dtype=float)
        dirs = df["direction"].to_numpy()
        smooth = (
            pd.Series(fetch)
            .rolling(window=window, center=True, min_periods=1)
            .mean()
            .to_numpy()
        )
        idx = int(np.argmax(smooth))
        return float(dirs[idx % len(dirs)])

    # ── Основной расчёт ───────────────────────────────────────────────────────

    def calculate(self) -> pd.DataFrame:
        """Основной расчёт по всем направлениям.

        Возвращает DataFrame с колонками:
            direction, fetch_m, fetch_km, p_dir, EU, EU2, EU3,
            Hs_offshore_m, Hs_nearshore_m, Tp_s, Ks,
            h_breaking_m, angle_refracted_deg, cos_shore,
            WavePower_Wm, ImpactWm, WEI, SEI, CWI
        """
        self._shore_normal = self._estimate_shore_normal()
        base = self._expected_wind()

        U = base["EU"].to_numpy()
        F = base["fetch_m"].to_numpy()

        Hs_off, Tp = self._smb(U, F)

        rows = []
        for i, row in base.iterrows():
            az = int(row["direction"])
            Hs_near, Ks, h_br, ang_ref = self._apply_bathymetry(
                az, float(Hs_off[i]), float(Tp[i])
            )

            # Косинусный множитель: угол между направлением волны и нормалью берега
            if self._bathy_reader is not None:
                cos_shore = float(np.clip(np.cos(np.deg2rad(ang_ref)), 0.0, None))
            else:
                delta = abs(az - self._shore_normal + 180) % 360 - 180
                cos_shore = float(np.clip(np.cos(np.deg2rad(delta)), 0.0, None))

            # Мощность волны P = ρ·g²·Hs²·Tp / (64π)
            wave_power = (
                self.rho_water * self.g ** 2
                * Hs_near ** 2 * float(Tp[i])
                / (64.0 * np.pi)
            )
            impact = float(row["p_dir"]) * wave_power * cos_shore

            rows.append({
                "direction": az,
                "fetch_m": float(row["fetch_m"]),
                "fetch_km": float(row["fetch_km"]),
                "p_dir": float(row["p_dir"]),
                "EU": float(row["EU"]),
                "EU2": float(row["EU2"]),
                "EU3": float(row["EU3"]),
                "Hs_offshore_m": float(Hs_off[i]),
                "Hs_nearshore_m": Hs_near,
                "Tp_s": float(Tp[i]),
                "Ks": Ks,
                "h_breaking_m": h_br,
                "angle_refracted_deg": ang_ref,
                "cos_shore": cos_shore,
                "WavePower_Wm": wave_power,
                "ImpactWm": impact,
                "WEI": float(row["EU3"]) * float(row["fetch_m"]),
                "SEI": float(row["EU2"]) * float(row["fetch_m"]),
                "CWI": float(row["p_dir"]) * float(row["EU2"]) * float(row["fetch_m"]),
            })

        return pd.DataFrame(rows)

    # ── Публичные методы анализа ─────────────────────────────────────────────

    def mean_conditions(self) -> dict:
        """Средневзвешенные (по p_dir) условия волнения."""
        df = self.calculate()
        w = df["p_dir"].to_numpy()
        W = w.sum()
        if W < 1e-12:
            return {"mean_Hs_m": 0.0, "mean_Tp_s": 0.0,
                    "mean_power_Wm": 0.0, "total_impact_Wm": 0.0}
        return {
            "mean_Hs_m": float(np.average(df["Hs_nearshore_m"], weights=w)),
            "mean_Tp_s": float(np.average(df["Tp_s"], weights=w)),
            "mean_power_Wm": float(np.average(df["WavePower_Wm"], weights=w)),
            "total_impact_Wm": float(df["ImpactWm"].sum()),
        }

    def top_directions(
        self,
        metric: str = "ImpactWm",
        n: int = 10,
    ) -> pd.DataFrame:
        """Топ-N направлений по выбранной метрике."""
        df = self.calculate()
        if metric not in df.columns:
            raise ValueError(f"Метрика '{metric}' не найдена. Доступные: {list(df.columns)}")
        return df.nlargest(n, metric).reset_index(drop=True)

    SECTOR_LABELS = [
        "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
    ]

    def sector_summary(
        self,
        metric: str = "ImpactWm",
        agg: str = "sum",
    ) -> pd.DataFrame:
        """Сводная таблица по 16 румбам."""
        df = self.calculate().copy()
        if metric not in df.columns:
            raise ValueError(f"Метрика '{metric}' не найдена. Доступные: {list(df.columns)}")
        idx = ((df["direction"] + 11.25) / 22.5).astype(int) % 16
        df["sector"] = [self.SECTOR_LABELS[i] for i in idx]
        order = {lab: i for i, lab in enumerate(self.SECTOR_LABELS)}
        out = df.groupby("sector", as_index=False).agg(
            **{metric: (metric, agg), "fetch_m": ("fetch_m", "mean"),
               "EU": ("EU", "mean"), "Hs_nearshore_m": ("Hs_nearshore_m", "mean"),
               "Tp_s": ("Tp_s", "mean"), "n_obs": ("direction", "count")}
        )
        out["o"] = out["sector"].map(order)
        return out.sort_values("o").drop(columns="o").reset_index(drop=True)

    def bathy_summary(self) -> Optional[pd.DataFrame]:
        """Батиметрические параметры по каждому направлению.

        Возвращает None, если батиметрия не подключена.
        """
        if self._bathy_reader is None:
            return None
        return self.calculate()[[
            "direction", "fetch_km", "Hs_offshore_m",
            "Hs_nearshore_m", "Ks", "h_breaking_m",
            "angle_refracted_deg", "cos_shore",
        ]]


# ──────────────────────────────────────────────────────────────────────────────
#  Пример использования
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    def _find_csv(name: str) -> str:
        BASE = os.path.dirname(os.path.abspath(__file__))
        for root in [BASE, os.path.join(BASE, "..", ".."), os.getcwd()]:
            p = os.path.join(root, name)
            if os.path.exists(p):
                return os.path.abspath(p)
        raise FileNotFoundError(f"Файл {name!r} не найден")

    trace_path = _find_csv("point_trace.csv")
    wind_path  = _find_csv("wind_rose_data.csv")
    print(f"trace : {trace_path}")
    print(f"wind  : {wind_path}")

    # ── Вариант 1: без батиметрии (как раньше) ────────────────────────────────
    model_no_bathy = WaveClimateModel.from_csv(trace_path, wind_path)
    print("\n=== Без батиметрии ===")
    df_nb = model_no_bathy.calculate()
    print(df_nb[["direction", "fetch_km", "Hs_offshore_m",
                 "Hs_nearshore_m", "Tp_s", "ImpactWm"]].head(10).to_string(index=False))

    # ── Вариант 2: с батиметрией ──────────────────────────────────────────────
    BATHY_FILE = "E8_2024.tif"   # путь к вашему GeoTIFF

    ORIGIN_LAT = 44.6705683
    ORIGIN_LON = 37.80218

    if os.path.exists(BATHY_FILE):
        model_bathy = WaveClimateModel.from_csv(
            trace_path, wind_path,
            bathymetry_path=BATHY_FILE,
            origin_lon=ORIGIN_LON,
            origin_lat=ORIGIN_LAT,
            bathy_radius_m=15_000.0,     # 15 км вдоль каждого луча
            bathy_n_steps=150,
            # sign_convention="positive_water",  # EMODnet: вода положительная
            breaking_coeff=0.55,
            overwater_factor=1.1,
        )

        print("\n=== С батиметрией ===")
        df_b = model_bathy.calculate()
        show_cols = [
            "direction", "fetch_km", "EU",
            "Hs_offshore_m", "Hs_nearshore_m", "Ks",
            "h_breaking_m", "angle_refracted_deg", "Tp_s", "ImpactWm",
        ]
        print(df_b[show_cols].head(10).to_string(index=False))

        print("\n--- Средние условия ---")
        for k, v in model_bathy.mean_conditions().items():
            print(f"  {k}: {v:.4f}")

        print("\n--- Топ-10 направлений (ImpactWm) ---")
        print(model_bathy.top_directions("ImpactWm", 10)[show_cols].to_string(index=False))

        print("\n--- Сводка по секторам ---")
        print(model_bathy.sector_summary("ImpactWm", "sum").to_string(index=False))

        print("\n--- Батиметрические параметры (10 строк) ---")
        print(model_bathy.bathy_summary().head(10).to_string(index=False))

    else:
        print(f"\nФайл {BATHY_FILE!r} не найден — запустите download_emodnet_bathymetry()")
        print("Используйте модель без батиметрии (Вариант 1).")
