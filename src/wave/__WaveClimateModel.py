from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import re
import numpy as np
import pandas as pd


@dataclass
class WaveClimateModel:
    """
    Климатическая модель волнового воздействия на береговую точку.

    Параметры
    ----------
    trace_df    : DataFrame с колонками азимута и fetch (расстояния до берега)
    wind_df     : DataFrame с розой ветров (направление + доли времени по скоростным классам)
    rho_water   : плотность воды, кг/м³
    g           : ускорение свободного падения, м/с²
    """
    trace_df: pd.DataFrame
    wind_df: pd.DataFrame
    rho_water: float = 1025.0
    g: float = 9.81

    # инициализируются в __post_init__
    speed_bins: pd.DataFrame = field(default=None, init=False, repr=False)
    data: pd.DataFrame = field(default=None, init=False, repr=False)

    def __post_init__(self):
        self.trace_df = self._prepare_trace(self.trace_df.copy())
        self.wind_df  = self._prepare_wind(self.wind_df.copy())
        self.speed_bins = self._infer_speed_bins(self.wind_df)
        self.data = self._merge_inputs()

    # ------------------------------------------------------------------ #
    #  Фабричный метод                                                     #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_csv(cls, trace_csv: str, wind_csv: str, **kwargs) -> "WaveClimateModel":
        return cls(
            trace_df=pd.read_csv(trace_csv),
            wind_df=pd.read_csv(wind_csv),
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    #  Подготовка trace                                                    #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _norm_colname(c: str) -> str:
        """Приводит имя колонки к нижнему регистру без _, -, ° и пробелов."""
        return re.sub(r"[_\-\s°]", "", str(c)).lower()

    def _prepare_trace(self, df: pd.DataFrame) -> pd.DataFrame:
        mapping = {self._norm_colname(c): c for c in df.columns}

        az_col = (
            mapping.get("azimuthdeg")
            or mapping.get("azimuth")
            or mapping.get("direction")
            or mapping.get("bearing")
        )
        dist_col = (
            mapping.get("distance")
            or mapping.get("distancem")
            or mapping.get("fetch")
            or mapping.get("fetchm")
        )

        if az_col is None or dist_col is None:
            raise ValueError(
                f"Trace CSV: не найдены колонки азимута/расстояния.\n"
                f"Доступные колонки: {list(df.columns)}"
            )

        out = df[[az_col, dist_col]].copy()
        out.columns = ["direction", "fetch_m"]
        out["direction"] = np.mod(pd.to_numeric(out["direction"], errors="coerce").round().fillna(0), 360).astype(int)
        out["fetch_m"]   = pd.to_numeric(out["fetch_m"], errors="coerce").fillna(0.0)
        out = out.groupby("direction", as_index=False)["fetch_m"].max()
        return out.sort_values("direction").reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Подготовка розы ветров                                              #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _clean_col_header(c: str) -> str:
        """
        Нормализует имена скоростных классов, например:
          "0–5"   → "u_0_5"
          "5–10"  → "u_5_10"
          "≥55"   → "u_55_60"
          "55+"   → "u_55_60"
          "direction" → "direction"
        """
        s = (
            str(c).strip()
            .replace("–", "-")   # длинное тире
            .replace("—", "-")   # EM dash
            .replace("≥", "")
            .replace(">=", "")
            .replace(">", "")
            .replace("+", "")
            .replace("°", "")
        )
        if re.match(r"^\s*\d+\s*-\s*\d+\s*$", s):
            lo, hi = re.split(r"\s*-\s*", s.strip())
            return f"u_{lo}_{hi}"
        if re.match(r"^\s*\d+\s*$", s.strip()):
            v = int(s.strip())
            return f"u_{v}_{v + 5}"
        if "direction" in str(c).lower():
            return "direction"
        return re.sub(r"[^\w]", "_", str(c)).strip("_").lower()

    def _prepare_wind(self, df: pd.DataFrame) -> pd.DataFrame:
        # Переименовываем все колонки
        df = df.rename(columns={c: self._clean_col_header(c) for c in df.columns})

        # Убедимся, что колонка direction есть
        if "direction" not in df.columns:
            df = df.rename(columns={df.columns[0]: "direction"})

        # Очистим direction: убрать °, преобразовать в число, взять modulo 360
        df["direction"] = (
            pd.to_numeric(df["direction"].astype(str).str.replace("°", "", regex=False), errors="coerce")
            .round().fillna(-1).astype(int)
        )
        df = df[df["direction"] >= 0].copy()
        df["direction"] = np.mod(df["direction"], 360)

        # Все скоростные колонки — числа
        speed_cols = [c for c in df.columns if c != "direction"]
        for c in speed_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

        df = df.groupby("direction", as_index=False).sum()
        return df.sort_values("direction").reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Определение скоростных классов                                      #
    # ------------------------------------------------------------------ #
    def _infer_speed_bins(self, df: pd.DataFrame) -> pd.DataFrame:
        speed_cols = [c for c in df.columns if c != "direction"]
        records = []
        for c in speed_cols:
            m = re.match(r"u_(\d+)_(\d+)", c)
            if m:
                lo, hi = float(m.group(1)), float(m.group(2))
                records.append({"col": c, "u_lo": lo, "u_hi": hi, "u_mid": (lo + hi) / 2.0})
        if not records:
            raise ValueError(
                f"Не удалось распознать скоростные классы ветра.\n"
                f"Колонки после нормализации: {speed_cols}"
            )
        bins = pd.DataFrame(records).sort_values("u_lo").reset_index(drop=True)
        return bins

    @property
    def speed_columns(self) -> list[str]:
        return self.speed_bins["col"].tolist()

    # ------------------------------------------------------------------ #
    #  Слияние trace и wind                                                #
    # ------------------------------------------------------------------ #
    def _merge_inputs(self) -> pd.DataFrame:
        df = pd.merge(self.trace_df, self.wind_df, on="direction", how="outer").fillna(0.0)
        return df.sort_values("direction").reset_index(drop=True)

    # ------------------------------------------------------------------ #
    #  Ожидания скорости ветра                                             #
    # ------------------------------------------------------------------ #
    def expected_wind(self) -> pd.DataFrame:
        mids = self.speed_bins["u_mid"].to_numpy(dtype=float)
        records = []
        for _, row in self.data.iterrows():
            p_raw = np.clip(row[self.speed_columns].to_numpy(dtype=float), 0.0, None)
            p_dir = float(p_raw.sum())           # суммарная доля времени этого направления
            p = p_raw / p_dir if p_dir > 1e-12 else np.zeros_like(p_raw)

            eu  = float(np.sum(p * mids))
            eu2 = float(np.sum(p * mids ** 2))
            eu3 = float(np.sum(p * mids ** 3))

            records.append({
                "direction": int(row["direction"]),
                "fetch_m":   float(row["fetch_m"]),
                "p_dir":     p_dir,
                "E_U":       eu,
                "E_U2":      eu2,
                "E_U3":      eu3,
                "fetch_km":  float(row["fetch_m"]) / 1000.0,
            })
        return pd.DataFrame(records)

    # ------------------------------------------------------------------ #
    #  SMB fetch-limited модель волнения                                   #
    # ------------------------------------------------------------------ #
    def _smb(self, U: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Возвращает (Hs_m, Tp_s) по Sverdrup-Munk-Bretschneider
        для fetch-ограниченного разгона.
        """
        U = np.where(U < 0.5, 0.5, U)   # избегаем деления на ноль
        F = np.maximum(F, 0.0)
        X = self.g * F / U ** 2
        Hs = 0.283 * (U ** 2 / self.g) * np.tanh(0.53 * X ** 0.75)
        Tp = 7.54  * (U   / self.g) * np.tanh(0.833 * X ** 0.375)
        return Hs, Tp

    # ------------------------------------------------------------------ #
    #  Основной расчёт                                                     #
    # ------------------------------------------------------------------ #
    def calculate(self) -> pd.DataFrame:
        base = self.expected_wind()

        U  = base["E_U"].to_numpy()
        F  = base["fetch_m"].to_numpy()

        Hs, Tp = self._smb(U, F)

        df = base.copy()
        df["Hs_m"]          = Hs
        df["Tp_s"]          = Tp
        # групповая скорость (глубокая вода): Cg = g*T/(4π)
        df["Cg_mps"]        = self.g * Tp / (4.0 * np.pi)
        # удельная мощность волны, Вт/м гребня
        df["WavePower_Wm"]  = (self.rho_water * self.g ** 2) / (64.0 * np.pi) * Hs ** 2 * Tp

        # Угловой множитель: насколько волна идёт «в берег» (cos Δθ)
        shore_normal        = self._estimate_shore_normal()
        delta               = np.abs(((df["direction"].to_numpy() - shore_normal + 180) % 360) - 180)
        df["cos_shore"]     = np.clip(np.cos(np.deg2rad(delta)), 0.0, None)

        # Результирующий климатический поток на берег
        df["Impact_Wm"]     = df["p_dir"] * df["WavePower_Wm"] * df["cos_shore"]

        # Индексы экспозиции (для совместимости с WaveExposureCalculator)
        df["WEI"]           = df["E_U3"] * df["fetch_m"]
        df["SEI"]           = df["E_U2"] * df["fetch_m"]
        df["CWI"]           = df["p_dir"] * df["SEI"]

        # Давление ветра на поверхность (drag формула)
        df["WindPressure_Pa"] = 0.5 * 1.225 * 1.3e-3 * df["E_U2"]

        return df

    # ------------------------------------------------------------------ #
    #  Вспомогательные методы                                              #
    # ------------------------------------------------------------------ #
    def _estimate_shore_normal(self, window: int = 11) -> float:
        """Грубая оценка нормали к берегу через максимальный градиент fetch."""
        df = self.trace_df.sort_values("direction").reset_index(drop=True)
        fetch   = df["fetch_m"].to_numpy(dtype=float)
        dirs    = df["direction"].to_numpy()
        smooth  = pd.Series(fetch).rolling(window=window, center=True, min_periods=1).mean().to_numpy()
        idx     = int(np.argmax(np.gradient(smooth)))
        return float(dirs[idx % len(dirs)])

    def mean_conditions(self) -> dict:
        """Климатические средние в точке (взвешены на p_dir)."""
        df = self.calculate()
        w  = df["p_dir"].to_numpy()
        W  = w.sum()
        if W < 1e-12:
            return {"mean_Hs_m": 0.0, "mean_Tp_s": 0.0, "mean_power_Wm": 0.0, "total_impact_Wm": 0.0}
        return {
            "mean_Hs_m":       float(np.average(df["Hs_m"],         weights=w)),
            "mean_Tp_s":       float(np.average(df["Tp_s"],         weights=w)),
            "mean_power_Wm":   float(np.average(df["WavePower_Wm"], weights=w)),
            "total_impact_Wm": float(df["Impact_Wm"].sum()),
        }

    def top_directions(self, metric: str = "Impact_Wm", n: int = 10) -> pd.DataFrame:
        """Топ-N направлений по выбранной метрике."""
        df = self.calculate()
        if metric not in df.columns:
            raise ValueError(f"Неизвестная метрика '{metric}'. Доступны: {list(df.columns)}")
        return df.nlargest(n, metric).reset_index(drop=True)

    def sector_summary(self, metric: str = "Impact_Wm", agg: str = "sum") -> pd.DataFrame:
        """Сводка по 16 румбам."""
        SECTOR_LABELS = [
            "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
        ]
        df = self.calculate().copy()
        if metric not in df.columns:
            raise ValueError(f"Неизвестная метрика '{metric}'.")
        idx = (((df["direction"] + 11.25) % 360) // 22.5).astype(int) % 16
        df["sector"] = [SECTOR_LABELS[i] for i in idx]
        order = {lab: i for i, lab in enumerate(SECTOR_LABELS)}
        out = (
            df.groupby("sector", as_index=False)
            .agg({metric: agg, "fetch_m": "mean", "E_U": "mean", "Hs_m": "mean", "Tp_s": "mean"})
        )
        out["_o"] = out["sector"].map(order)
        return out.sort_values("_o").drop(columns="_o").reset_index(drop=True)


# ======================================================================== #
#  Запуск                                                                   #
# ======================================================================== #
if __name__ == "__main__":
    import os

    BASE = os.path.dirname(os.path.abspath(__file__))

    # Попробуем найти CSV рядом с файлом или на два уровня выше
    def find_csv(name: str) -> str:
        for root in [BASE, os.path.join(BASE, "..", ".."), os.getcwd()]:
            p = os.path.join(root, name)
            if os.path.exists(p):
                return os.path.abspath(p)
        raise FileNotFoundError(f"Файл {name!r} не найден")

    trace_path = find_csv("point_trace.csv")
    wind_path  = find_csv("wind_rose_data.csv")

    print(f"Загружаем trace : {trace_path}")
    print(f"Загружаем wind  : {wind_path}\n")

    model = WaveClimateModel.from_csv(trace_path, wind_path)

    print("=== Скоростные классы ===")
    print(model.speed_bins.to_string(index=False))
    print()

    df = model.calculate()
    print("=== Первые 5 строк полного расчёта ===")
    cols_show = ["direction", "fetch_km", "p_dir", "E_U", "Hs_m", "Tp_s", "WavePower_Wm", "Impact_Wm"]
    print(df[cols_show].head().to_string(index=False))
    print()

    print("=== Средние климатические условия ===")
    for k, v in model.mean_conditions().items():
        print(f"  {k}: {v:.4f}")
    print()

    print("=== Топ-10 направлений (Impact_Wm) ===")
    print(model.top_directions("Impact_Wm", 10)[cols_show].to_string(index=False))
    print()

    print("=== Сводка по 16 румбам ===")
    print(model.sector_summary("Impact_Wm", "sum").to_string(index=False))


