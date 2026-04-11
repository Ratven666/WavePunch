from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


@dataclass
class ExposureConfig:
    speed_columns: tuple[str, ...] = (
        '0–5', '5–10', '10–15', '15–20', '20–25', '25–30',
        '30–35', '35–40', '40–45', '45–50', '50–55', '≥55'
    )
    speed_midpoints: tuple[float, ...] = (
        2.5, 7.5, 12.5, 17.5, 22.5, 27.5,
        32.5, 37.5, 42.5, 47.5, 52.5, 60.0
    )
    direction_col: str = 'direction'
    azimuth_col: str = 'azimuth_deg'
    fetch_col: str = 'distance'
    success_col: str = 'success'


class WaveExposureCalculator:
    """
    Расчёт направленной волновой экспозиции береговой точки
    по данным трассировки fetch и розы ветров.

    Основные идеи:
    - fetch(theta) — длина разгона волн по направлению theta;
    - ветер задаётся распределением по классам скоростей для каждого theta;
    - из него вычисляются E[U], E[U²], E[U³];
    - далее считаются индексы экспозиции.

    Индексы:
    - SEI = E[U² | theta] * fetch
    - WEI = E[U³ | theta] * fetch
    - CWI = P(theta) * E[U² | theta] * fetch

    Где:
    - WEI — потенциальная волновая энергия;
    - CWI — климатически взвешенная средняя нагрузка.
    """

    def __init__(
        self,
        trace_df: pd.DataFrame,
        wind_df: pd.DataFrame,
        config: Optional[ExposureConfig] = None,
    ) -> None:
        self.config = config or ExposureConfig()
        self.trace_df = trace_df.copy()
        self.wind_df = wind_df.copy()
        self._result: Optional[pd.DataFrame] = None
        self._validate_inputs()
        self._prepare_inputs()

    @classmethod
    def from_csv(
        cls,
        trace_path: str | Path,
        wind_path: str | Path,
        config: Optional[ExposureConfig] = None,
        encoding: Optional[str] = None,
    ) -> 'WaveExposureCalculator':
        trace_df = pd.read_csv(trace_path, encoding=encoding)
        wind_df = pd.read_csv(wind_path, encoding=encoding)
        return cls(trace_df=trace_df, wind_df=wind_df, config=config)

    def _validate_inputs(self) -> None:
        cfg = self.config

        required_trace = {cfg.azimuth_col, cfg.fetch_col}
        required_wind = {cfg.direction_col, *cfg.speed_columns}

        missing_trace = required_trace - set(self.trace_df.columns)
        missing_wind = required_wind - set(self.wind_df.columns)

        if missing_trace:
            raise ValueError(f'В trace_df отсутствуют столбцы: {sorted(missing_trace)}')
        if missing_wind:
            raise ValueError(f'В wind_df отсутствуют столбцы: {sorted(missing_wind)}')

        if len(cfg.speed_columns) != len(cfg.speed_midpoints):
            raise ValueError('Количество speed_columns и speed_midpoints должно совпадать')

    def _prepare_inputs(self) -> None:
        cfg = self.config

        trace = self.trace_df.copy()
        wind = self.wind_df.copy()

        if cfg.success_col in trace.columns:
            trace = trace[trace[cfg.success_col].astype(bool)].copy()

        trace[cfg.azimuth_col] = trace[cfg.azimuth_col].astype(int)
        trace = trace.sort_values(cfg.azimuth_col).drop_duplicates(cfg.azimuth_col)

        wind['_direction_int'] = (
            wind[cfg.direction_col]
            .astype(str)
            .str.replace('°', '', regex=False)
            .astype(int)
        )
        wind = wind.sort_values('_direction_int').drop_duplicates('_direction_int')

        trace_dirs = set(trace[cfg.azimuth_col].tolist())
        wind_dirs = set(wind['_direction_int'].tolist())
        common_dirs = sorted(trace_dirs & wind_dirs)

        if not common_dirs:
            raise ValueError('Нет общих направлений между trace и wind данными')

        self.trace_df = trace[trace[cfg.azimuth_col].isin(common_dirs)].copy()
        self.wind_df = wind[wind['_direction_int'].isin(common_dirs)].copy()

        self.trace_df = self.trace_df.sort_values(cfg.azimuth_col).reset_index(drop=True)
        self.wind_df = self.wind_df.sort_values('_direction_int').reset_index(drop=True)

        if not np.array_equal(
            self.trace_df[cfg.azimuth_col].to_numpy(),
            self.wind_df['_direction_int'].to_numpy(),
        ):
            raise ValueError('После подготовки направления в trace и wind не совпали')

    def calculate(self) -> pd.DataFrame:
        cfg = self.config

        p = self.wind_df.loc[:, cfg.speed_columns].astype(float).to_numpy()
        u = np.asarray(cfg.speed_midpoints, dtype=float)
        fetch = self.trace_df[cfg.fetch_col].astype(float).to_numpy()
        azimuth = self.trace_df[cfg.azimuth_col].astype(int).to_numpy()

        row_sums = p.sum(axis=1, keepdims=True)
        row_sums_safe = np.where(row_sums == 0, 1.0, row_sums)
        p_cond = p / row_sums_safe

        total_frequency = row_sums.sum()
        if float(total_frequency) == 0.0:
            raise ValueError('Сумма частот по wind_df равна нулю')

        freq_dir = (row_sums[:, 0] / total_frequency).astype(float)

        e_u = p_cond @ u
        e_u2 = p_cond @ (u ** 2)
        e_u3 = p_cond @ (u ** 3)

        sei = e_u2 * fetch
        wei = e_u3 * fetch
        cwi = freq_dir * e_u2 * fetch

        result = pd.DataFrame(
            {
                'azimuth_deg': azimuth,
                'fetch_m': fetch,
                'freq_dir': freq_dir,
                'E_U': e_u,
                'E_U2': e_u2,
                'E_U3': e_u3,
                'SEI': sei,
                'WEI': wei,
                'CWI': cwi,
            }
        )

        result['sector_16'] = self._sector16_labels(result['azimuth_deg'].to_numpy())
        self._result = result
        return result.copy()

    @property
    def result(self) -> pd.DataFrame:
        if self._result is None:
            return self.calculate()
        return self._result.copy()

    def top_directions(self, metric: str = 'CWI', n: int = 10) -> pd.DataFrame:
        df = self.result
        if metric not in df.columns:
            raise ValueError(f'Неизвестная метрика: {metric}')
        return df.nlargest(n, metric).reset_index(drop=True)

    def sector_summary(self, metric: str = 'CWI', agg: str = 'sum') -> pd.DataFrame:
        df = self.result
        if metric not in df.columns:
            raise ValueError(f'Неизвестная метрика: {metric}')
        if agg not in {'sum', 'mean', 'max'}:
            raise ValueError("agg должен быть одним из: 'sum', 'mean', 'max'")

        summary = (
            df.groupby('sector_16', observed=True)
            .agg(
                fetch_mean=('fetch_m', 'mean'),
                E_U_mean=('E_U', 'mean'),
                E_U3_mean=('E_U3', 'mean'),
                metric_value=(metric, agg),
            )
            .reset_index()
        )
        return summary

    def estimate_wave_period(self, alpha: float = 0.83, beta: float = 0.375) -> pd.DataFrame:
        """
        Приближённая оценка среднего периода волн по SMB-типовой зависимости:

        T ~ alpha * (F / U^2)^beta * U / g

        Здесь используется упрощённая fetch-limited форма,
        применённая к средним по направлению скоростям E[U].
        Это инженерная оценка, а не строгая спектральная модель.
        """
        g = 9.81
        df = self.result
        u = df['E_U'].to_numpy()
        f = df['fetch_m'].to_numpy()

        u_safe = np.where(u <= 0, np.nan, u)
        t_mean = alpha * ((g * f / (u_safe ** 2)) ** beta) * (u_safe / g)

        out = df[['azimuth_deg', 'sector_16', 'fetch_m', 'E_U', 'CWI']].copy()
        out['T_mean_s'] = t_mean
        return out

    def save_results(self, path: str | Path) -> None:
        self.result.to_csv(path, index=False)

    @staticmethod
    def _sector16_labels(azimuth: Iterable[int]) -> list[str]:
        labels = ['С', 'ССВ', 'СВ', 'ВСВ', 'В', 'ВЮВ', 'ЮВ', 'ЮЮВ',
                  'Ю', 'ЮЮЗ', 'ЮЗ', 'ЗЮЗ', 'З', 'ЗСЗ', 'СЗ', 'ССЗ']
        out: list[str] = []
        for deg in azimuth:
            idx = int(((deg + 11.25) % 360) // 22.5)
            out.append(labels[idx])
        return out


if __name__ == '__main__':
    calc = WaveExposureCalculator.from_csv('point_trace.csv', 'wind_rose_data.csv')

    result = calc.calculate()
    print('Top 10 directions by CWI:')
    print(calc.top_directions('CWI', 10)[['azimuth_deg', 'fetch_m', 'E_U', 'CWI']].to_string(index=False))

    print('\nSector summary (CWI sum):')
    print(calc.sector_summary('CWI', 'sum').to_string(index=False))

    print('\nApprox wave periods:')
    print(calc.estimate_wave_period().head(10).to_string(index=False))
