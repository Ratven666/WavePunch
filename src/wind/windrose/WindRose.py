import numpy as np
import pandas as pd
import plotly.graph_objects as go
from loguru import logger


class WindRose:
    """
    Статистическая роза ветров для точки по историческим данным.

    Принимает DataFrame с колонками:
      - wind_speed_10m_max      (км/ч или м/с, зависит от источника)
      - wind_gusts_10m_max      (необязательна)
      - wind_direction_10m_dominant  (градусы 0–360)
      - date

    Параметры:
        n_directions: количество секторов (4, 8, 12, 16, 36...)
        speed_step:   шаг градации скоростей (например 5 — будет 0–5, 5–10, ...)
        max_speed:    верхняя граница последней градации (None = авто)
        speed_col:    имя колонки скорости ветра
        gust_col:     имя колонки порывов
        dir_col:      имя колонки направлений
    """

    def __init__(
        self,
        n_directions: int = 16,
        speed_step: float = 5.0,
        max_speed: float | None = None,
        speed_col: str = "wind_speed_10m_max",
        gust_col: str = "wind_gusts_10m_max",
        dir_col: str = "wind_direction_10m_dominant",
    ) -> None:
        # if n_directions <= 0 or 360 % n_directions != 0:
        #     raise ValueError(
        #         f"n_directions должно делить 360 без остатка. Получено: {n_directions}"
        #     )
        if n_directions <= 0:
            raise ValueError("n_directions должен быть > 0")
        if speed_step <= 0:
            raise ValueError("speed_step должен быть > 0")

        self.n_directions = n_directions
        self.speed_step = speed_step
        self.max_speed = max_speed
        self.speed_col = speed_col
        self.gust_col = gust_col
        self.dir_col = dir_col

        # Результирующие DataFrame-ы после fit()
        self.speed_table_: pd.DataFrame | None = None
        self.gust_table_: pd.DataFrame | None = None
        self._df: pd.DataFrame | None = None

    # ------------------------------------------------------------------ #
    # Внутренние утилиты
    # ------------------------------------------------------------------ #

    def _sector_labels(self) -> list[str]:
        """Возвращает читаемые метки секторов: N, NNE, NE ..."""
        compass = [
            "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
        ]
        if self.n_directions <= len(compass) and 360 % self.n_directions == 0:
            step = len(compass) // self.n_directions
            return compass[::step]
        # Для нестандартных количеств — угловые значения
        width = 360 / self.n_directions
        return [f"{int(i * width)}°" for i in range(self.n_directions)]

    def _assign_sector(self, direction: pd.Series) -> pd.Series:
        """Присваивает каждому направлению (0–360°) номер сектора."""
        width = 360 / self.n_directions
        # Сдвиг на половину ширины сектора для центровки относительно N=0
        sector = ((direction + width / 2) % 360 // width).astype(int)
        return sector

    def _build_bins(self, max_val: float) -> tuple[list[float], list[str]]:
        """Строит границы и метки градаций скорости."""
        top = self.max_speed if self.max_speed is not None else max_val
        edges = list(np.arange(0, top, self.speed_step)) + [float("inf")]
        labels = []
        for i in range(len(edges) - 1):
            lo = edges[i]
            hi = edges[i + 1]
            if np.isinf(hi):
                labels.append(f"≥{lo:.0f}")
            else:
                labels.append(f"{lo:.0f}–{hi:.0f}")
        return edges, labels

    def _compute_table(self, df: pd.DataFrame, value_col: str) -> pd.DataFrame:
        """
        Строит сводную таблицу: строки = направления, столбцы = градации скорости.
        Значения — доля наблюдений (%) среди всех непустых строк.
        """
        sub = df[[self.dir_col, value_col]].dropna()
        total = len(sub)
        if total == 0:
            raise ValueError(f"Нет данных в колонке {value_col} после dropna()")

        sub = sub.copy()
        sub["_sector"] = self._assign_sector(sub[self.dir_col])

        edges, labels = self._build_bins(sub[value_col].max())
        sub["_bin"] = pd.cut(
            sub[value_col], bins=edges, labels=labels, right=False, include_lowest=True
        )

        pivot = (
            sub.groupby(["_sector", "_bin"], observed=True)
            .size()
            .unstack(fill_value=0)
        )

        # Убеждаемся, что все секторы и все градации присутствуют
        pivot = pivot.reindex(range(self.n_directions), fill_value=0)
        pivot = pivot.reindex(columns=labels, fill_value=0)

        # Переводим в проценты от общего числа наблюдений
        pivot = (pivot / total * 100).round(4)

        # Заменяем числовые индексы читаемыми метками направлений
        pivot.index = self._sector_labels()
        pivot.index.name = "direction"

        return pivot

    # ------------------------------------------------------------------ #
    # Основной метод
    # ------------------------------------------------------------------ #

    def fit(self, df: pd.DataFrame) -> "WindRose":
        """
        Рассчитать розу ветров по DataFrame с историческими данными.

        Args:
            df: DataFrame с колонками скорости, порывов и направлений.

        Returns:
            self — для цепочки вызовов: wr.fit(df).plot()
        """
        required = {self.speed_col, self.dir_col}
        missing = required - set(df.columns)
        if missing:
            raise KeyError(f"Отсутствуют обязательные колонки: {missing}")

        self._df = df.copy()

        logger.info(
            "WindRose.fit(): {} строк, {} направлений, шаг скорости {}",
            len(df),
            self.n_directions,
            self.speed_step,
        )

        # Роза по скорости
        self.speed_table_ = self._compute_table(df, self.speed_col)
        logger.success(
            "Роза скоростей рассчитана: {} направлений, {} градаций",
            len(self.speed_table_),
            len(self.speed_table_.columns),
        )

        # Роза по порывам (если колонка есть)
        if self.gust_col in df.columns:
            self.gust_table_ = self._compute_table(df, self.gust_col)
            logger.success(
                "Роза порывов рассчитана: {} направлений, {} градаций",
                len(self.gust_table_),
                len(self.gust_table_.columns),
            )
        else:
            logger.warning(
                "Колонка порывов '{}' отсутствует, роза порывов не рассчитана.",
                self.gust_col,
            )

        return self

    # ------------------------------------------------------------------ #
    # Статистика
    # ------------------------------------------------------------------ #

    def summary(self) -> pd.DataFrame:
        """
        Возвращает общую статистику по скорости и порывам.
        """
        if self._df is None:
            raise RuntimeError("Сначала вызовите fit()")

        cols = [self.speed_col]
        if self.gust_col in self._df.columns:
            cols.append(self.gust_col)

        return self._df[cols].describe().round(2)

    def dominant_direction(self) -> str:
        """Возвращает направление с наибольшей суммарной повторяемостью."""
        if self.speed_table_ is None:
            raise RuntimeError("Сначала вызовите fit()")
        freq = self.speed_table_.sum(axis=1)
        return str(freq.idxmax())

    # ------------------------------------------------------------------ #
    # Визуализация
    # ------------------------------------------------------------------ #

    def plot(
        self,
        mode: str = "speed",          # "speed" | "gusts" | "both"
        title: str | None = None,
        show: bool = True,
        save_path: str | None = None,
    ) -> go.Figure:
        """
        Нарисовать розу ветров.

        Args:
            mode:      "speed" — по скорости, "gusts" — по порывам, "both" — оба на одном
            title:     заголовок графика (None = авто)
            show:      показать интерактивный график
            save_path: путь для сохранения PNG (None = не сохранять)

        Returns:
            go.Figure
        """
        if self.speed_table_ is None:
            raise RuntimeError("Сначала вызовите fit()")

        if mode == "speed":
            tables = [(self.speed_table_, "Скорость ветра")]
        elif mode == "gusts":
            if self.gust_table_ is None:
                raise ValueError("Роза порывов не рассчитана (нет данных)")
            tables = [(self.gust_table_, "Порывы ветра")]
        elif mode == "both":
            tables = [(self.speed_table_, "Скорость ветра")]
            if self.gust_table_ is not None:
                tables.append((self.gust_table_, "Порывы ветра"))
        else:
            raise ValueError("mode должен быть 'speed', 'gusts' или 'both'")

        fig = go.Figure()

        # Каждая таблица — набор следов barpolar (по одному на градацию)
        for table, label in tables:
            directions = list(table.index)
            # Замыкаем розу — добавляем первый элемент в конец
            directions_closed = directions + [directions[0]]
            theta = [d for d in directions_closed]

            for bin_label in table.columns:
                values = list(table[bin_label]) + [list(table[bin_label])[0]]
                fig.add_trace(
                    go.Barpolar(
                        r=values,
                        theta=theta,
                        name=f"{label}: {bin_label}",
                        hovertemplate=(
                            "<b>%{theta}</b><br>"
                            f"{label}: {bin_label}<br>"
                            "Повторяемость: %{r:.2f}%<extra></extra>"
                        ),
                    )
                )

        auto_title = title or (
            f"Роза ветров | {self.n_directions} секторов "
            f"| шаг {self.speed_step} | {self.dominant_direction()}"
        )

        fig.update_layout(
            title=auto_title,
            polar=dict(
                angularaxis=dict(
                    tickmode="array",
                    tickvals=self._sector_labels(),
                    direction="clockwise",
                    rotation=90,
                ),
                radialaxis=dict(
                    ticksuffix="%",
                    showticklabels=True,
                ),
            ),
            showlegend=True,
        )

        if save_path:
            fig.write_image(save_path)
            logger.success("Роза ветров сохранена в {}", save_path)

        if show:
            fig.show()

        return fig
