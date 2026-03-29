from __future__ import annotations

from typing import Optional
import matplotlib.pyplot as plt

from src.coastline.plotters.BasePlotter import BasePlotter


class MatplotlibLandMaskedCoastlinePlotter(BasePlotter):
    def plot(
        self,
        coastline,
        ax=None,
        figsize=(10, 10),
        color="navy",          # цвет береговой линии
        linewidth=1.0,         # толщина береговой линии
        title: Optional[str] = None,
        xlabel: str = "X",
        ylabel: str = "Y",
        grid: bool = True,
        equal_aspect: bool = True,
        land_color="#d9c29c",      # дополнительные параметры с дефолтами
        land_edgecolor="saddlebrown",
        land_linewidth=0.5,
        land_alpha=0.7,
        show: bool = True,
        **kwargs,
    ):
        """
        Простой plotter, который показывает:
        - полигоны суши из coastline.land_gdf
        - береговую линию из coastline.gdf
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        # Суша
        coastline.land_gdf.plot(
            ax=ax,
            color=land_color,
            edgecolor=land_edgecolor,
            linewidth=land_linewidth,
            alpha=land_alpha,
            zorder=1,
        )

        # Береговая линия
        coastline.gdf.plot(
            ax=ax,
            color=color,
            linewidth=linewidth,
            zorder=2,
        )

        ax.set_title(title or coastline.__class__.__name__)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(grid)

        if equal_aspect:
            ax.set_aspect("equal")

        if show:
            plt.show()

        return fig, ax