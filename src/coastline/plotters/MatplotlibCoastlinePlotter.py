from __future__ import annotations

from typing import Optional
import matplotlib.pyplot as plt

from src.coastline.plotters.BasePlotter import BasePlotter


class MatplotlibCoastlinePlotter(BasePlotter):
    def plot(
        self,
        coastline,
        ax=None,
        figsize=(10, 10),
        color="navy",
        linewidth=1.0,
        title: Optional[str] = None,
        xlabel: str = "X",
        ylabel: str = "Y",
        grid: bool = True,
        equal_aspect: bool = True,
        show: bool = True,
        **kwargs,
    ):
        # если color/linewidth пришли через BaseCoastline.plot(**kwargs) — заберём их
        if "color" in kwargs:
            color = kwargs.pop("color")
        if "linewidth" in kwargs:
            linewidth = kwargs.pop("linewidth")

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        coastline.gdf.plot(
            ax=ax,
            color=color,
            linewidth=linewidth,
            **kwargs,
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

    def plot_coastline(self, coastline, **kwargs):
        return self.plot(coastline, **kwargs)