# src/coastline/plotters/MatplotlibBasePlotter.py
from __future__ import annotations

from typing import Optional, Tuple
import matplotlib.pyplot as plt

from src.coastline.plotters.BasePlotter import BasePlotter


class MatplotlibBasePlotter(BasePlotter):
    def _ensure_ax(
        self,
        ax=None,
        figsize: Tuple[float, float] = (10, 10),
        title: Optional[str] = None,
        xlabel: str = "X",
        ylabel: str = "Y",
        grid: bool = True,
        aspect: str = "equal",
    ):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        if title:
            ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(grid)
        ax.set_aspect(aspect)

        return fig, ax
