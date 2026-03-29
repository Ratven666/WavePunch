from __future__ import annotations

from typing import Optional, Iterable
import matplotlib.pyplot as plt

from src.coastline.plotters.BasePlotter import BasePlotter


class MatplotlibLandMaskedTracePlotter(BasePlotter):
    def plot(
        self,
        coastline,
        mode: str = "coastline",
        trace_result=None,
        trace_results: Optional[Iterable] = None,
        ax=None,
        figsize=(10, 10),
        coastline_color="navy",
        coastline_linewidth=1.0,
        land_color="#d9c29c",
        land_edgecolor="saddlebrown",
        land_linewidth=0.5,
        land_alpha=0.7,
        ray_color="red",
        hit_color="orange",
        origin_color="green",
        point_size=40,
        title: Optional[str] = None,
        xlabel: str = "X",
        ylabel: str = "Y",
        grid: bool = True,
        equal_aspect: bool = True,
        show: bool = True,
    ):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            fig = ax.figure

        coastline.land_gdf.plot(
            ax=ax,
            color=land_color,
            edgecolor=land_edgecolor,
            linewidth=land_linewidth,
            alpha=land_alpha,
            zorder=1,
        )

        coastline.gdf.plot(
            ax=ax,
            color=coastline_color,
            linewidth=coastline_linewidth,
            zorder=2,
        )

        if mode == "trace" and trace_result is not None:
            self._draw_trace(
                ax=ax,
                result=trace_result,
                ray_color=ray_color,
                hit_color=hit_color,
                origin_color=origin_color,
                point_size=point_size,
                add_label=True,
            )

        elif mode == "traces" and trace_results is not None:
            first = True
            for result in trace_results:
                if result is None:
                    continue
                self._draw_trace(
                    ax=ax,
                    result=result,
                    ray_color=ray_color,
                    hit_color=hit_color,
                    origin_color=origin_color,
                    point_size=point_size,
                    add_label=first,
                )
                first = False

        ax.set_title(title or coastline.__class__.__name__)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(grid)

        if equal_aspect:
            ax.set_aspect("equal")

        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend()

        if show:
            plt.show()

        return fig, ax

    def plot_coastline(self, coastline, **kwargs):
        return self.plot(coastline=coastline, mode="coastline", **kwargs)

    def plot_trace(self, coastline, trace_result, **kwargs):
        return self.plot(
            coastline=coastline,
            mode="trace",
            trace_result=trace_result,
            **kwargs,
        )

    def plot_traces(self, coastline, trace_results, **kwargs):
        return self.plot(
            coastline=coastline,
            mode="traces",
            trace_results=trace_results,
            **kwargs,
        )

    @staticmethod
    def _draw_trace(ax, result, ray_color, hit_color, origin_color, point_size, add_label=True):
        origin = getattr(result, "origin", None)
        hit_point = getattr(result, "hit_point", None)
        ray = getattr(result, "ray", None)

        # origin
        if origin is not None:
            ax.scatter(
                origin.x,
                origin.y,
                c=origin_color,
                s=point_size,
                label="Origin" if add_label else None,
                zorder=5,
            )

        # линия трассировки только между точками
        if origin is not None and hit_point is not None:
            ax.plot(
                [origin.x, hit_point.x],
                [origin.y, hit_point.y],
                color=ray_color,
                linestyle="--",
                linewidth=1.2,
                label="Trace" if add_label else None,
                zorder=4,
            )

        # fallback: если нет hit_point, но есть ray
        elif ray is not None:
            x, y = ray.xy
            ax.plot(
                x,
                y,
                color=ray_color,
                linestyle="--",
                linewidth=1.2,
                label="Ray" if add_label else None,
                zorder=4,
            )

        # точка пересечения
        if hit_point is not None:
            ax.scatter(
                hit_point.x,
                hit_point.y,
                c=hit_color,
                s=point_size * 1.2,
                label="Intersection" if add_label else None,
                zorder=6,
            )
