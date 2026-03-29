from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator, Optional, Any

import geopandas as gpd
import matplotlib.pyplot as plt
from shapely import Point

from src.coastline.plotters.MatplotlibCoastlinePlotter import MatplotlibCoastlinePlotter
from src.coastline.tracers.BaseTracer import BaseTracer, TraceResult


class BaseCoastline(ABC):

    def __init__(self, coastline_gdf: gpd.GeoDataFrame, tile_column: str = "Location") -> None:
        if coastline_gdf.empty:
            raise ValueError("GeoDataFrame береговой линии пустой.")
        if coastline_gdf.geometry.isna().any():
            raise ValueError("В geometry береговой линии есть пустые значения.")
        if coastline_gdf.crs is None:
            raise ValueError("У GeoDataFrame береговой линии не задан CRS.")

        self.gdf = coastline_gdf.copy()
        self.tile_column = tile_column

    def trace(
        self,
        origin: Point,
        azimuth_deg: float,
        max_distance: float,
        tracer: BaseTracer,
    ) -> TraceResult:
        return tracer.trace(
            coastline=self,
            origin=origin,
            azimuth_deg=azimuth_deg,
            max_distance=max_distance,
        )

    def trace_many(
            self,
            origin: Point,
            azimuths_deg: list[float],
            max_distance: float,
            tracer: BaseTracer,
            as_gdf: bool = False,
    ):
        results = [
            self.trace(
                origin=origin,
                azimuth_deg=azimuth,
                max_distance=max_distance,
                tracer=tracer,
            )
            for azimuth in azimuths_deg
        ]

        if not as_gdf:
            return results

        rows = []
        for azimuth, result in zip(azimuths_deg, results):
            rows.append(
                {
                    "azimuth_deg": azimuth,
                    "success": result.success,
                    "distance": result.distance,
                    "feature_index": result.feature_index,
                    "geometry": result.hit_point,
                    "origin_x": result.origin.x,
                    "origin_y": result.origin.y,
                }
            )

        return gpd.GeoDataFrame(rows, geometry="geometry", crs=self.crs)

    @classmethod
    @abstractmethod
    def from_file(cls, *args, **kwargs):
        pass

    @property
    def crs(self):
        return self.gdf.crs

    @property
    def columns(self) -> list[str]:
        return self.gdf.columns.tolist()

    @property
    def bounds(self):
        return self.gdf.total_bounds

    def head(self, n: int = 5):
        return self.gdf.head(n)

    def copy(self):
        return self.__class__(self.gdf.copy(), tile_column=self.tile_column)

    def __len__(self) -> int:
        return len(self.gdf)

    def __iter__(self) -> Iterator:
        return iter(self.gdf.itertuples(index=True, name="CoastFeature"))

    def __getitem__(self, item: Any):
        return self.gdf[item]

    def __contains__(self, item: Any) -> bool:
        if item in self.gdf.columns:
            return True
        if self.tile_column in self.gdf.columns:
            values = self.gdf[self.tile_column].dropna().astype(str).tolist()
            return str(item) in values
        return False

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"features={len(self.gdf)}, "
            f"crs={self.gdf.crs}, "
            f"geometry_type={self._geometry_summary()}, "
            f"tile_column='{self.tile_column}')"
        )

    def __str__(self) -> str:
        parts = [
            f"{self.__class__.__name__}",
            f"  features: {len(self.gdf)}",
            f"  crs: {self.gdf.crs}",
            f"  geometry: {self._geometry_summary()}",
            f"  bounds: {tuple(round(v, 3) for v in self.gdf.total_bounds)}",
        ]
        if self.tile_column in self.gdf.columns:
            parts.append(f"  tiles: {self.gdf[self.tile_column].nunique()}")
        return "\n".join(parts)

    def _geometry_summary(self) -> str:
        geom_types = self.gdf.geom_type.value_counts().to_dict()
        return ", ".join(f"{k}={v}" for k, v in geom_types.items())

    def plot(self, plotter=MatplotlibCoastlinePlotter(), **kwargs):
        return plotter.plot(self, **kwargs)
