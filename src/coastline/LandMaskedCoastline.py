from typing import Optional

from matplotlib import pyplot as plt
from shapely import Point

from src.coastline.BaseCoastline import BaseCoastline

import geopandas as gpd

from src.coastline.plotters.MatplotlibLandMaskedTracePlotter import MatplotlibLandMaskedTracePlotter


class LandMaskedCoastline(BaseCoastline):
    def __init__(
        self,
        coastline_gdf: gpd.GeoDataFrame,
        land_gdf: gpd.GeoDataFrame,
        tile_column: str = "Location",
    ) -> None:
        super().__init__(coastline_gdf=coastline_gdf, tile_column=tile_column)

        if land_gdf.empty:
            raise ValueError("GeoDataFrame полигонов суши пустой.")
        if land_gdf.geometry.isna().any():
            raise ValueError("В geometry полигонов суши есть пустые значения.")
        if land_gdf.crs is None:
            raise ValueError("У GeoDataFrame полигонов суши не задан CRS.")

        if land_gdf.crs != self.gdf.crs:
            land_gdf = land_gdf.to_crs(self.gdf.crs)

        self.land_gdf = land_gdf.copy()
        self._land_union = self.land_gdf.union_all()

    @classmethod
    def from_file(
        cls,
        coastline_path: str,
        land_path: str,
        coastline_layer: Optional[str] = None,
        land_layer: Optional[str] = None,
        tile_column: str = "Location",
    ) -> "LandMaskedCoastline":
        coastline_gdf = gpd.read_file(coastline_path, layer=coastline_layer)
        land_gdf = gpd.read_file(land_path, layer=land_layer)
        return cls(coastline_gdf=coastline_gdf, land_gdf=land_gdf, tile_column=tile_column)

    def is_land(self, point: Point, include_boundary: bool = True) -> bool:
        if include_boundary:
            return self._land_union.covers(point)
        return self._land_union.contains(point)

    def plot(self, plotter=MatplotlibLandMaskedTracePlotter(), **kwargs):
        return plotter.plot(self, **kwargs)


    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"features={len(self.gdf)}, "
            f"land_polygons={len(self.land_gdf)}, "
            f"crs={self.gdf.crs}, "
            f"geometry_type={self._geometry_summary()}, "
            f"tile_column='{self.tile_column}')"
        )

    def __str__(self) -> str:
        base = super().__str__()
        extra = [
            f"  land_polygons: {len(self.land_gdf)}",
        ]
        return "\n".join([base, *extra])
