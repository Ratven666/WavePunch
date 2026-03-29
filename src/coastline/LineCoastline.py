from typing import Optional

import geopandas as gpd

from src.coastline.BaseCoastline import BaseCoastline


class LineCoastline(BaseCoastline):
    @classmethod
    def from_file(
        cls,
        coastline_path: str,
        layer: Optional[str] = None,
        tile_column: str = "Location",
    ) -> "LineCoastline":
        coastline_gdf = gpd.read_file(coastline_path, layer=layer)
        return cls(coastline_gdf=coastline_gdf, tile_column=tile_column)
