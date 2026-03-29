from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Any

from shapely import Point, LineString
from shapely.geometry.base import BaseGeometry


@dataclass
class TraceResult:
    origin: Point
    hit_point: Optional[Point]
    distance: Optional[float]
    success: bool
    ray: Optional[LineString] = None
    hit_geometry: Optional[BaseGeometry] = None
    feature_index: Optional[Any] = None
    metadata: Optional[dict[str, Any]] = None


class BaseTracer(ABC):
    @abstractmethod
    def trace(
        self,
        coastline: "BaseCoastline",
        origin: Point,
        azimuth_deg: float,
        max_distance: float,
    ) -> TraceResult:
        pass
