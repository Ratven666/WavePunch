# from __future__ import annotations
#
# from typing import Optional
# import math
#
# from shapely.geometry import Point, LineString
# from shapely.geometry.base import BaseGeometry
# from shapely.ops import nearest_points
#
# from src.coastline.tracers.BaseTracer import BaseTracer, TraceResult
#
#
# class FirstIntersectionTracer(BaseTracer):
#     @staticmethod
#     def build_ray(origin: Point, azimuth_deg: float, max_distance: float) -> LineString:
#         az = math.radians(azimuth_deg)
#         x2 = origin.x + max_distance * math.cos(az)
#         y2 = origin.y + max_distance * math.sin(az)
#         return LineString([origin, Point(x2, y2)])
#
#     @staticmethod
#     def _extract_hit_point(origin: Point, geom: BaseGeometry) -> Optional[Point]:
#         if geom.is_empty:
#             return None
#
#         if geom.geom_type == "Point":
#             return geom
#
#         if geom.geom_type == "MultiPoint":
#             pts = list(geom.geoms)
#             return min(pts, key=lambda p: origin.distance(p)) if pts else None
#
#         if geom.geom_type in {"LineString", "MultiLineString"}:
#             return nearest_points(origin, geom)[1]
#
#         if geom.geom_type == "GeometryCollection":
#             candidates = []
#             for g in geom.geoms:
#                 pt = FirstIntersectionTracer._extract_hit_point(origin, g)
#                 if pt is not None:
#                     candidates.append(pt)
#             return min(candidates, key=lambda p: origin.distance(p)) if candidates else None
#
#         return None
#
#     def trace(
#         self,
#         coastline: "BaseCoastline",
#         origin: Point,
#         azimuth_deg: float,
#         max_distance: float,
#     ) -> TraceResult:
#         ray = self.build_ray(origin, azimuth_deg, max_distance)
#
#         sindex = coastline.gdf.sindex
#         candidate_ids = list(sindex.intersection(ray.bounds))
#
#         if not candidate_ids:
#             return TraceResult(
#                 origin=origin,
#                 hit_point=None,
#                 distance=None,
#                 success=False,
#                 ray=ray,
#                 metadata={"reason": "no_candidates"},
#             )
#
#         candidates = coastline.gdf.iloc[candidate_ids]
#         candidates = candidates[candidates.intersects(ray)]
#
#         if candidates.empty:
#             return TraceResult(
#                 origin=origin,
#                 hit_point=None,
#                 distance=None,
#                 success=False,
#                 ray=ray,
#                 metadata={"reason": "no_intersections"},
#             )
#
#         best_point = None
#         best_distance = None
#         best_geometry = None
#         best_index = None
#
#         for idx, row in candidates.iterrows():
#             inter = row.geometry.intersection(ray)
#             pt = self._extract_hit_point(origin, inter)
#
#             if pt is None:
#                 continue
#
#             dist = origin.distance(pt)
#
#             if dist < 1e-12:
#                 continue
#
#             if best_distance is None or dist < best_distance:
#                 best_point = pt
#                 best_distance = dist
#                 best_geometry = inter
#                 best_index = idx
#
#         if best_point is None:
#             return TraceResult(
#                 origin=origin,
#                 hit_point=None,
#                 distance=None,
#                 success=False,
#                 ray=ray,
#                 metadata={"reason": "intersection_without_point"},
#             )
#
#         return TraceResult(
#             origin=origin,
#             hit_point=best_point,
#             distance=best_distance,
#             success=True,
#             ray=ray,
#             hit_geometry=best_geometry,
#             feature_index=best_index,
#             metadata={"azimuth_deg": azimuth_deg, "max_distance": max_distance},
#         )

from __future__ import annotations

import math
from pyproj import Geod
from shapely.geometry import Point, LineString
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points

from src.coastline.BaseCoastline import BaseCoastline
from src.coastline.tracers.BaseTracer import BaseTracer, TraceResult


class FirstIntersectionTracer(BaseTracer):
    def __init__(self, ellps: str = "WGS84") -> None:
        self.geod = Geod(ellps=ellps)

    @staticmethod
    def build_ray(origin: Point, azimuth_deg: float, max_distance: float) -> LineString:
        az = math.radians(azimuth_deg)
        x2 = origin.x + max_distance * math.cos(az)
        y2 = origin.y + max_distance * math.sin(az)
        return LineString([origin, Point(x2, y2)])

    @staticmethod
    def _extract_hit_point(origin: Point, geom: BaseGeometry) -> Point | None:
        if geom.is_empty:
            return None

        if geom.geom_type == "Point":
            return geom

        if geom.geom_type == "MultiPoint":
            pts = list(geom.geoms)
            return min(pts, key=lambda p: (origin.x - p.x) ** 2 + (origin.y - p.y) ** 2) if pts else None

        if geom.geom_type in {"LineString", "MultiLineString"}:
            return nearest_points(origin, geom)[1]

        if geom.geom_type == "GeometryCollection":
            candidates = []
            for g in geom.geoms:
                pt = FirstIntersectionTracer._extract_hit_point(origin, g)
                if pt is not None:
                    candidates.append(pt)
            return min(candidates, key=lambda p: (origin.x - p.x) ** 2 + (origin.y - p.y) ** 2) if candidates else None

        return None

    def geodesic_distance(self, p1: Point, p2: Point) -> float:
        _, _, dist_m = self.geod.inv(p1.x, p1.y, p2.x, p2.y)
        return dist_m

    def trace(
        self,
        coastline: BaseCoastline,
        origin: Point,
        azimuth_deg: float,
        max_distance: float,
    ) -> TraceResult:
        ray = self.build_ray(origin, azimuth_deg, max_distance)

        sindex = coastline.gdf.sindex
        candidate_ids = list(sindex.intersection(ray.bounds))

        if not candidate_ids:
            return TraceResult(
                origin=origin,
                hit_point=None,
                distance=None,
                success=False,
                ray=ray,
                metadata={"reason": "no_candidates"},
            )

        candidates = coastline.gdf.iloc[candidate_ids]
        candidates = candidates[candidates.intersects(ray)]

        if candidates.empty:
            return TraceResult(
                origin=origin,
                hit_point=None,
                distance=None,
                success=False,
                ray=ray,
                metadata={"reason": "no_intersections"},
            )

        best_point = None
        best_distance = None
        best_geometry = None
        best_index = None

        for idx, row in candidates.iterrows():
            inter = row.geometry.intersection(ray)
            pt = self._extract_hit_point(origin, inter)

            if pt is None:
                continue

            dist_m = self.geodesic_distance(origin, pt)

            if dist_m < 1e-6:
                continue

            if best_distance is None or dist_m < best_distance:
                best_point = pt
                best_distance = dist_m
                best_geometry = inter
                best_index = idx

        if best_point is None:
            return TraceResult(
                origin=origin,
                hit_point=None,
                distance=None,
                success=False,
                ray=ray,
                metadata={"reason": "intersection_without_point"},
            )

        return TraceResult(
            origin=origin,
            hit_point=best_point,
            distance=best_distance,
            success=True,
            ray=ray,
            hit_geometry=best_geometry,
            feature_index=best_index,
            metadata={
                "azimuth_deg": azimuth_deg,
                "max_distance": max_distance,
                "distance_units": "meters",
                "ellipsoid": self.geod.sphere if hasattr(self.geod, "sphere") else "custom",
            },
        )
