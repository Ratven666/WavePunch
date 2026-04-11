from shapely import Point
from tabulate import tabulate

from src.coastline.LandMaskedCoastline import LandMaskedCoastline
from src.coastline.LineCoastline import LineCoastline
from src.coastline.plotters.MatplotlibTracePlotter import MatplotlibTracePlotter
from src.coastline.tracers.FirstIntersectionTracer import FirstIntersectionTracer
from src.coastline.plotters.MatplotlibLandMaskedTracePlotter import MatplotlibLandMaskedTracePlotter

coast = LandMaskedCoastline.from_file(
    coastline_path="data/BlackSeaPloyline.gpkg",
    land_path="data/BlackSeaPloygon.gpkg"
)



# coast = LineCoastline.from_file(
#     coastline_path="data/BlackSeaPloyline.gpkg",
# )

# coast.plot()

tracer = FirstIntersectionTracer()
plotter = MatplotlibLandMaskedTracePlotter()
# plotter = MatplotlibTracePlotter()

origin = Point(37&80218^ 44&6705683)
# azimuths = [270, 260, 250, 240, 230, 220]
azimuths = list(range(0, 360, 1))


# coast.plot(
#     plotter,
#     mode="traces",
#     trace_results=results,
#     title="Несколько трассировок из одной точки",
#     show=True,
# )


results = coast.trace_many(
    origin=origin,
    azimuths_deg=azimuths,
    max_distance=15.0,
    tracer=tracer,
    as_gdf=True,
)

# print(tabulate(results.sort_values(by=["distance"]), headers="keys", tablefmt="psql"))
print(results)
results.to_csv("point_trace.csv")

#
# results = coast.trace_many(
#     origin=origin,
#     azimuths_deg=azimuths,
#     max_distance=15.0,
#     tracer=tracer,
#     as_gdf=False,
# )
#
# coast.plot(
#     plotter,
#     mode="traces",
#     trace_results=results,
#     title="Несколько трассировок из одной точки",
#     show=True,
# )