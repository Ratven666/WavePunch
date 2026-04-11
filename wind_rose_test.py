import inspect

from tabulate import tabulate

from src.wind.whether_history.wind import Wind
from src.wind.windrose.WindRose import WindRose

print("WindRose defined in:", inspect.getfile(WindRose))

latitude = 44.6705683
longitude = 37.80218

# 1. Загружаем исторические данные из директории с чанками
wind = Wind(latitude=latitude, longitude=longitude)
wind.load_from_directory("data/wind/lat_44.6706_lon_37.8022")
df = wind.whether_data

df.to_csv("all_wind_data.csv")
print(tabulate(df.head(), headers="keys", tablefmt="psql"))

print(df.info())

# 2. Создаём розу ветров: 16 секторов, шаг скорости 5 км/ч
wr = WindRose(n_directions=32, speed_step=5)
wr.fit(df)
#
# 3. Общая статистика по скорости и порывам
# print(wr.summary())

print(wr.speed_table_)

# wr.speed_table_.to_csv("wind_rose_data.csv")

print(wr.speed_table_.sum(axis=1).sum())

#
# 4. Преобладающее направление
# print("Преобладающее направление:", wr.dominant_direction())
#
# # # 5. Интерактивный график скоростей в браузере
wr.plot(mode="speed", title="Новороссийск 1940–2026")
# #
# # # 6. Интерактивный график порывов
# # wr.plot(mode="gusts", title="Новороссийск: порывы 1940–2026")
# #
# # # 7. Скорость + порывы вместе
# # wr.plot(mode="both")
#
# # 8. Сохранить PNG без показа
# # wr.plot(mode="speed")
