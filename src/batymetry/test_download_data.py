import os
import requests

def download_emodnet_bathymetry(
    min_lon: float,
    max_lon: float,
    min_lat: float,
    max_lat: float,
    out_path: str = "emodnet_bathy.tif",
):
    """
    Скачивает подмассив EMODnet Bathymetry DTM (пример через WCS).

    Координаты в градусах (EPSG:4326).
    URL и имена слоёв нужно сверить с актуальной документацией EMODnet.
    """
    # Пример WCS‑запроса (взято из документации EMODnet, может меняться)
    base_url = "https://ows.emodnet-bathymetry.eu/wcs"

    params = {
        "SERVICE": "WCS",
        "REQUEST": "GetCoverage",
        "VERSION": "2.0.1",
        "COVERAGEID": "emodnet:mean",  # имя покрытия, уточнить в Capabilities
        "FORMAT": "image/tiff",
        "SUBSET": [
            f"Long({min_lon},{max_lon})",
            f"Lat({min_lat},{max_lat})",
        ],
    }

    # requests не поддерживает список SUBSET напрямую → формируем вручную
    query = []
    for k, v in params.items():
        if isinstance(v, list):
            for vv in v:
                query.append((k, vv))
        else:
            query.append((k, v))

    print("Запрос к EMODnet WCS...")
    r = requests.get(base_url, params=query, stream=True)
    r.raise_for_status()

    tmp_path = out_path + ".part"
    with open(tmp_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

    os.replace(tmp_path, out_path)
    print(f"Готово, сохранено в {out_path}")


# if __name__ == "__main__":
#     # Пример: небольшой bbox в восточной части Балтики
#     min_lon, max_lon = 28.0, 31.0
#     min_lat, max_lat = 59.5, 60.5
#
#     download_emodnet_bathymetry(min_lon, max_lon, min_lat, max_lat, "emodnet_spb.tif")

if __name__ == "__main__":
    # BBOX для Новороссийска и Цемесской бухты
    min_lon, max_lon = 37.3, 38.2
    min_lat, max_lat = 44.3, 45.0

    download_emodnet_bathymetry(
        min_lon,
        max_lon,
        min_lat,
        max_lat,
        "emodnet_novorossiysk.tif"
    )