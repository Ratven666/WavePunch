import os
import requests

def download_gebco_sakhalin(
    min_lon: float,
    max_lon: float,
    min_lat: float,
    max_lat: float,
    out_path: str = "gebco_sakhalin.tif",
    api_key: str | None = None,
):
    """
    Скачивает глобальную батиметрию GEBCO через OpenTopography
    для района Сахалина.

    Использует demtype=GEBCOIceTopo (глобальная батиметрия + топография).
    Координаты в градусах (WGS84).
    """
    base_url = "https://portal.opentopography.org/API/globaldem"

    params = {
        "demtype": "GEBCOIceTopo",  # ВАЖНО: корректный demtype
        "south": min_lat,
        "north": max_lat,
        "west": min_lon,
        "east": max_lon,
        "outputFormat": "GTiff",    # GeoTIFF
    }
    if api_key:
        params["API_Key"] = api_key  # для глобальных DEM ключ обязателен [web:125][web:128]

    print("Запрос к OpenTopography / GEBCOIceTopo...")
    r = requests.get(base_url, params=params, stream=True)
    print("HTTP статус:", r.status_code)
    if r.status_code != 200:
        print("Текст ответа сервера:")
        print(r.text[:500])
        r.raise_for_status()

    tmp_path = out_path + ".part"
    with open(tmp_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

    os.replace(tmp_path, out_path)
    print(f"Готово, сохранено в {out_path}")


if __name__ == "__main__":
    # Пример: восточное побережье Сахалина
    min_lon, max_lon = 141.0, 144.0
    min_lat, max_lat = 47.0, 51.0

    # ОБРАТИТЕ ВНИМАНИЕ: для глобальных DEM OpenTopography
    # теперь требуется API ключ (см. документацию) [web:125][web:128].
    # Зарегистрируйтесь и вставьте свой ключ вместо "YOUR_API_KEY".
    download_gebco_sakhalin(
        min_lon, max_lon, min_lat, max_lat,
        out_path="gebco_sakhalin.tif",
        api_key="fc01d091a99857c16a11864a6200116a"  # или None, если у вас открыт гостевой доступ
    )