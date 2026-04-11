from src.wind.whether_history.HistoryDownloader import HistoryDownloader
from src.wind.whether_history.wind import Wind


def main():
    latitude = 44.6705683
    longitude = 37.80218

    downloader = HistoryDownloader(
        latitude=latitude,
        longitude=longitude,
        timezone="Europe/Moscow",
        cls=Wind,
        base_dir="data",
        progress_filename="progress.json",
    )

    downloader.download_history(
        start_date="1940-01-01",
        end_date="2026-03-10",
        chunk_days=2500,
        timeout=10,
        file_ext=".parquet",
    )


if __name__ == "__main__":
    main()
