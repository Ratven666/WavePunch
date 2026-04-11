import datetime as dt
import json
from pathlib import Path
from typing import Optional, Type

from loguru import logger

from src.wind.whether_history.whether import Whether


class HistoryDownloader:
    """
    Гарантированное скачивание длительной истории для одной точки чанками
    с возобновлением при перезапуске.

    Структура директорий:

    data/
      wind/
        lat_44.7244_lon_37.7675/
          progress.json                          <- всегда здесь, не переносится
          wind_lat_44.7244_lon_37.7675_1940-01-01_1949-12-31.parquet
          wind_lat_44.7244_lon_37.7675_1950-01-01_1959-12-31.parquet
          ...
    """

    def __init__(
        self,
        latitude: float,
        longitude: float,
        timezone: str = "Europe/Moscow",
        cls: Type[Whether] = Whether,
        base_dir: str | Path = "data",
        progress_filename: str = "progress.json",
        chunk_prefix: str | None = None,
    ) -> None:
        self.latitude = latitude
        self.longitude = longitude
        self.timezone = timezone
        self._cls = cls
        self.base_dir = Path(base_dir)

        self._lat_str = f"{latitude:.4f}"
        self._lon_str = f"{longitude:.4f}"
        cls_name = cls.__name__.lower()

        # Директория для данных точки — фиксирована, не зависит от периода
        self.out_dir = (
            self.base_dir
            / cls_name
            / f"lat_{self._lat_str}_lon_{self._lon_str}"
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.progress_path = self.out_dir / progress_filename

        if chunk_prefix is None:
            self.chunk_prefix = f"{cls_name}_lat_{self._lat_str}_lon_{self._lon_str}"
        else:
            self.chunk_prefix = chunk_prefix

        # Объект загружается один раз — только для скачивания и сохранения
        self._obj = cls(latitude=latitude, longitude=longitude, timezone=timezone)

        # Загружаем прогресс ПОСЛЕ того, как путь уже зафиксирован
        self._progress = self._load_progress()

    # ------------------------------------------------------------------ #
    # Прогресс
    # ------------------------------------------------------------------ #

    def _load_progress(self) -> dict:
        if not self.progress_path.exists():
            logger.debug("No progress file found at {}, starting fresh.", self.progress_path)
            return {
                "latitude": self.latitude,
                "longitude": self.longitude,
                "timezone": self.timezone,
                "chunks": [],
            }

        try:
            data = json.loads(self.progress_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to read progress file {}: {}", self.progress_path, exc)
            return {
                "latitude": self.latitude,
                "longitude": self.longitude,
                "timezone": self.timezone,
                "chunks": [],
            }

        if (
            data.get("latitude") != self.latitude
            or data.get("longitude") != self.longitude
            or data.get("timezone") != self.timezone
        ):
            logger.warning(
                "Progress file {} belongs to another point ({}, {}, {}), ignoring.",
                self.progress_path,
                data.get("latitude"),
                data.get("longitude"),
                data.get("timezone"),
            )
            return {
                "latitude": self.latitude,
                "longitude": self.longitude,
                "timezone": self.timezone,
                "chunks": [],
            }

        logger.debug(
            "Loaded progress: {} chunks already downloaded.",
            len(data.get("chunks", [])),
        )
        return data

    def _save_progress(self) -> None:
        try:
            self.progress_path.write_text(
                json.dumps(self._progress, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to write progress file {}: {}", self.progress_path, exc)

    def _is_chunk_downloaded(self, start: dt.date, end: dt.date) -> bool:
        for chunk in self._progress.get("chunks", []):
            if chunk.get("start") == start.isoformat() and chunk.get("end") == end.isoformat():
                return True
        return False

    def _register_chunk(self, start: dt.date, end: dt.date, file_path: Path) -> None:
        self._progress.setdefault("chunks", []).append(
            {
                "start": start.isoformat(),
                "end": end.isoformat(),
                "file": file_path.name,
            }
        )
        self._save_progress()

    # ------------------------------------------------------------------ #
    # Скачивание
    # ------------------------------------------------------------------ #

    def _download_and_save_chunk(
        self,
        start: dt.date,
        end: dt.date,
        timeout: int,
        max_retries: int = 3,
        file_ext: str = ".parquet",
    ) -> None:
        import time

        if self._is_chunk_downloaded(start, end):
            logger.info("Chunk {}–{} already downloaded, skipping.", start, end)
            return

        for attempt in range(1, max_retries + 1):
            try:
                logger.info(
                    "Downloading {} chunk {}–{} (attempt {}/{})",
                    self._cls.__name__, start, end, attempt, max_retries,
                )

                df = self._obj.download_whether_data(
                    start_date=start.isoformat(),
                    end_date=end.isoformat(),
                    timeout=timeout,
                )

                if "date" not in df.columns:
                    raise ValueError("Missing 'date' column in downloaded DataFrame")

                got = df["date"].nunique()
                expected = (end - start).days + 1
                if got != expected:
                    raise ValueError(
                        f"Incomplete data for chunk {start}–{end}: "
                        f"expected {expected} days, got {got}"
                    )

                filename = f"{self.chunk_prefix}_{start.isoformat()}_{end.isoformat()}{file_ext}"
                full_path = self.out_dir / filename

                self._obj.export_whether_data(file_path=str(full_path))
                self._register_chunk(start, end, full_path)

                logger.success(
                    "Saved chunk {}–{} → {} ({} days)", start, end, full_path.name, got
                )
                return

            except Exception as exc:  # noqa: BLE001
                logger.error("Error on chunk {}–{}: {}", start, end, exc)
                if attempt == max_retries:
                    logger.error("Max retries reached for chunk {}–{}, giving up.", start, end)
                    raise
                time.sleep(2)

    # ------------------------------------------------------------------ #
    # Публичный метод
    # ------------------------------------------------------------------ #

    def download_history(
        self,
        start_date: str,
        end_date: Optional[str] = None,
        chunk_days: int = 365,
        timeout: int = 120,
        file_ext: str = ".parquet",
    ) -> None:
        start = dt.date.fromisoformat(start_date)
        end = (
            dt.date.today() - dt.timedelta(days=5)
            if end_date is None
            else dt.date.fromisoformat(end_date)
        )

        if start > end:
            raise ValueError("start_date must be <= end_date")

        logger.info(
            "Starting {} history download: lat={}, lon={}, {} → {}, "
            "chunk={} days, dir={}",
            self._cls.__name__, self.latitude, self.longitude,
            start, end, chunk_days, self.out_dir,
        )

        cur = start
        delta = dt.timedelta(days=chunk_days - 1)

        while cur <= end:
            chunk_end = min(cur + delta, end)
            self._download_and_save_chunk(
                start=cur,
                end=chunk_end,
                timeout=timeout,
                max_retries=3,
                file_ext=file_ext,
            )
            cur = chunk_end + dt.timedelta(days=1)

        logger.info(
            "{} download finished. Total chunks in progress: {}",
            self._cls.__name__,
            len(self._progress.get("chunks", [])),
        )
