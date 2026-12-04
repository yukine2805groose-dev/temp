"""Xu ly PDF bia sach: tach bia, OCR, trich tu khoa va tim link web."""

from __future__ import annotations

import argparse
import gc
import io
import json
import logging
import math
import multiprocessing
import os
import re
import sqlite3
import sys
import tempfile
import time
import unicodedata
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse
from multiprocessing.connection import Connection

try:
    _native_thread_limit = int(os.environ.get("TIMSACH_NATIVE_THREADS", "2"))
except ValueError as exc:
    raise ValueError("TIMSACH_NATIVE_THREADS must be an integer from 1 to 8.") from exc
if not 1 <= _native_thread_limit <= 8:
    raise ValueError("TIMSACH_NATIVE_THREADS must be an integer from 1 to 8.")

# Apply thread limits before importing numerical or native ML libraries.
for _thread_setting in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_thread_setting] = str(_native_thread_limit)

import pymupdf
import numpy as np
import cv2
from rapidfuzz import fuzz
from PIL import Image, ImageOps


ProgressCallback = Callable[[int, int, str], None]
_LOGGER = logging.getLogger(__name__)
_SEMANTIC_MODEL = None
_SEMANTIC_MODEL_FAILED = False
_KEYBERT_MODEL = None
_KEYBERT_INIT_FAILED = False
_KEYBERT_INIT_ERROR = ""
_GOOGLE_SEARCH_LAST_REQUEST_AT = 0.0
_DEFAULT_GOOGLE_CSE_API_KEY = ""
_DEFAULT_GOOGLE_CSE_ID = ""
_LOGGING_CONFIGURED = False


def configure_logging() -> None:
    """Write flushed diagnostic logs to the console and a per-user log file."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(processName)s %(name)s: %(message)s"
    )
    handlers: list[logging.Handler] = []
    if sys.stderr is not None:
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setFormatter(formatter)
        handlers.append(console_handler)

    local_app_data = os.environ.get("LOCALAPPDATA")
    log_roots = (
        [Path(local_app_data) / "TimSachTuAnhBia" / "logs"]
        if local_app_data
        else []
    )
    log_roots.append(Path(tempfile.gettempdir()) / "TimSachTuAnhBia" / "logs")
    log_file_error: OSError | None = None
    for log_root in log_roots:
        try:
            log_root.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_root / "manguon.log",
                maxBytes=2 * 1024 * 1024,
                backupCount=3,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            handlers.append(file_handler)
            log_file_error = None
            break
        except OSError as exc:
            log_file_error = exc

    if not handlers:
        logging.basicConfig(level=logging.INFO, format=formatter._fmt)
    else:
        for handler in handlers:
            _LOGGER.addHandler(handler)
        _LOGGER.setLevel(logging.INFO)
        _LOGGER.propagate = False

    _LOGGING_CONFIGURED = True
    if log_file_error is not None:
        _LOGGER.warning("Could not open a log file: %s", log_file_error)


def _log_step(message: str, *args: object) -> None:
    configure_logging()
    _LOGGER.info(message, *args)


def _wait_for_google_search_slot(min_interval: float = 2.0) -> None:
    """Space uncached Google HTML searches to reduce request bursts."""
    global _GOOGLE_SEARCH_LAST_REQUEST_AT
    elapsed = time.monotonic() - _GOOGLE_SEARCH_LAST_REQUEST_AT
    if elapsed < min_interval:
        time.sleep(min_interval - elapsed)
    _GOOGLE_SEARCH_LAST_REQUEST_AT = time.monotonic()


def _google_search_config_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "TimSachTuAnhBia" / "google_search_config.json"
    return Path.home() / ".tim_sach_tu_anh_bia" / "google_search_config.json"


def _normalize_google_cse_id(value: str) -> str:
    """Accept a bare cx value or a pasted Google embed/search URL."""
    value = value.strip()
    if not value:
        return ""
    if any(char.isspace() for char in value) or "cx=" in value.casefold():
        match = re.search(r"\bcx\s*=\s*[\"']?([A-Za-z0-9_.:-]+)", value, re.I)
        return match.group(1).rstrip(".;,)") if match else ""
    return value if re.fullmatch(r"[A-Za-z0-9_.:-]+", value) else ""


def google_search_configured() -> bool:
    """Whether Google Custom Search credentials are available locally."""
    if (
        os.environ.get("GOOGLE_CSE_API_KEY", _DEFAULT_GOOGLE_CSE_API_KEY)
        and _normalize_google_cse_id(
            os.environ.get("GOOGLE_CSE_ID", _DEFAULT_GOOGLE_CSE_ID)
        )
    ):
        return True
    try:
        config = json.loads(_google_search_config_path().read_text(encoding="utf-8"))
        return bool(config.get("api_key") and _normalize_google_cse_id(config.get("search_engine_id", "")))
    except (OSError, ValueError, AttributeError):
        return False


def configure_google_search(api_key: str, search_engine_id: str) -> None:
    """Save the user's Google API credentials in their local app data folder."""
    normalized_cse_id = _normalize_google_cse_id(search_engine_id)
    if not api_key.strip() or not normalized_cse_id:
        raise ValueError("Cần nhập cả API Key và Search Engine ID (cx).")
    path = _google_search_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "api_key": api_key.strip(),
        "search_engine_id": normalized_cse_id,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def _google_search_credentials() -> tuple[str, str]:
    api_key = os.environ.get("GOOGLE_CSE_API_KEY", _DEFAULT_GOOGLE_CSE_API_KEY)
    engine_id = _normalize_google_cse_id(
        os.environ.get("GOOGLE_CSE_ID", _DEFAULT_GOOGLE_CSE_ID)
    )
    if api_key and engine_id:
        return api_key, engine_id
    try:
        config = json.loads(_google_search_config_path().read_text(encoding="utf-8"))
        return (
            api_key or config.get("api_key", ""),
            engine_id or _normalize_google_cse_id(config.get("search_engine_id", "")),
        )
    except (OSError, ValueError, AttributeError):
        return api_key, engine_id
_SEARCH_CACHE_PATH: Path | None = None
_SEARCH_CACHE_TTL_SECONDS = 14 * 24 * 60 * 60
_EASYOCR_READER = None
_EASYOCR_FAILED = False
_OCR_MIN_CONFIDENCE = 0.42
_OCR_TARGET_SHORT_EDGE = 1280
_OCR_MAX_SHORT_EDGE = 1600
_OCR_MAX_LONG_EDGE = 2400
_PDF_RENDER_MAX_PIXELS = 12_000_000
_PDF_RENDER_MAX_SIDE = 4800
_MAX_SOURCE_IMAGE_PIXELS = 48_000_000
_GRID_ANALYSIS_MAX_SIDE = 1200
_MAX_COVERS_PER_PAGE = 6
_PDF_GC_INTERVAL = 3


@dataclass
class OCRLine:
    text: str
    confidence: float
    box: tuple[tuple[float, float], ...]

    @property
    def height(self) -> float:
        ys = [point[1] for point in self.box]
        return max(ys) - min(ys)

    @property
    def top(self) -> float:
        return min(point[1] for point in self.box)

    @property
    def left(self) -> float:
        return min(point[0] for point in self.box)

    @property
    def right(self) -> float:
        return max(point[0] for point in self.box)

    @property
    def bottom(self) -> float:
        return max(point[1] for point in self.box)

    @property
    def center_x(self) -> float:
        return (self.left + self.right) / 2


@dataclass
class CoverResult:
    cover_number: int
    page_number: int | None
    row: int | None
    column: int | None
    ocr_text: str
    keywords: list[str]
    link: str
    search_results: list[dict[str, str]]
    note: str = ""
    title: str = ""
    author: str = ""
    publisher: str = ""
    title_variants: list[str] | None = None
    normalized_ocr_text: str = ""
    title_raw: str = ""
    author_raw: str = ""
    publisher_raw: str = ""

    @property
    def safe_normalized_ocr_text(self) -> str:
        return self.normalized_ocr_text or _normalize_ocr_text(self.ocr_text)


def _prepare_page(page: pymupdf.Page) -> np.ndarray:
    """Render at OCR resolution while capping source pixels before allocation."""
    rect = page.rect
    page_width, page_height = float(rect.width), float(rect.height)
    if page_width <= 0 or page_height <= 0:
        raise ValueError("PDF page has invalid dimensions.")
    scale = min(
        2.5,
        _PDF_RENDER_MAX_SIDE / max(page_width, page_height),
        math.sqrt(_PDF_RENDER_MAX_PIXELS / (page_width * page_height)),
    )
    _log_step(
        "Rendering PDF page at scale %.4f (page size %.0f x %.0f).",
        scale,
        page_width,
        page_height,
    )
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    samples = pix.samples
    raw = np.frombuffer(samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )
    if pix.n == 1:
        raw = raw[:, :, 0]
    elif pix.n > 3:
        raw = raw[:, :, :3]
    try:
        return _enhance_for_ocr(raw)
    finally:
        del raw, samples, pix


def _prepare_uploaded_image(image_bytes: bytes) -> np.ndarray:
    _log_step("Decoding uploaded image (%d bytes).", len(image_bytes))
    try:
        with Image.open(io.BytesIO(image_bytes)) as opened:
            image = ImageOps.exif_transpose(opened)
            width, height = image.size
            if width * height > _MAX_SOURCE_IMAGE_PIXELS:
                raise ValueError(
                    f"Image has {width * height:,} pixels; maximum is "
                    f"{_MAX_SOURCE_IMAGE_PIXELS:,}."
                )
            scale = min(
                1.0,
                _PDF_RENDER_MAX_SIDE / max(width, height),
                math.sqrt(_PDF_RENDER_MAX_PIXELS / (width * height)),
            )
            if scale < 1.0:
                image.thumbnail(
                    (max(1, round(width * scale)), max(1, round(height * scale))),
                    Image.Resampling.LANCZOS,
                )
            image = image.convert("RGB")
            return _enhance_for_ocr(np.asarray(image))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Khong doc duoc anh. Hay thu file JPG, PNG hoac WEBP khac.") from exc


def _enhance_for_ocr(image: np.ndarray) -> np.ndarray:
    """Resize, denoise lightly, and apply local contrast without over-sharpening."""
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    image = np.ascontiguousarray(image[..., :3].astype(np.uint8))
    height, width = image.shape[:2]
    short_edge = min(height, width)
    target_short = (
        _OCR_TARGET_SHORT_EDGE
        if short_edge < _OCR_TARGET_SHORT_EDGE
        else min(short_edge, _OCR_MAX_SHORT_EDGE)
    )
    scale = target_short / max(short_edge, 1)
    if max(height, width) * scale > _OCR_MAX_LONG_EDGE:
        scale = _OCR_MAX_LONG_EDGE / max(height, width)
    if abs(scale - 1.0) > 0.02:
        image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )

    # Fast non-local means removes JPEG/screenshot noise while preserving thin strokes.
    image = cv2.fastNlMeansDenoisingColored(image, None, 3, 3, 7, 21)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, green_red, blue_yellow = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(
        cv2.merge((lightness, green_red, blue_yellow)), cv2.COLOR_LAB2RGB
    )


def _trim_white_margins(image: np.ndarray) -> np.ndarray:
    """Trim only near-white outer bands, leaving a conservative safety margin."""
    height, width = image.shape[:2]
    if height < 16 or width < 16:
        return image

    if image.ndim == 2:
        white = image >= 242
    else:
        white = np.all(image[..., :3] >= 242, axis=2)

    row_is_white = np.mean(white, axis=1) >= 0.995
    column_is_white = np.mean(white, axis=0) >= 0.995
    max_trim_y = int(height * 0.16)
    max_trim_x = int(width * 0.16)

    def count_white_edge(values: np.ndarray, limit: int) -> int:
        count = 0
        for value in values[:limit]:
            if not value:
                break
            count += 1
        return count

    top = count_white_edge(row_is_white, max_trim_y)
    bottom = count_white_edge(row_is_white[::-1], max_trim_y)
    left = count_white_edge(column_is_white, max_trim_x)
    right = count_white_edge(column_is_white[::-1], max_trim_x)

    # Never let margin cleanup shrink the content below roughly two-thirds.
    if height - top - bottom < height * 0.66 or width - left - right < width * 0.66:
        return image
    if top + bottom == 0 and left + right == 0:
        return image
    return image[top:height - bottom, left:width - right]


def _separator_score(projection: np.ndarray, fraction: float) -> tuple[float, int]:
    """Find the clearest low-ink/low-edge separator near a grid fraction."""
    size = len(projection)
    expected = round(size * fraction)
    search_radius = max(4, round(size * 0.07))
    band = max(3, round(size * 0.012))
    start = max(band, expected - search_radius)
    stop = min(size - band, expected + search_radius + 1)
    best_ratio, best_position = 1.0, expected
    for position in range(start, stop):
        left_start = max(0, position - round(size * 0.10))
        left_stop = max(left_start + 1, position - round(size * 0.035))
        right_start = min(size - 1, position + round(size * 0.035))
        right_stop = min(size, position + round(size * 0.10))
        neighbor = np.median(
            np.concatenate((projection[left_start:left_stop], projection[right_start:right_stop]))
        )
        valley = float(np.mean(projection[position - band:position + band]))
        ratio = valley / max(float(neighbor), 0.01)
        if ratio < best_ratio:
            best_ratio, best_position = ratio, position
    return best_ratio, best_position


def _detect_cover_grid(image: np.ndarray) -> tuple[int, int] | None:
    """Return a grid only when several independent cells have clear separators."""
    height, width = image.shape[:2]
    if min(height, width) < 200:
        return None
    if max(height, width) > _GRID_ANALYSIS_MAX_SIDE:
        scale = _GRID_ANALYSIS_MAX_SIDE / max(height, width)
        analysis_image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        analysis_image = image
    height, width = analysis_image.shape[:2]
    gray = cv2.cvtColor(analysis_image[..., :3], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    ink_activity = 1.0 - gray.astype(np.float32) / 255.0
    edge_activity = edges.astype(np.float32) / 255.0
    activity = 0.72 * ink_activity + 0.28 * edge_activity
    horizontal_projection = activity.mean(axis=1)
    vertical_projection = activity.mean(axis=0)
    horizontal_window = max(3, round(height * 0.006) | 1)
    vertical_window = max(3, round(width * 0.006) | 1)
    horizontal_projection = np.convolve(
        horizontal_projection,
        np.ones(horizontal_window) / horizontal_window,
        mode="same",
    )
    vertical_projection = np.convolve(
        vertical_projection,
        np.ones(vertical_window) / vertical_window,
        mode="same",
    )

    candidates: list[tuple[float, int, int]] = []
    for rows in range(1, 4):
        for columns in range(1, 4):
            if rows * columns < 2 or rows * columns > _MAX_COVERS_PER_PAGE:
                continue
            separators = []
            for index in range(1, rows):
                separators.append(_separator_score(horizontal_projection, index / rows)[0])
            for index in range(1, columns):
                separators.append(_separator_score(vertical_projection, index / columns)[0])
            if not separators:
                continue
            clear = sum(ratio < 0.55 for ratio in separators)
            if clear != len(separators):
                continue

            # Each proposed cell should contain visible content; this rejects a
            # single cover whose background happens to have one quiet band.
            cell_activity = []
            for row in range(rows):
                y0, y1 = round(row * height / rows), round((row + 1) * height / rows)
                for column in range(columns):
                    x0, x1 = round(column * width / columns), round((column + 1) * width / columns)
                    cell_activity.append(float(np.mean(ink_activity[y0:y1, x0:x1])))
            if (
                min(cell_activity) < 0.012
                or min(cell_activity) < max(cell_activity) * 0.12
            ):
                continue
            score = sum(1.0 - ratio for ratio in separators) - 0.025 * max(
                0, rows * columns - 4
            )
            candidates.append((score, rows, columns))
    if not candidates:
        return None
    _, rows, columns = max(candidates)
    return rows, columns


def _split_page_covers(
    image: np.ndarray,
    grid: tuple[int, int] | None = None,
) -> list[tuple[int | None, int | None, np.ndarray]]:
    """Split only a page with detected separators; otherwise keep it whole."""
    height, width = image.shape[:2]
    grid = _detect_cover_grid(image) if grid is None else grid
    if grid is None:
        return [(None, None, np.ascontiguousarray(image))]
    rows, columns = grid
    if (
        not isinstance(rows, int)
        or not isinstance(columns, int)
        or rows < 1
        or columns < 1
        or rows * columns < 2
        or rows * columns > _MAX_COVERS_PER_PAGE
        or height // rows < 200
        or width // columns < 200
    ):
        return [(None, None, np.ascontiguousarray(image))]
    covers: list[tuple[int | None, int | None, np.ndarray]] = []

    for row in range(rows):
        y0, y1 = round(row * height / rows), round((row + 1) * height / rows)
        cell_height = y1 - y0
        # Keep the grid inset small; white margin cleanup below removes outer gaps.
        pad_y = max(1, round(cell_height * 0.004))
        for column in range(columns):
            x0, x1 = round(column * width / columns), round((column + 1) * width / columns)
            cell_width = x1 - x0
            pad_x = max(1, round(cell_width * 0.004))
            crop = image[y0 + pad_y:y1 - pad_y, x0 + pad_x:x1 - pad_x]
            crop = _trim_white_margins(crop)
            covers.append((row + 1, column + 1, np.ascontiguousarray(crop)))

    return covers


def _make_ocr():
    requested_engine = os.environ.get("TIMSACH_OCR_ENGINE", "paddle").strip().casefold()
    if requested_engine not in {"paddle", "easyocr", "auto"}:
        raise ValueError("TIMSACH_OCR_ENGINE must be 'paddle', 'easyocr', or 'auto'.")
    if requested_engine == "easyocr":
        return None
    _log_step("Initializing PaddleOCR in the isolated OCR process.")
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise RuntimeError(
            "Chua cai PyTorch/PaddleOCR/PaddlePaddle. Hay lam theo phan cai dat trong README.md."
        ) from exc

    # paddleocr 2.x API. Vietnamese model recognizes Latin text, including English.
    # Angle classification helps with sideways/rotated text on photographed covers.
    return PaddleOCR(lang="vi", use_angle_cls=True, show_log=False)


def _make_easyocr(force: bool = False):
    """Create EasyOCR lazily so normal PaddleOCR runs do not pay its startup cost."""
    global _EASYOCR_READER, _EASYOCR_FAILED
    if not force and not _env_enabled("TIMSACH_ENABLE_EASYOCR", default=False):
        return None
    if _EASYOCR_FAILED:
        if force:
            raise RuntimeError("EasyOCR initialization already failed earlier in this run.")
        return None
    if _EASYOCR_READER is not None:
        return _EASYOCR_READER
    try:
        _log_step("Initializing optional EasyOCR fallback.")
        import easyocr

        _EASYOCR_READER = easyocr.Reader(["vi", "en"], gpu=False, verbose=False)
    except Exception as exc:
        _EASYOCR_FAILED = True
        if force:
            raise RuntimeError(
                f"EasyOCR could not be initialized: {type(exc).__name__}: {exc}"
            ) from exc
        _LOGGER.warning("Optional EasyOCR fallback could not be initialized: %s: %s", type(exc).__name__, exc)
        return None
    return _EASYOCR_READER


def _env_enabled(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off", ""}:
        return False
    raise ValueError(f"{name} must be set to true/false, 1/0, yes/no, or on/off.")


def _ocr_worker_main(connection: Connection) -> None:
    """Run Paddle/EasyOCR outside the UI and search process."""
    configure_logging()
    ocr = None
    ocr_initialized = False
    ocr_initialization_error = ""
    easyocr_only = False
    processed_images = 0
    try:
        while True:
            try:
                command, image = connection.recv()
            except EOFError:
                return
            if command == "close":
                return
            if command != "recognize":
                connection.send(("error", f"Unknown OCR worker command: {command!r}"))
                continue
            lines = None
            try:
                if not ocr_initialized:
                    try:
                        ocr = _make_ocr()
                    except Exception as paddle_error:
                        if (
                            os.environ.get(
                                "TIMSACH_OCR_ENGINE", "paddle"
                            ).strip().casefold() == "auto"
                            and _env_enabled(
                                "TIMSACH_ENABLE_EASYOCR", default=False
                            )
                        ):
                            _LOGGER.exception(
                                "PaddleOCR could not initialize; trying EasyOCR."
                            )
                            easy_reader = _make_easyocr()
                            if easy_reader is not None:
                                easyocr_only = True
                            else:
                                ocr_initialization_error = (
                                    f"PaddleOCR initialization failed "
                                    f"({type(paddle_error).__name__}: {paddle_error}); "
                                    "EasyOCR fallback could not be initialized."
                                )
                        else:
                            ocr_initialization_error = (
                                f"{type(paddle_error).__name__}: {paddle_error}"
                            )
                    finally:
                        ocr_initialized = True
                if ocr_initialization_error:
                    raise RuntimeError(
                        "OCR engine initialization previously failed: "
                        + ocr_initialization_error
                    )
                _log_step("Starting OCR for an image (%d x %d).", image.shape[1], image.shape[0])
                lines = _ocr_page(ocr, image, force_easy=easyocr_only)
                connection.send((
                    "ok",
                    [(line.text, line.confidence, line.box) for line in lines],
                ))
            except Exception as exc:
                _LOGGER.exception("OCR child failed while recognizing an image.")
                connection.send(("error", f"{type(exc).__name__}: {exc}"))
            finally:
                del image, lines
                processed_images += 1
                if processed_images % _PDF_GC_INTERVAL == 0:
                    gc.collect()
    except (BrokenPipeError, EOFError, OSError):
        return
    finally:
        connection.close()


class OCRWorkerError(RuntimeError):
    """An OCR child failed or stopped responding."""


class _OCRProcessClient:
    def __init__(self) -> None:
        try:
            timeout = float(os.environ.get("TIMSACH_OCR_TIMEOUT_SECONDS", "600"))
        except ValueError as exc:
            raise ValueError("TIMSACH_OCR_TIMEOUT_SECONDS must be a positive number.") from exc
        if timeout <= 0:
            raise ValueError("TIMSACH_OCR_TIMEOUT_SECONDS must be a positive number.")

        context = multiprocessing.get_context("spawn")
        self._connection, child_connection = context.Pipe()
        self._process = context.Process(
            target=_ocr_worker_main,
            args=(child_connection,),
            name="TimSach-OCR",
            daemon=True,
        )
        self._timeout = timeout
        self._failure: str | None = None
        self._closed = False
        try:
            self._process.start()
        except Exception as exc:
            self._connection.close()
            child_connection.close()
            raise OCRWorkerError(
                f"Could not start OCR child process: {type(exc).__name__}: {exc}"
            ) from exc
        child_connection.close()

    def __enter__(self) -> _OCRProcessClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _stop(self, force: bool = False) -> None:
        if self._closed:
            return
        try:
            if self._process.is_alive():
                if not force:
                    try:
                        self._connection.send(("close", None))
                    except (BrokenPipeError, EOFError, OSError):
                        force = True
                    if not force:
                        self._process.join(timeout=5)
                if self._process.is_alive():
                    self._process.terminate()
                    self._process.join(timeout=5)
            self._connection.close()
            if not self._process.is_alive():
                self._process.close()
        finally:
            self._closed = True

    def _fail(self, message: str) -> None:
        self._failure = message
        self._stop(force=True)
        raise OCRWorkerError(message)

    def recognize(self, image: np.ndarray) -> list[OCRLine]:
        if self._failure:
            raise OCRWorkerError(self._failure)
        if self._closed:
            raise OCRWorkerError("OCR worker is already closed.")
        try:
            self._connection.send(("recognize", image))
        except (BrokenPipeError, EOFError, OSError) as exc:
            self._fail(f"OCR child process stopped before a request: {exc}")

        deadline = time.monotonic() + self._timeout
        while not self._connection.poll(0.5):
            if not self._process.is_alive():
                self._fail(
                    f"OCR child process exited unexpectedly (exit code {self._process.exitcode})."
                )
            if time.monotonic() >= deadline:
                self._fail(
                    f"OCR child did not respond within {self._timeout:g} seconds."
                )
        try:
            status, payload = self._connection.recv()
        except (BrokenPipeError, EOFError, OSError) as exc:
            self._fail(f"Could not read the OCR child response: {exc}")
        if status != "ok":
            self._fail(f"OCR child error: {payload}")
        return [
            OCRLine(text, float(confidence), tuple(tuple(point) for point in box))
            for text, confidence, box in payload
        ]

    def close(self) -> None:
        self._stop()


def _read_ocr_result(raw: object) -> list[OCRLine]:
    """Flatten PaddleOCR 2.x output while keeping geometry and confidence."""
    lines: list[OCRLine] = []

    def visit(node: object) -> None:
        if not isinstance(node, (list, tuple)):
            return

        if len(node) == 2:
            box, recognized = node
            if isinstance(recognized, (list, tuple)) and len(recognized) >= 2:
                text_value, confidence_value = recognized[0], recognized[1]
                if isinstance(text_value, str):
                    try:
                        points_array = np.asarray(box, dtype=float)
                        confidence = float(confidence_value)
                    except (TypeError, ValueError):
                        points_array = np.empty((0, 0))
                        confidence = 0.0
                    if (
                        points_array.shape == (4, 2)
                        and np.isfinite(points_array).all()
                        and np.isfinite(confidence)
                    ):
                        text = _normalize_ocr_text(text_value)
                        useful_characters = sum(char.isalnum() for char in text)
                        adaptive_minimum = 0.35 if useful_characters <= 12 else _OCR_MIN_CONFIDENCE
                        if (
                            text
                            and text.casefold() != "none"
                            and confidence >= adaptive_minimum
                            and (useful_characters >= 2 or confidence >= 0.55)
                        ):
                            box_points = tuple(
                                (float(point[0]), float(point[1])) for point in points_array
                            )
                            lines.append(OCRLine(text, confidence, box_points))
                            return

        for child in node:
            visit(child)

    visit(raw)
    return lines


def _read_easyocr_result(raw: object) -> list[OCRLine]:
    """Convert EasyOCR's [box, text, confidence] result to the shared OCR format."""
    lines: list[OCRLine] = []
    if not isinstance(raw, (list, tuple)):
        return lines
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        try:
            points_array = np.asarray(item[0], dtype=float)
            text = _normalize_ocr_text(str(item[1]))
            confidence = float(item[2])
        except (TypeError, ValueError):
            continue
        useful_characters = sum(char.isalnum() for char in text)
        if (
            points_array.shape != (4, 2)
            or not np.isfinite(points_array).all()
            or not np.isfinite(confidence)
            or not text
            or text.casefold() == "none"
            or confidence < (0.35 if useful_characters <= 12 else _OCR_MIN_CONFIDENCE)
            or (useful_characters < 2 and confidence < 0.55)
        ):
            continue
        box = tuple((float(point[0]), float(point[1])) for point in points_array)
        lines.append(OCRLine(text, confidence, box))
    return lines


def _lines_to_text(lines: list[OCRLine]) -> str:
    return "\n".join(line.text for line in lines)


def _ocr_quality(lines: list[OCRLine]) -> tuple[int, float, float]:
    valid_characters = sum(
        character.isalnum()
        for line in lines
        for character in line.text
    )
    mean_confidence = (
        sum(line.confidence for line in lines) / len(lines) if lines else 0.0
    )
    # Ten confidence points have roughly the weight of one recognized character.
    combined_score = valid_characters + mean_confidence * 10
    return valid_characters, mean_confidence, combined_score


def _normalize_ocr_text(value: str) -> str:
    """Normalize OCR typography and whitespace without guessing missing accents."""
    value = unicodedata.normalize("NFKC", value)
    value = value.replace("\u00a0", " ").replace("\u200b", "")
    value = value.translate(str.maketrans({
        "“": '"', "”": '"', "„": '"', "‘": "'", "’": "'",
        "–": "-", "—": "-", "−": "-",
    }))
    return re.sub(r"\s+", " ", value).strip()


def _fold_cover_text(value: str) -> str:
    value = value.replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", value.casefold())
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def _looks_vietnamese(value: str) -> bool:
    if any(char in value for char in "ăâđêôơưĂÂĐÊÔƠƯáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"):
        return True
    words = _fold_cover_text(value).split()
    return any(term in words for term in ("sach", "tac", "gia", "nxb", "viet", "dich"))


def _text_variants(value: str) -> list[str]:
    """Return the OCR spelling and its accent-folded form, without duplicates."""
    normalized = _normalize_ocr_text(value)
    variants: list[str] = []
    for candidate in (normalized, _fold_cover_text(normalized)):
        candidate = _normalize_ocr_text(candidate)
        if candidate and candidate.casefold() not in {item.casefold() for item in variants}:
            variants.append(candidate)
    return variants


_COVER_NOISE_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"\b(tai\s+ban|lan\s+thu|nxb|nha\s+xuat\s+ban|ban\s+quyen|isbn|gia\s+bia|tu\s+sach)\b",
    r"\b(best\s*seller|international\s+bestseller|new\s+york\s+times|ban\s+chay|giai\s+thuong|loi\s+tua|nguoi\s+dich|dich\s+gia|special\s+edition|illustrated\s+edition)\b",
    r"^(tac\s+gia|author|written\s+by|translated\s+by|by)\b",
))

_PUBLISHER_PREFIX = re.compile(r"^(?:nxb\b|nha\s+xuat\s+ban\b)\s*[:\-]?\s*", re.I)
_PUBLISHER_ALIASES = (
    ("nha nam", "Nhã Nam"),
    ("tre", "NXB Trẻ"), ("kim dong", "NXB Kim Đồng"),
    ("tong hop", "NXB Tổng Hợp"), ("tong hop tp hcm", "NXB Tổng Hợp TP.HCM"),
    ("phu nu", "NXB Phụ Nữ"), ("van hoc", "NXB Văn Học"),
    ("the gioi", "NXB Thế Giới"), ("lao dong", "NXB Lao Động"),
    ("chinh tri quoc gia", "NXB Chính Trị Quốc Gia"),
    ("alpha books", "Alpha Books"), ("first news", "First News"),
    ("thai ha books", "Thái Hà Books"),
)
def _publisher_from_line(text: str) -> str:
    normalized = _normalize_ocr_text(text)
    folded = re.sub(r"[^a-z0-9]+", " ", _fold_cover_text(normalized)).strip()
    prefix = _PUBLISHER_PREFIX.match(folded)
    candidate = folded[prefix.end():].strip() if prefix else folded
    candidate = re.sub(r"\b(tp|thanh pho)\s*hcm\b", "tp hcm", candidate)
    best_alias = max(
        _PUBLISHER_ALIASES,
        key=lambda entry: max(
            fuzz.ratio(candidate, entry[0]),
            fuzz.token_set_ratio(candidate, entry[0]),
        ),
    )
    score = max(
        fuzz.ratio(candidate, best_alias[0]),
        fuzz.token_set_ratio(candidate, best_alias[0]),
    )
    if score >= (78 if prefix else 86):
        return best_alias[1]
    return normalized if prefix else ""


def _is_cover_noise(text: str) -> bool:
    folded = re.sub(r"[^a-z0-9]+", " ", _fold_cover_text(text))
    return any(pattern.search(folded) for pattern in _COVER_NOISE_PATTERNS)


def _is_edge_line(line: OCRLine, min_top: float, max_bottom: float) -> bool:
    span = max(1.0, max_bottom - min_top)
    edge_band = span * 0.10
    return line.top <= min_top + edge_band or line.bottom >= max_bottom - edge_band


def _extract_cover_fields(
    lines: list[OCRLine],
) -> tuple[str, str, str]:
    """Extract title, author, and publisher separately using text and geometry."""
    publishers: list[str] = []
    for line in lines:
        publisher = _publisher_from_line(line.text)
        if publisher and line.text not in publishers:
            publishers.append(line.text)
    publisher = " / ".join(publishers)
    usable = [
        line for line in lines
        if line.height > 0 and not _is_cover_noise(line.text) and not _publisher_from_line(line.text)
    ]
    if not usable:
        return "", "", publisher

    min_top = min(line.top for line in usable)
    max_bottom = max(line.bottom for line in usable)
    largest_height = max(line.height for line in usable)
    if largest_height <= 0:
        return "", "", publisher

    def word_count(line: OCRLine) -> int:
        return len(re.findall(r"[\w'-]+", line.text, flags=re.UNICODE))

    def title_score(line: OCRLine) -> float:
        words = word_count(line)
        score = 0.68 * line.height / largest_height + 0.08 * min(words, 4)
        if _is_edge_line(line, min_top, max_bottom):
            score -= 0.08
        if words == 1:
            score -= 0.03
        return score

    ranked = sorted(usable, key=lambda line: (title_score(line), line.confidence), reverse=True)
    anchor = ranked[0]
    anchor_is_suspicious = word_count(anchor) == 1 and anchor.confidence < 0.55
    anchor_is_suspicious = anchor_is_suspicious or _is_edge_line(anchor, min_top, max_bottom)
    if anchor_is_suspicious:
        def adjacent_large_lines(line: OCRLine) -> bool:
            for other in usable:
                if other is line or other.height < largest_height * 0.68:
                    continue
                vertical_gap = max(0.0, max(line.top, other.top) - min(line.bottom, other.bottom))
                horizontal_gap = max(0.0, max(line.left, other.left) - min(line.right, other.right))
                if (
                    vertical_gap <= max(line.height, other.height) * 1.8
                    and horizontal_gap <= max(line.right - line.left, other.right - other.left) * 1.8
                ):
                    return True
            return False

        alternatives = [
            line for line in usable
            if line is not anchor
            and line.height >= largest_height * 0.68
            and (word_count(line) >= 3 or adjacent_large_lines(line))
            and not _is_edge_line(line, min_top, max_bottom)
        ]
        if alternatives:
            anchor = max(alternatives, key=lambda line: (title_score(line), line.confidence))

    # Join nearby lines printed at nearly the same size, while keeping the group small.
    title_lines = [
        line for line in usable
        if line.height >= anchor.height * 0.78
        and abs(line.center_x - anchor.center_x) <= max(anchor.right - anchor.left, line.right - line.left) * 1.8
        and max(0.0, max(anchor.top, line.top) - min(anchor.bottom, line.bottom))
        <= max(anchor.height, line.height) * 1.8
    ]
    if anchor not in title_lines:
        title_lines.append(anchor)
    title_lines = sorted(title_lines, key=lambda line: (line.top, line.left))[:3]
    title = " ".join(line.text for line in title_lines)
    title_top = min(line.top for line in title_lines)
    title_bottom = max(line.bottom for line in title_lines)
    title_height = max(line.height for line in title_lines)
    title_center_x = sum(line.center_x for line in title_lines) / len(title_lines)
    title_ids = {id(line) for line in title_lines}

    author_candidates: list[tuple[float, OCRLine]] = []
    slogan_words = {
        "novel", "story", "edition", "series", "volume", "vol", "bestseller",
        "best", "selling", "inspiring", "award", "winning", "tac", "pham",
        "truyen", "sach", "loi", "tua", "dich", "gia",
    }
    for line in usable:
        if id(line) in title_ids:
            continue
        ratio = line.height / max(title_height, 1.0)
        if not 0.25 <= ratio <= 0.88 or _is_cover_noise(line.text):
            continue
        words = re.findall(r"[\w'-]+", line.text, flags=re.UNICODE)
        if not 2 <= len(words) <= 5:
            continue
        folded_words = {_fold_cover_text(word) for word in words}
        if folded_words & slogan_words:
            continue

        vertical_gap = max(0.0, max(title_top, line.top) - min(title_bottom, line.bottom))
        horizontally_aligned = abs(line.center_x - title_center_x) <= max(
            title_height * 4, (title_lines[0].right - title_lines[0].left) * 1.2
        )
        near_title = vertical_gap <= max(title_height, line.height) * 2.2 and horizontally_aligned
        initials_are_names = all(word[0].isupper() for word in words if word)
        if not near_title and not initials_are_names:
            continue

        confidence_bonus = line.confidence * 0.05
        proximity_bonus = 0.2 if near_title else 0.0
        name_bonus = 0.2 if initials_are_names else 0.0
        author_candidates.append((ratio + proximity_bonus + name_bonus + confidence_bonus, line))

    author = max(author_candidates, key=lambda pair: pair[0])[1].text if author_candidates else ""
    return title, author, publisher


def _estimate_skew_angle(image: np.ndarray) -> float:
    """Estimate a small text-baseline angle; return zero when evidence is weak."""
    gray = cv2.cvtColor(image[..., :3], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    min_line_length = max(40, round(min(gray.shape) * 0.12))
    detected = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(20, round(min(gray.shape) * 0.04)),
        minLineLength=min_line_length,
        maxLineGap=max(8, round(min(gray.shape) * 0.02)),
    )
    weighted_angles: list[tuple[float, float]] = []
    if detected is not None:
        for x0, y0, x1, y1 in detected[:, 0]:
            length = float(np.hypot(x1 - x0, y1 - y0))
            angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
            while angle <= -90:
                angle += 180
            while angle > 90:
                angle -= 180
            if 0.8 <= abs(angle) <= 15.0 and length >= min_line_length:
                weighted_angles.append((angle, length))
    if not weighted_angles:
        return 0.0
    angle = sum(value * weight for value, weight in weighted_angles) / sum(
        weight for _, weight in weighted_angles
    )
    return float(np.clip(angle, -15.0, 15.0))


def _rotate_small_angle(image: np.ndarray, angle: float) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _ocr_page(
    ocr, image: np.ndarray, *, force_easy: bool = False
) -> list[OCRLine]:
    requested_engine = os.environ.get("TIMSACH_OCR_ENGINE", "paddle").strip().casefold()
    if requested_engine not in {"paddle", "easyocr", "auto"}:
        raise ValueError("TIMSACH_OCR_ENGINE must be 'paddle', 'easyocr', or 'auto'.")
    if requested_engine == "easyocr" or force_easy:
        easy_reader = _make_easyocr(force=True)
        try:
            return _read_easyocr_result(
                easy_reader.readtext(image, detail=1, paragraph=False)
            )
        except Exception as exc:
            raise RuntimeError(f"EasyOCR failed: {type(exc).__name__}: {exc}") from exc

    try:
        lines = _read_ocr_result(ocr.ocr(image, cls=True))
    except Exception as paddle_error:
        if (
            requested_engine != "auto"
            or not _env_enabled("TIMSACH_ENABLE_EASYOCR", default=False)
        ):
            raise
        _LOGGER.exception("PaddleOCR failed; attempting the enabled EasyOCR fallback.")
        easy_reader = _make_easyocr()
        if easy_reader is None:
            raise RuntimeError(
                f"PaddleOCR failed ({type(paddle_error).__name__}: {paddle_error}); "
                "EasyOCR fallback could not be initialized."
            ) from paddle_error
        try:
            _log_step("Using EasyOCR after a PaddleOCR inference failure.")
            return _read_easyocr_result(
                easy_reader.readtext(image, detail=1, paragraph=False)
            )
        except Exception as easy_error:
            raise RuntimeError(
                f"PaddleOCR failed ({type(paddle_error).__name__}: {paddle_error}); "
                f"EasyOCR fallback failed ({type(easy_error).__name__}: {easy_error})."
            ) from easy_error
    best_count, best_confidence, best_score = _ocr_quality(lines)
    try:
        max_retries = int(os.environ.get("TIMSACH_OCR_MAX_RETRIES", "2"))
    except ValueError as exc:
        raise ValueError("TIMSACH_OCR_MAX_RETRIES must be 0, 1, or 2.") from exc
    if max_retries not in {0, 1, 2}:
        raise ValueError("TIMSACH_OCR_MAX_RETRIES must be 0, 1, or 2.")

    retry_count = 0
    weak_result = best_count < 3 or best_confidence < 0.50
    if weak_result and retry_count < max_retries:
        skew = _estimate_skew_angle(image)
        if abs(skew) >= 1.0:
            _log_step("Retrying OCR with a small-angle correction (%.2f degrees).", skew)
            rotated = _rotate_small_angle(image, -skew)
            candidate_lines = _read_ocr_result(ocr.ocr(rotated, cls=True))
            candidate_count, candidate_confidence, candidate_score = _ocr_quality(candidate_lines)
            if candidate_score > best_score:
                lines = candidate_lines
                best_count, best_confidence, best_score = (
                    candidate_count, candidate_confidence, candidate_score
                )
            retry_count += 1
            del rotated, candidate_lines
            weak_result = best_count < 3 or best_confidence < 0.50

    if weak_result and retry_count < max_retries:
        _log_step("Retrying OCR with a 90-degree rotation.")
        rotated = np.ascontiguousarray(np.rot90(image, k=1))
        candidate_lines = _read_ocr_result(ocr.ocr(rotated, cls=True))
        candidate_count, candidate_confidence, candidate_score = _ocr_quality(candidate_lines)
        if candidate_score > best_score:
            lines = candidate_lines
            best_count, best_confidence, best_score = (
                candidate_count, candidate_confidence, candidate_score
            )
        del rotated, candidate_lines

    # EasyOCR is only a rescue path for short/uncertain PaddleOCR reads. This
    # keeps the common path fast while giving artistic Vietnamese text a second
    # detector/recognizer with a different model family.
    if (
        requested_engine == "auto"
        and _env_enabled("TIMSACH_ENABLE_EASYOCR", default=False)
        and (best_count < 6 or best_confidence < 0.55)
    ):
        easy_reader = _make_easyocr()
        if easy_reader is not None:
            try:
                _log_step("PaddleOCR result is weak; trying EasyOCR fallback.")
                easy_lines = _read_easyocr_result(
                    easy_reader.readtext(image, detail=1, paragraph=False)
                )
                easy_score = _ocr_quality(easy_lines)[2]
                if easy_score > best_score:
                    lines = easy_lines
            except Exception:
                _LOGGER.exception("Optional EasyOCR fallback failed; keeping PaddleOCR result.")
    return lines


def _extract_keywords(text: str) -> tuple[list[str], object | None]:
    global _KEYBERT_MODEL, _KEYBERT_INIT_FAILED, _KEYBERT_INIT_ERROR
    if not _env_enabled("TIMSACH_ENABLE_KEYBERT", default=False):
        return [], _KEYBERT_MODEL
    clean_text = re.sub(r"\s+", " ", text).strip()
    if not clean_text:
        return [], _KEYBERT_MODEL

    model = _KEYBERT_MODEL
    if model is None:
        if _KEYBERT_INIT_FAILED:
            raise RuntimeError(
                f"KeyBERT initialization previously failed: {_KEYBERT_INIT_ERROR}"
            )
        try:
            _log_step("Initializing KeyBERT for fallback keyword extraction.")
            from keybert import KeyBERT

            # Use a multilingual model because covers contain Vietnamese and English.
            sentence_model = _get_semantic_model()
            model = KeyBERT(
                model=sentence_model or "paraphrase-multilingual-MiniLM-L12-v2"
            )
            _KEYBERT_MODEL = model
        except Exception as exc:
            _KEYBERT_INIT_FAILED = True
            _KEYBERT_INIT_ERROR = f"{type(exc).__name__}: {exc}"
            _LOGGER.exception("KeyBERT could not be initialized.")
            raise RuntimeError(
                f"KeyBERT initialization failed: {_KEYBERT_INIT_ERROR}"
            ) from exc

    _log_step("Extracting fallback keywords.")
    try:
        extracted = model.extract_keywords(
            clean_text,
            keyphrase_ngram_range=(2, 5),
            stop_words=None,
            top_n=8,
            use_mmr=True,
            diversity=0.35,
        )
    except Exception:
        _LOGGER.exception("KeyBERT keyword extraction failed.")
        raise
    keywords = [phrase.strip() for phrase, _ in extracted if phrase.strip()]
    return keywords, model


def _fallback_query_terms(
    keywords: list[str], title: str, author: str, publisher: str = ""
) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for phrase in [title, author, publisher, *keywords[:8]]:
        normalized = re.sub(r"[^\w\s'-]", " ", phrase, flags=re.UNICODE).strip()
        for token in normalized.split():
            folded = token.casefold()
            if folded not in seen:
                terms.append(token)
                seen.add(folded)
            if len(terms) == 8:
                return terms
    return terms


def _search_cache_db_path() -> Path | None:
    global _SEARCH_CACHE_PATH
    if _SEARCH_CACHE_PATH is not None:
        return _SEARCH_CACHE_PATH

    roots: list[Path] = []
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        roots.append(Path(local_app_data) / "TimSachTuAnhBia")
    roots.extend((
        Path(__file__).resolve().parent / ".cache",
        Path(tempfile.gettempdir()) / "TimSachTuAnhBia-cache",
    ))

    for root in roots:
        try:
            root.mkdir(parents=True, exist_ok=True)
            db_path = root / "search_cache.sqlite3"
            connection = sqlite3.connect(db_path, timeout=2)
            try:
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS search_cache (
                        source TEXT NOT NULL,
                        query TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        payload TEXT NOT NULL,
                        PRIMARY KEY (source, query)
                    )"""
                )
                connection.commit()
            finally:
                connection.close()
            _SEARCH_CACHE_PATH = db_path
            return db_path
        except (OSError, sqlite3.Error):
            continue
    return None


def _load_search_cache(source: str, query: str) -> list[dict[str, str]] | None:
    db_path = _search_cache_db_path()
    if db_path is None:
        return None

    connection = None
    try:
        connection = sqlite3.connect(db_path, timeout=2)
        connection.execute("PRAGMA busy_timeout = 2000")
        row = connection.execute(
            "SELECT created_at, payload FROM search_cache WHERE source = ? AND query = ?",
            (source, query),
        ).fetchone()
        if row is None:
            return None
        created_at, payload = row
        cached = json.loads(payload)
        if time.time() - created_at >= _SEARCH_CACHE_TTL_SECONDS:
            connection.execute(
                "DELETE FROM search_cache WHERE source = ? AND query = ?",
                (source, query),
            )
            connection.commit()
            return None

        if not isinstance(cached, list) or not cached:
            connection.execute(
                "DELETE FROM search_cache WHERE source = ? AND query = ?",
                (source, query),
            )
            connection.commit()
            return None
        valid = [
            {**item, "source": source, "query": query}
            for item in cached
            if isinstance(item, dict)
            and urlparse(str(item.get("href", ""))).scheme in {"http", "https"}
            and urlparse(str(item.get("href", ""))).hostname
        ]
        return valid or None
    except (OSError, sqlite3.Error, json.JSONDecodeError, TypeError):
        return None
    finally:
        if connection is not None:
            connection.close()


def _save_search_cache(
    source: str, query: str, results: list[dict[str, str]]
) -> None:
    if not results:
        return
    db_path = _search_cache_db_path()
    if db_path is None:
        return

    cache_fields = (
        "title", "href", "body", "source", "query", "canonical_title",
        "canonical_author", "query_group",
    )
    payload = json.dumps(
        [{key: item.get(key, "") for key in cache_fields} for item in results],
        ensure_ascii=False,
    )
    connection = None
    try:
        connection = sqlite3.connect(db_path, timeout=2)
        connection.execute("PRAGMA busy_timeout = 2000")
        connection.execute(
            """INSERT OR REPLACE INTO search_cache (source, query, created_at, payload)
               VALUES (?, ?, ?, ?)""",
            (source, query, time.time(), payload),
        )
        connection.execute(
            "DELETE FROM search_cache WHERE created_at < ?",
            (time.time() - _SEARCH_CACHE_TTL_SECONDS,),
        )
        connection.commit()
    except (OSError, sqlite3.Error, TypeError):
        pass
    finally:
        if connection is not None:
            connection.close()


def _book_query_term(text: str) -> str:
    folded = _fold_cover_text(text)
    if re.search(
        r"\b(cua|va|nhung|nguoi|sach|duoc|trong|voi|tac gia|hanh phuc|khong)\b", folded
    ):
        return "sách ebook"
    return "book"


def _get_semantic_model():
    global _SEMANTIC_MODEL, _SEMANTIC_MODEL_FAILED
    if not _env_enabled("TIMSACH_ENABLE_SEMANTIC", default=False):
        return None
    if _SEMANTIC_MODEL is not None or _SEMANTIC_MODEL_FAILED:
        return _SEMANTIC_MODEL

    try:
        _log_step("Loading optional multilingual semantic model.")
        from sentence_transformers import SentenceTransformer

        _SEMANTIC_MODEL = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    except Exception as exc:
        _SEMANTIC_MODEL_FAILED = True
        _LOGGER.warning("Semantic model could not be loaded: %s: %s", type(exc).__name__, exc)
    return _SEMANTIC_MODEL


def _semantic_similarity_scores(
    cover_text: str, results: list[dict[str, str]]
) -> list[float]:
    if (
        not results
        or not cover_text.strip()
        or not _env_enabled("TIMSACH_ENABLE_SEMANTIC", default=False)
    ):
        return [0.0] * len(results)

    model = _get_semantic_model()
    if model is None:
        return [0.0] * len(results)

    candidates = [
        f"{item.get('title', '')}. {item.get('body', '')}".strip()
        for item in results
    ]
    try:
        _log_step("Scoring search results with semantic similarity.")
        embeddings = model.encode(
            [cover_text, *candidates],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        similarities = np.asarray(embeddings[1:]) @ np.asarray(embeddings[0])
        return [float(score) for score in similarities]
    except Exception as exc:
        _LOGGER.warning("Semantic scoring failed; using fuzzy ranking: %s: %s", type(exc).__name__, exc)
        return [0.0] * len(results)


def _link_category(item: dict[str, str]) -> tuple[str, float]:
    """Prefer trusted book domains, then result titles, then snippet hints."""
    url = item.get("href", "")
    host = (urlparse(url).hostname or "").casefold().removeprefix("www.")
    title = _fold_cover_text(item.get("title", ""))
    body = _fold_cover_text(item.get("body", ""))

    def domain_matches(domains: tuple[str, ...]) -> bool:
        return any(host == domain or host.endswith("." + domain) for domain in domains)

    ebook_domains = (
        "waka.vn", "fonos.vn", "miki.vn", "books.google.com", "archive.org",
        "gutenberg.org", "openlibrary.org",
    )
    if domain_matches(ebook_domains) or "sachvui" in host or "dtv-ebook" in host:
        return "ebook", 0.40

    bookstore_domains = (
        "fahasa.com", "tiki.vn", "nhasachphuongnam.com", "vinabook.com",
        "nhanam.vn", "nxbkimdong.com.vn", "nxbtre.com.vn", "amazon.com",
    )
    is_publisher_domain = bool(re.search(r"(?:^|\.)nxb[a-z0-9-]*\.[a-z.]", host))
    if is_publisher_domain or domain_matches(bookstore_domains):
        return "sales", 0.25
    # Marketplace results are only classified as book sales when their title
    # identifies books or a publisher; the domain alone is too broad.
    book_terms = r"\b(sach|ebook|nxb|nha xuat ban|book|books|novel)\b"
    if domain_matches(("shopee.vn",)) and re.search(book_terms, title):
        return "sales", 0.25

    review_domains = ("goodreads.com", "spiderum.com", "tramdoc.vn", "reviewsach.net")
    if domain_matches(review_domains):
        return "review", 0.12
    is_video_review = bool(re.search(r"\b(review sach|tom tat sach)\b", title))
    if domain_matches(("youtube.com", "youtu.be")) and is_video_review:
        return "review", 0.12

    # Use titles as the main textual signal. Snippets are weaker and only
    # consulted for specific book-related phrases, never a bare generic word.
    if re.search(r"\b(ebook|e book|epub|pdf|doc sach online|doc sach truc tuyen|sach dien tu)\b", title):
        return "ebook", 0.40
    if re.search(r"\b(review sach|tom tat sach|danh gia sach|cam nhan ve sach|nhan xet sach|book review|reader review)\b", title):
        return "review", 0.12
    if re.search(r"\b(mua sach|nha sach|dat mua sach|nxb|nha xuat ban|bookstore)\b", title):
        return "sales", 0.25

    if re.search(r"\b(ebook|e book|epub|pdf|doc sach online|doc sach truc tuyen|sach dien tu)\b", body):
        return "ebook", 0.40
    if re.search(r"\b(review sach|tom tat sach|danh gia sach|cam nhan ve sach|nhan xet sach|book review)\b", body):
        return "review", 0.12
    if re.search(r"\b(mua sach|nha sach|dat mua sach|gia ban sach|bookstore)\b", body):
        return "sales", 0.25

    return "other", 0.0


def _normalize_search_query(query: str) -> str:
    """Build a stable cache key for equivalent search queries."""
    folded = _fold_cover_text(query)
    return re.sub(r"\s+", " ", folded).strip()


def _rank_grouped_search_results(
    results: list[dict[str, str]],
    keywords: list[str],
    title: str,
    author: str,
    cover_text: str,
) -> list[dict[str, str]]:
    """Return relevant results grouped by link type, up to three per group."""
    if not results:
        return []

    _select_search_result(results, keywords, title, author, cover_text, 0)
    eligible = [
        item for item in results
        if item.get("relevance_gate") == "pass"
        and item.get("href")
    ]
    groups: dict[str, list[dict[str, str]]] = {
        "ebook": [], "sales": [], "review": [], "other": [],
    }
    for item in eligible:
        category = item.get("link_category", "other")
        if category not in groups:
            category = "other"
        item["link_category"] = category
        groups[category].append(item)

    ordered: list[dict[str, str]] = []
    for category in ("ebook", "sales", "review", "other"):
        ranked = sorted(
            groups[category],
            key=lambda item: (
                float(item.get("final_score", item.get("book_match_score", "0"))),
                float(item.get("book_match_score", "0")),
            ),
            reverse=True,
        )
        for group_rank, item in enumerate(ranked[:3], start=1):
            item["group_rank"] = str(group_rank)
            ordered.append(item)
    return ordered


def _is_social_url(url: str, title: str = "") -> bool:
    host = (urlparse(url).hostname or "").casefold().removeprefix("www.")
    if host == "youtube.com" or host.endswith(".youtube.com") or host in {"youtu.be", "www.youtu.be"}:
        title_text = _fold_cover_text(title)
        if re.search(r"\b(review sach|tom tat sach)\b", title_text):
            return False
        return True
    return any(host == domain or host.endswith("." + domain) for domain in (
        "tiktok.com", "pinterest.com",
    ))


def _fuzzy_score(left: str, right: str) -> float:
    if not left.strip() or not right.strip():
        return 0.0
    left = _fold_cover_text(left)
    right = _fold_cover_text(right)
    token_score = fuzz.token_set_ratio(left, right)
    partial_score = fuzz.partial_ratio(left, right)
    return max(token_score, partial_score) / 100.0


def _select_search_result(
    results: list[dict[str, str]], keywords: list[str], title: str, author: str,
    cover_text: str, _: int,
) -> dict[str, str] | None:
    if not results:
        return None

    fuzzy_title_source = title or " ".join(keywords[:5]) or cover_text
    fuzzy_rows: list[tuple[float, float]] = []
    for item in results:
        result_title = item.get("canonical_title") or item.get("title", "")
        result_author = item.get("canonical_author", "")
        result_description = f"{result_title}. {result_author}. {item.get('body', '')}"
        author_source = result_author or result_description
        fuzzy_rows.append((
            max(
                _fuzzy_score(fuzzy_title_source, result_title),
                _fuzzy_score(fuzzy_title_source, result_description),
            ),
            _fuzzy_score(author, author_source) if author else 0.0,
        ))

    # Use semantics on ambiguous title matches or when title looks right but
    # the expected author is missing from the result text.
    use_semantic = _env_enabled("TIMSACH_ENABLE_SEMANTIC", default=False) and any(
        0.35 <= title_score <= 0.65 or (author and author_score < 0.28 and title_score >= 0.65)
        for title_score, author_score in fuzzy_rows
    )
    semantic_scores = (
        _semantic_similarity_scores(cover_text, results)
        if use_semantic else [0.0] * len(results)
    )
    eligible: list[tuple[float, float, dict[str, str]]] = []
    for rank, item in enumerate(results, start=1):
        title_score, author_score = fuzzy_rows[rank - 1]
        semantic_score = semantic_scores[rank - 1]

        # Title match is the base score. Author and semantic signals only add
        # support when they actually match; missing/misread author text cannot
        # drag an otherwise good title match below the gate.
        weighted_score = 0.80 * title_score
        score_weight = 0.80
        if author and author_score >= 0.28:
            weighted_score += 0.15 * author_score
            score_weight += 0.15
        if use_semantic and semantic_score >= 0.50:
            weighted_score += 0.10 * semantic_score
            score_weight += 0.10
        book_match_score = weighted_score / score_weight if score_weight else title_score

        # Keep a modest title floor to reject unrelated devices/pages while
        # accepting OCR variance, truncated web titles, and missing authors.
        qualified = (
            bool(title or keywords)
            and title_score >= 0.30
            and book_match_score >= 0.30
            and not (
                author
                and item.get("canonical_author", "").strip()
                and author_score < 0.62
            )
        )
        category, category_bonus = _link_category(item)
        item["book_match_score"] = f"{book_match_score:.3f}"
        item["title_match_score"] = f"{title_score:.3f}"
        item["author_match_score"] = f"{author_score:.3f}"
        item["semantic_match_score"] = f"{semantic_score:.3f}"
        item["link_category"] = category
        item["category_priority_score"] = f"{category_bonus:.2f}"
        item["relevance_gate"] = "pass" if qualified else "reject"
        if qualified:
            eligible.append((book_match_score, category_bonus, item))

    if not eligible:
        return None

    for book_score, category_bonus, item in eligible:
        item["final_score"] = f"{book_score + category_bonus:.3f}"

    # Prefer the highest available link category, then rank within it by
    # book-match plus the explicit category bonus. Other relevant pages remain
    # a final fallback and social links receive a small penalty when alternatives exist.
    available_categories = {item[2]["link_category"] for item in eligible}
    chosen_category = next((category for category in ("ebook", "sales", "review", "other")
                            if category in available_categories), "other")
    same_category = [item for item in eligible if item[2]["link_category"] == chosen_category]
    has_non_social_option = any(
        not _is_social_url(item[2].get("href", ""), item[2].get("title", ""))
        for item in same_category
    )
    ranked: list[tuple[float, float, dict[str, str]]] = []
    for book_score, category_bonus, item in same_category:
        social_penalty = -0.10 if has_non_social_option and _is_social_url(
            item.get("href", ""), item.get("title", "")
        ) else 0.0
        final_score = book_score + category_bonus + social_penalty
        item["category_priority_score"] = f"{category_bonus + social_penalty:.2f}"
        item["final_score"] = f"{final_score:.3f}"
        ranked.append((final_score, book_score, item))
    return max(ranked, key=lambda value: (value[0], value[1]))[2]


def _correct_fields_from_search(
    title: str,
    author: str,
    publisher: str,
    results: list[dict[str, str]],
) -> tuple[str, str, str]:
    """Use canonical book metadata to correct a plausible OCR title/author pair."""
    candidates: list[tuple[float, float, dict[str, str]]] = []
    for item in results:
        canonical_title = item.get("canonical_title", "").strip()
        canonical_author = item.get("canonical_author", "").strip()
        if not canonical_title:
            continue
        title_score = _fuzzy_score(title, canonical_title)
        author_score = _fuzzy_score(author, canonical_author) if author and canonical_author else 0.0
        if title_score < 0.58:
            continue
        combined = 0.78 * title_score + (0.22 * author_score if canonical_author and author else 0.0)
        candidates.append((combined, title_score, item))
    if not candidates:
        return title, author, publisher

    _, title_score, best = max(candidates, key=lambda value: (value[0], value[1]))
    canonical_title = best.get("canonical_title", "").strip()
    canonical_author = best.get("canonical_author", "").strip()
    corrected_title = canonical_title if title_score >= 0.68 else title
    author_score = _fuzzy_score(author, canonical_author) if author and canonical_author else 0.0
    corrected_author = (
        canonical_author
        if canonical_author and (
            not author
            or author_score < 0.995
            or canonical_author.casefold() != author.casefold()
        )
        else author
    )
    return corrected_title, corrected_author, publisher


def _search_best_link(
    keywords: list[str], text: str, title: str = "", author: str = "",
    keyword_callback: Callable[[], list[str]] | None = None, publisher: str = "",
) -> tuple[str, str, list[dict[str, str]], bool]:
    if not keywords and not title and not author and keyword_callback is None:
        return "", "Khong co du thong tin de tim kiem.", [], False

    try:
        import requests
    except ImportError as exc:
        raise RuntimeError("Chua cai requests. Hay lam theo README.md.") from exc

    exact_queries: list[tuple[int, str]] = []
    if title:
        title_variants = _text_variants(title)
        author_variants = _text_variants(author) if author else [""]
        for title_variant in title_variants:
            for author_variant in author_variants:
                exact_title = f'"{title_variant}"'
                exact_author = f' "{author_variant}"' if author_variant else ""
                prefix = f"{exact_title}{exact_author}"
                exact_queries.extend((
                    (1, f'{prefix} (ebook OR pdf OR epub)'),
                    (2, f'{prefix} (sách OR tiki OR fahasa)'),
                    (3, f'{prefix} (review OR "đánh giá")'),
                ))

    def deduplicate_queries(queries: list[tuple[int, str]]) -> list[tuple[int, str]]:
        unique: list[tuple[int, str]] = []
        seen: set[str] = set()
        for tier, query in queries:
            query = query.strip()
            if query and query not in seen:
                unique.append((tier, query))
                seen.add(query)
        return unique

    exact_queries = deduplicate_queries(exact_queries)
    directional_suffix = {
        1: '(ebook OR pdf OR epub OR "read online" OR "doc sach")',
        2: '(bookstore OR "buy book" OR fahasa OR tiki OR nxb OR "nha sach")',
        3: '(review OR "book review" OR summary OR "danh gia" OR "cam nhan" OR "tom tat")',
    }
    exact_queries = [
        (tier, f"{query} {directional_suffix.get(tier, '')}".strip())
        for tier, query in exact_queries
    ]
    cse_api_key, cse_id = _google_search_credentials()
    cse_api_disabled = False
    metadata_query = f"intitle:{title}" if title else ""
    if metadata_query and author:
        metadata_query += f" inauthor:{author}"
    seen_links: set[str] = set()
    found_results: list[dict[str, str]] = []
    last_error = ""
    search_diagnostics: dict[str, str] = {}
    network_requested = False

    def query_group(query_tier: int, query: str) -> str:
        if query_tier == 1:
            return "ebook"
        if query_tier == 2:
            return "sales"
        if query_tier == 3:
            return "review"
        folded_query = _normalize_search_query(query)
        if re.search(r"\b(ebook|pdf|epub|read online|doc sach)\b", folded_query):
            return "ebook"
        if re.search(r"\b(bookstore|buy book|fahasa|tiki|nxb|nha sach)\b", folded_query):
            return "sales"
        if re.search(r"\b(review|summary|danh gia|cam nhan|tom tat)\b", folded_query):
            return "review"
        return "other"

    def grouped_results() -> list[dict[str, str]]:
        return _rank_grouped_search_results(
            found_results, keywords, title, author, text
        )

    def run_queries(queries: list[tuple[int, str]]) -> tuple[str, str, list[dict[str, str]]] | None:
        nonlocal last_error, network_requested, cse_api_disabled

        def choose_winner() -> tuple[str, str, list[dict[str, str]]] | None:
            ranked_results = grouped_results()
            selected = ranked_results[0] if ranked_results else None
            if selected is None:
                return None
            return (
                selected["href"],
                f"{selected.get('source', '')}: {selected.get('query', '')}",
                ranked_results,
            )

        for query_tier, query in queries:
            group = query_group(query_tier, query)
            for source in ("Google Books", "Google Search", "Google CSE", "DuckDuckGo"):
                try:
                    if source == "Google CSE" and (
                        not cse_api_key or not cse_id or cse_api_disabled
                    ):
                        continue
                    provider_query = metadata_query if source == "Google Books" else query
                    if source == "Google Books" and provider_query:
                        provider_query = f"{provider_query} {group}"
                    if source == "Google Books" and not provider_query:
                        continue
                    cache_source = f"{group}:{source}"
                    cache_query = _normalize_search_query(provider_query)
                    cached_results = _load_search_cache(cache_source, cache_query)
                    from_cache = cached_results is not None
                    tier_results = cached_results or []
                    if not from_cache:
                        _log_step(
                            "Searching %s for: %s",
                            source,
                            provider_query[:180],
                        )
                        if source == "Google Books":
                            network_requested = True
                            params = {"q": provider_query, "maxResults": 5, "printType": "books"}
                            if _looks_vietnamese(title or text):
                                params["langRestrict"] = "vi"
                            with requests.get(
                                "https://www.googleapis.com/books/v1/volumes",
                                params=params, timeout=15,
                            ) as response:
                                response.raise_for_status()
                                payload = response.json()
                            if not payload.get("items") and "langRestrict" in params:
                                params.pop("langRestrict", None)
                                with requests.get(
                                    "https://www.googleapis.com/books/v1/volumes",
                                    params=params, timeout=15,
                                ) as response:
                                    response.raise_for_status()
                                    payload = response.json()
                            for volume in payload.get("items", [])[:5]:
                                info = volume.get("volumeInfo", {})
                                href = info.get("infoLink", "")
                                if not href:
                                    continue
                                book_title = info.get("title", "")
                                authors = info.get("authors", [])
                                body = " | ".join([
                                    ", ".join(authors), info.get("publisher", ""),
                                    info.get("description", "")[:500],
                                ]).strip(" |")
                                tier_results.append({
                                    "title": book_title, "href": href, "body": body,
                                    "source": source, "query": provider_query,
                                    "canonical_title": book_title,
                                    "canonical_author": ", ".join(authors),
                                })
                        elif source == "Google Search":
                            from googlesearch import search

                            _wait_for_google_search_slot()
                            network_requested = True
                            google_results = search(
                                query,
                                lang="vi",
                                region="vn",
                                advanced=True,
                                num_results=5,
                                sleep_interval=2,
                            )
                            for item in google_results or []:
                                href = getattr(item, "url", "")
                                if not href:
                                    continue
                                tier_results.append({
                                    "title": getattr(item, "title", ""),
                                    "href": href,
                                    "body": getattr(item, "description", ""),
                                    "source": source,
                                    "query": query,
                                })
                        elif source == "Google CSE":
                            network_requested = True
                            with requests.get(
                                "https://www.googleapis.com/customsearch/v1",
                                params={
                                    "key": cse_api_key, "cx": cse_id, "q": query,
                                    "lr": "lang_vi", "gl": "vn", "num": 5,
                                }, timeout=15,
                            ) as response:
                                if not response.ok:
                                    try:
                                        api_message = response.json().get("error", {}).get("message", "")
                                    except (ValueError, AttributeError):
                                        api_message = ""
                                    if response.status_code in {401, 403}:
                                        cse_api_disabled = True
                                    message = f"Google CSE HTTP {response.status_code}"
                                    if api_message:
                                        message += f": {api_message}"
                                    raise RuntimeError(message)
                                payload = response.json()
                            for item in payload.get("items", [])[:5]:
                                href = item.get("link", "")
                                if href:
                                    tier_results.append({
                                        "title": item.get("title", ""),
                                        "href": href,
                                        "body": item.get("snippet", ""),
                                        "source": source,
                                        "query": query,
                                    })
                        else:
                            from ddgs import DDGS

                            searcher = DDGS(timeout=15)
                            network_requested = True
                            ddgs_results = searcher.text(
                                query,
                                max_results=5,
                                safesearch="off",
                                backend="auto",
                            )
                            for item in ddgs_results or []:
                                href = item.get("href") or item.get("url") or ""
                                if not href:
                                    continue
                                tier_results.append({
                                    "title": item.get("title", ""),
                                    "href": href,
                                    "body": item.get("body", ""),
                                    "source": source,
                                    "query": query,
                                })

                    # Reject malformed URLs before ranking; a cache hit is revalidated too.
                    tier_results = [
                        item for item in tier_results
                        if item.get("href")
                        and urlparse(item["href"]).scheme in {"http", "https"}
                        and urlparse(item["href"]).hostname
                    ]
                    if not tier_results:
                        last_error = f"{source} khong tra ve ket qua moi cho: {query}"
                        search_diagnostics[source] = last_error
                        continue

                    # Cache each directional group independently; ranking happens
                    # after all providers have contributed candidates.
                    if not from_cache:
                        _save_search_cache(cache_source, cache_query, tier_results[:10])
                    for item in tier_results:
                        item.setdefault("source", source)
                        item.setdefault("query", provider_query)
                        item.setdefault("query_group", group)
                        for score_key in (
                            "book_match_score", "title_match_score", "author_match_score",
                            "semantic_match_score", "link_category", "category_priority_score",
                            "relevance_gate", "final_score",
                        ):
                            item.pop(score_key, None)
                        href = item.get("href", "")
                        if href in seen_links:
                            continue
                        seen_links.add(href)
                        found_results.append(item)
                except Exception as exc:  # blocks/rate limits should not stop the other source/pages
                    details = re.sub(r"\s+", " ", str(exc)).strip()[:180]
                    last_error = f"Loi {source} ({type(exc).__name__}): {details} | Query: {query}"
                    search_diagnostics[source] = last_error
        if found_results:
            winner = choose_winner()
            if winner is not None:
                return winner
        return None

    run_queries(exact_queries)

    # First loosen the query without adding KeyBERT terms or Boolean operators.
    simple_terms = [term for term in (title, author) if term.strip()]
    if simple_terms and len(found_results) < 10:
        simple_terms.append("sách" if _book_query_term(text) != "book" else "book")
        simple_query = " ".join(simple_terms)
        run_queries([(4, simple_query)])

    # Retry with only the title if OCR got the author wrong or query terms
    # from the cover make the search too restrictive.
    if title and len(found_results) < 10:
        run_queries([(4, variant) for variant in _text_variants(title)])

    if keyword_callback is not None and not keywords:
        try:
            keywords = keyword_callback()
        except Exception as exc:
            details = re.sub(r"\s+", " ", str(exc)).strip()[:160]
            last_error = f"KeyBERT du phong loi: {type(exc).__name__}: {details}"

    fallback_terms = _fallback_query_terms(keywords, title, author, publisher)
    if fallback_terms and len(found_results) < 10:
        fallback_query = " ".join([*fallback_terms, _book_query_term(text)])
        if not any(query == fallback_query for _, query in exact_queries):
            run_queries([(5, fallback_query)])

    if found_results:
        ranked_results = grouped_results()
        first = ranked_results[0] if ranked_results else found_results[0]
        return (
            first["href"],
            f"{first.get('source', '')}: {first.get('query', '')}",
            ranked_results or found_results[:10],
            network_requested,
        )

    if not exact_queries and not fallback_terms:
        last_error = last_error or "Khong co du thong tin de tim kiem."
    no_links_note = (
        "Không lấy được link nào từ công cụ tìm kiếm (API/mạng lỗi hoặc query không trả kết quả)."
    )
    if last_error:
        detail = " | ".join(search_diagnostics.values()) or last_error
        no_links_note += " Chi tiết: " + detail[:900]
    return "", no_links_note, [], network_requested




def process_pdf(
    pdf_bytes: bytes,
    output_path: str | Path = "ket_qua.txt",
    progress_callback: ProgressCallback | None = None,
) -> list[CoverResult]:
    """Process detected cover cells, or the whole page when no grid is evident."""
    if not pdf_bytes:
        raise ValueError("File PDF dang rong.")

    _log_step("Opening PDF document (%d bytes).", len(pdf_bytes))
    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError("Khong mo duoc PDF. Hay kiem tra file co bi hong khong.") from exc

    results: list[CoverResult] = []
    ocr_worker: _OCRProcessClient | None = None
    ocr_failure = ""
    ocr_worker_recovery_attempted = False

    try:
        if document.page_count == 0:
            raise ValueError("PDF khong co trang nao.")

        try:
            _log_step("Starting isolated OCR child process.")
            ocr_worker = _OCRProcessClient()
        except OCRWorkerError as exc:
            ocr_failure = str(exc)
            _LOGGER.error("OCR worker startup failed: %s", ocr_failure)
        total = document.page_count
        for page_number, page in enumerate(document, start=1):
            _log_step("Preparing PDF page %d of %d.", page_number, total)
            page_image = _prepare_page(page)
            detected_grid = _detect_cover_grid(page_image)
            covers = (
                _split_page_covers(page_image, detected_grid)
                if detected_grid is not None
                else [(None, None, np.ascontiguousarray(page_image))]
            )
            _log_step(
                "Page %d produced %d cover candidate(s).",
                page_number,
                len(covers),
            )
            while covers:
                row, column, cover_image = covers.pop(0)
                cover_number = len(results) + 1
                if progress_callback:
                    progress_total = max(total, cover_number)
                    location = (
                        f"trang {page_number}, hang {row}, cot {column}"
                        if row is not None and column is not None
                        else f"trang {page_number}, nguyen trang"
                    )
                    progress_callback(
                        cover_number,
                        progress_total,
                        f"Bia {cover_number}/{progress_total} ({location}): OCR va tim kiem",
                    )
                if ocr_failure:
                    ocr_lines = []
                else:
                    try:
                        assert ocr_worker is not None
                        _log_step(
                            "Sending cover %d on page %d to the OCR child.",
                            cover_number,
                            page_number,
                        )
                        ocr_lines = ocr_worker.recognize(cover_image)
                    except OCRWorkerError as exc:
                        if ocr_worker_recovery_attempted:
                            ocr_failure = f"OCR worker failed after recovery: {exc}"
                            _LOGGER.error(
                                "OCR worker failed after its one recovery attempt: %s",
                                exc,
                            )
                            ocr_lines = []
                        else:
                            ocr_worker_recovery_attempted = True
                            _log_step(
                                "OCR worker failed on cover %d (page %d); attempting one restart: %s",
                                cover_number,
                                page_number,
                                exc,
                            )
                            if ocr_worker is not None:
                                try:
                                    ocr_worker.close()
                                except Exception:
                                    _LOGGER.exception(
                                        "Could not close the failed OCR worker before recovery."
                                    )
                            ocr_worker = None
                            try:
                                ocr_worker = _OCRProcessClient()
                                _log_step(
                                    "OCR worker restarted; retrying cover %d on page %d.",
                                    cover_number,
                                    page_number,
                                )
                                ocr_lines = ocr_worker.recognize(cover_image)
                            except OCRWorkerError as recovery_exc:
                                ocr_failure = (
                                    f"Initial OCR worker failure: {exc}; "
                                    f"recovery failed: {recovery_exc}"
                                )
                                _LOGGER.error("OCR worker recovery failed: %s", ocr_failure)
                                ocr_lines = []
                raw_text = _lines_to_text(ocr_lines)
                title_raw, author_raw, publisher_raw = _extract_cover_fields(ocr_lines)
                text = _lines_to_text(ocr_lines)
                title, author, publisher = _extract_cover_fields(ocr_lines)
                network_requested = False

                if text.strip():
                    keyword_error = ""
                    keywords = []
                    keywords_ready = False
                    keybert_enabled = _env_enabled("TIMSACH_ENABLE_KEYBERT", default=False)

                    def ensure_keywords() -> list[str]:
                        nonlocal keywords, keyword_error, keywords_ready
                        if not keywords_ready:
                            keywords_ready = True
                            try:
                                keywords, _ = _extract_keywords(text)
                            except Exception as exc:
                                keywords = []
                                keyword_error = (
                                    f"KeyBERT du phong loi: {type(exc).__name__}: {exc}"
                                )
                                _LOGGER.exception("KeyBERT fallback extraction failed.")
                        return keywords

                    # Short/missing titles need keywords immediately; otherwise defer
                    # KeyBERT until both exact-query tiers fail.
                    if keybert_enabled and (not title or len(title.strip()) < 6):
                        ensure_keywords()
                    _log_step("Searching for book match for cover %d.", cover_number)
                    link, search_info, search_results, network_requested = _search_best_link(
                        keywords,
                        text,
                        title,
                        author,
                        ensure_keywords if keybert_enabled else None,
                        publisher,
                    )
                    title, author, publisher = _correct_fields_from_search(
                        title, author, publisher, search_results
                    )
                    note = "" if link else search_info
                    if keyword_error:
                        note = f"{note} | {keyword_error}" if note else keyword_error
                else:
                    keywords, link, search_results = [], "", []
                    note = (
                        f"OCR worker failed; this and remaining covers were not OCR-processed: "
                        f"{ocr_failure}"
                        if ocr_failure
                        else "OCR khong nhan ra chu tren bia nay."
                    )

                results.append(CoverResult(
                    cover_number=cover_number,
                    page_number=page_number,
                    row=row,
                    column=column,
                    ocr_text=raw_text,
                    keywords=keywords,
                    link=link,
                    search_results=search_results,
                    note=note,
                    title=title,
                    author=author,
                    publisher=publisher,
                    title_variants=_text_variants(title),
                    normalized_ocr_text=_normalize_ocr_text(text),
                    title_raw=title_raw,
                    author_raw=author_raw,
                    publisher_raw=publisher_raw,
                ))
                # Space out searches to reduce rate limiting by the provider.
                if network_requested and cover_number < total:
                    time.sleep(1)
                del cover_image, ocr_lines

            del page_image, detected_grid, covers
            if page_number % _PDF_GC_INTERVAL == 0 or page_number == total:
                gc.collect()

    finally:
        if ocr_worker is not None:
            ocr_worker.close()
        document.close()

    _log_step("Writing PDF processing results to %s.", output_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(format_results(results), encoding="utf-8")
    return results


def process_image(
    image_bytes: bytes,
    output_path: str | Path = "ket_qua.txt",
    progress_callback: ProgressCallback | None = None,
) -> list[CoverResult]:
    """Process one uploaded cover and save OCR, keywords, and web results."""
    if not image_bytes:
        raise ValueError("File anh dang rong.")

    _log_step("Starting processing for uploaded image.")
    image = _prepare_uploaded_image(image_bytes)
    if progress_callback:
        progress_callback(1, 1, "Anh 1/1: OCR va tim kiem")

    _log_step("Starting isolated OCR child process for uploaded image.")
    with _OCRProcessClient() as ocr_worker:
        ocr_lines = ocr_worker.recognize(image)
    del image
    raw_text = _lines_to_text(ocr_lines)
    title_raw, author_raw, publisher_raw = _extract_cover_fields(ocr_lines)
    text = _lines_to_text(ocr_lines)
    title, author, publisher = _extract_cover_fields(ocr_lines)
    if text.strip():
        keyword_error = ""
        keywords: list[str] = []
        keywords_ready = False
        keybert_enabled = _env_enabled("TIMSACH_ENABLE_KEYBERT", default=False)

        def ensure_keywords() -> list[str]:
            nonlocal keywords, keyword_error, keywords_ready
            if not keywords_ready:
                keywords_ready = True
                try:
                    keywords, _ = _extract_keywords(text)
                except Exception as exc:
                    keywords = []
                    keyword_error = f"KeyBERT du phong loi: {type(exc).__name__}: {exc}"
                    _LOGGER.exception("KeyBERT fallback extraction failed.")
            return keywords

        if keybert_enabled and (not title or len(title.strip()) < 6):
            ensure_keywords()
        _log_step("Searching for book match for uploaded image.")
        link, search_info, search_results, _ = _search_best_link(
            keywords,
            text,
            title,
            author,
            ensure_keywords if keybert_enabled else None,
            publisher,
        )
        title, author, publisher = _correct_fields_from_search(
            title, author, publisher, search_results
        )
        note = "" if link else search_info
        if keyword_error:
            note = f"{note} | {keyword_error}" if note else keyword_error
    else:
        keywords, link, search_results = [], "", []
        note = "OCR khong nhan ra chu tren anh nay."

    results = [CoverResult(
        cover_number=1,
        page_number=None,
        row=None,
        column=None,
        ocr_text=raw_text,
        keywords=keywords,
        link=link,
        search_results=search_results,
        note=note,
        title=title,
        author=author,
        publisher=publisher,
        title_variants=_text_variants(title),
        normalized_ocr_text=_normalize_ocr_text(text),
        title_raw=title_raw,
        author_raw=author_raw,
        publisher_raw=publisher_raw,
    )]
    _log_step("Writing image processing results to %s.", output_path)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(format_results(results), encoding="utf-8")
    return results


def format_results(results: list[CoverResult]) -> str:
    lines = ["KẾT QUẢ TÌM KIẾM SÁCH", "=" * 32, ""]
    for result in results:
        if result.page_number is None:
            location = "anh tai rieng"
        else:
            location = (
                f"trang {result.page_number}, hang {result.row}, cot {result.column}"
            )
        lines.append(f"Bìa {result.cover_number:02d} ({location})")
        lines.append("Văn bản OCR:")
        lines.append(result.ocr_text.strip() or "(Không nhận dạng được chữ)")
        normalized_text = result.safe_normalized_ocr_text
        if normalized_text and normalized_text != result.ocr_text:
            lines.append("Văn bản OCR đã chuẩn hóa/khôi phục dấu:")
            lines.append(normalized_text)
        lines.append("Tên sách (ước tính từ cỡ chữ): " + (result.title or "(chưa nhận diện được)"))
        if result.title_raw and result.title_raw != result.title:
            lines.append("Tên sách OCR gốc: " + result.title_raw)
        lines.append("Tác giả (ước tính từ cỡ chữ): " + (result.author or "(chưa nhận diện được)"))
        if result.author_raw and result.author_raw != result.author:
            lines.append("Tác giả OCR gốc: " + result.author_raw)
        lines.append("Nhà xuất bản: " + (result.publisher or "(chưa nhận diện được)"))
        if result.publisher_raw and result.publisher_raw != result.publisher:
            lines.append("Nhà xuất bản OCR gốc: " + result.publisher_raw)
        if result.title_variants:
            lines.append("Biến thể truy vấn tên sách: " + " | ".join(result.title_variants))
        lines.append("Từ khóa KeyBERT: " + (", ".join(result.keywords) if result.keywords else "(không có)"))
        lines.append("Link đầu tiên tìm được: " + (result.link or "(chưa tìm được link)"))
        lines.append("Các link tìm được:")
        if result.search_results:
            for index, candidate in enumerate(result.search_results, start=1):
                title = candidate.get("title", "") or "(không có tiêu đề)"
                href = candidate.get("href", "")
                body = candidate.get("body", "")
                source = f"[{candidate['source']}] " if candidate.get("source") else ""
                category = candidate.get("link_category", "other")
                lines.append(f"{index}. [{category}] {source}{title}\n   {href}")
                if candidate.get("query"):
                    lines.append(f"   Query: {candidate['query']}")
                if body:
                    lines.append(f"   {body}")
        else:
            lines.append("(Không nhận được link kết quả từ các nguồn tìm kiếm)")
        if result.note:
            lines.append(f"Ghi chú: {result.note}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    configure_logging()

    parser = argparse.ArgumentParser(description="Tim link sach tu cac bia trong PDF.")
    parser.add_argument("pdf", nargs="?", default="anh.pdf", help="Duong dan PDF (mac dinh: anh.pdf)")
    parser.add_argument("--output", default="ket_qua.txt", help="File ket qua (mac dinh: ket_qua.txt)")
    args = parser.parse_args()

    source = Path(args.pdf)
    if not source.is_file():
        print(f"Khong tim thay file: {source}", file=sys.stderr, flush=True)
        return 2

    try:
        _log_step("Reading PDF input file %s.", source)
        pdf_bytes = source.read_bytes()
        results = process_pdf(
            pdf_bytes,
            args.output,
            lambda current, total, message: print(
                f"[{current}/{total}] {message}", flush=True
            ),
        )
    except Exception as exc:
        _LOGGER.exception("PDF processing failed.")
        print(f"Loi: {exc}", file=sys.stderr, flush=True)
        return 1

    found = sum(bool(item.link) for item in results)
    print(
        f"Hoan tat: tim duoc {found}/{len(results)} link. Ket qua: {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
