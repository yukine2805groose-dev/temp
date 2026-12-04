import builtins
import logging
import os
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from pathlib import Path
from logging.handlers import RotatingFileHandler
from unittest.mock import patch

import numpy as np

import manguon
from manguon import (
    OCRLine,
    OCRWorkerError,
    _OCRProcessClient,
    _detect_cover_grid,
    _extract_cover_fields,
    _extract_keywords,
    _fold_cover_text,
    _get_semantic_model,
    _normalize_ocr_text,
    _ocr_page,
    _prepare_page,
    _publisher_from_line,
    _split_page_covers,
    _text_variants,
    configure_logging,
    process_pdf,
)


class ModelPipelineTests(unittest.TestCase):
    def test_optional_models_are_disabled_by_default(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with patch("manguon._SEMANTIC_MODEL", None), patch(
                "manguon._SEMANTIC_MODEL_FAILED", False
            ), patch("manguon._KEYBERT_MODEL", object()) as model:
                self.assertEqual(
                    _extract_keywords("A title with enough words"),
                    ([], model),
                )
                self.assertIsNone(_get_semantic_model())

    def test_keybert_initialization_failure_is_cached(self) -> None:
        class BrokenKeyBERT:
            attempts = 0

            def __init__(self, model):
                type(self).attempts += 1
                self.model = model
                raise OSError("model download unavailable")

        keybert_module = ModuleType("keybert")
        keybert_module.__dict__["KeyBERT"] = BrokenKeyBERT
        with patch.dict(os.environ, {"TIMSACH_ENABLE_KEYBERT": "1"}), patch.dict(
            sys.modules, {"keybert": keybert_module}
        ), patch("manguon._get_semantic_model", return_value=None), patch(
            "manguon._KEYBERT_MODEL", None
        ), patch("manguon._KEYBERT_INIT_FAILED", False), patch(
            "manguon._KEYBERT_INIT_ERROR", ""
        ):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "model download unavailable"):
                    _extract_keywords("A sufficiently long title for a book")
        self.assertEqual(BrokenKeyBERT.attempts, 1)

    def test_keybert_is_initialized_once_across_pdf_pages(self) -> None:
        class FakeKeyBERT:
            attempts = 0
            extraction_calls = 0

            def __init__(self, **_kwargs):
                type(self).attempts += 1
                assert _kwargs["model"] == "paraphrase-multilingual-MiniLM-L12-v2"

            def extract_keywords(self, _text, **_kwargs):
                type(self).extraction_calls += 1
                assert _kwargs["top_n"] == 8
                return [(_text, 0.9)]

        keybert_module = ModuleType("keybert")
        keybert_module.__dict__["KeyBERT"] = FakeKeyBERT
        document = manguon.pymupdf.open()
        document.new_page(width=300, height=400)
        document.new_page(width=300, height=400)
        pdf_bytes = document.tobytes()
        document.close()
        lines = [
            OCRLine(
                "RECOGNIZED BOOK TITLE",
                0.95,
                ((50, 100), (250, 100), (250, 150), (50, 150)),
            )
        ]
        fake_worker = SimpleNamespace(
            recognize=lambda _image: lines if _image.size else [],
            close=lambda: None,
        )

        def fake_search(
            _keywords, _text, _title, _author, ensure_keywords, _publisher
        ):
            self.assertTrue(_text.strip())
            self.assertIn(_title, _text)
            self.assertEqual(_keywords, [])
            self.assertEqual(_author, "")
            self.assertEqual(_publisher, "")
            ensure_keywords()
            return "", "offline test", [], False

        with patch.dict(os.environ, {"TIMSACH_ENABLE_KEYBERT": "1"}), patch.dict(
            sys.modules, {"keybert": keybert_module}
        ), patch("manguon._KEYBERT_MODEL", None), patch(
            "manguon._KEYBERT_INIT_FAILED", False
        ), patch("manguon._KEYBERT_INIT_ERROR", ""), patch(
            "manguon._get_semantic_model", return_value=None
        ), patch("manguon._OCRProcessClient", return_value=fake_worker), patch(
            "manguon._search_best_link", side_effect=fake_search
        ), tempfile.TemporaryDirectory() as temp_dir:
            results = process_pdf(
                pdf_bytes,
                output_path=Path(temp_dir) / "result.txt",
            )

        self.assertEqual(len(results), 2)
        self.assertEqual(FakeKeyBERT.attempts, 1)
        self.assertEqual(FakeKeyBERT.extraction_calls, 2)

    def test_failed_optional_easyocr_fallback_keeps_paddle_result(self) -> None:
        class EmptyOCR:
            def ocr(self, image, cls=True):
                self.last_shape = image.shape
                self.last_cls = cls
                return []

        ocr = EmptyOCR()
        with patch.dict(
            os.environ,
            {
                "TIMSACH_OCR_ENGINE": "auto",
                "TIMSACH_ENABLE_EASYOCR": "1",
                "TIMSACH_OCR_MAX_RETRIES": "0",
            },
        ), patch("manguon._EASYOCR_FAILED", True):
            self.assertEqual(
                _ocr_page(ocr, np.zeros((300, 200, 3), dtype=np.uint8)),
                [],
            )
        self.assertEqual(ocr.last_shape, (300, 200, 3))
        self.assertTrue(ocr.last_cls)

    def test_lightweight_vietnamese_normalization_and_queries_remain(self) -> None:
        normalized = _normalize_ocr_text("  Đắc   Nhân Tâm — Tác giả ")
        self.assertEqual(normalized, "Đắc Nhân Tâm - Tác giả")
        self.assertEqual(_fold_cover_text(normalized), "dac nhan tam - tac gia")
        self.assertEqual(
            _text_variants("Đắc Nhân Tâm"),
            ["Đắc Nhân Tâm", "dac nhan tam"],
        )
        self.assertEqual(_publisher_from_line("NXB TRE"), "NXB Trẻ")
        self.assertEqual(_publisher_from_line("Nha Nam"), "Nhã Nam")

        line = OCRLine(
            "nguyen nhat anh",
            0.9,
            ((0, 10), (100, 10), (100, 30), (0, 30)),
        )
        self.assertEqual(_extract_cover_fields([line])[0], "nguyen nhat anh")
        publisher_line = OCRLine(
            "NXB TRE",
            0.9,
            ((0, 40), (100, 40), (100, 60), (0, 60)),
        )
        self.assertEqual(_extract_cover_fields([publisher_line])[2], "NXB TRE")

    def test_pdf_fields_keep_ocr_text_without_loading_diacritic_models(self) -> None:
        lines = [
            OCRLine(
                "ĐẮC NHÂN TÂM",
                0.98,
                ((100, 100), (500, 100), (500, 180), (100, 180)),
            ),
            OCRLine(
                "NGUYỄN NHẬT ÁNH",
                0.95,
                ((150, 210), (450, 210), (450, 240), (150, 240)),
            ),
            OCRLine(
                "NXB TRẺ",
                0.9,
                ((100, 700), (250, 700), (250, 720), (100, 720)),
            ),
        ]
        document = manguon.pymupdf.open()
        document.new_page(width=300, height=400)
        pdf_bytes = document.tobytes()
        document.close()
        fake_worker = SimpleNamespace(
            recognize=lambda image: lines if image.size else [],
            close=lambda: None,
        )
        original_import = builtins.__import__
        blocked_imports = []

        def guarded_import(name, *args, **kwargs):
            root_module = name.split(".", 1)[0]
            if root_module in {
                "transformers",
                "underthesea",
                "vietnamese_diacritics",
            }:
                blocked_imports.append(name)
                raise AssertionError(f"Unexpected import: {name}")
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "result.txt"
            with patch("manguon._OCRProcessClient", return_value=fake_worker), patch(
                "manguon._search_best_link", return_value=("", "offline test", [], False)
            ), patch("builtins.__import__", side_effect=guarded_import):
                results = process_pdf(pdf_bytes, output_path=output_path)
            report = output_path.read_text(encoding="utf-8")

        self.assertEqual(blocked_imports, [])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].ocr_text, "ĐẮC NHÂN TÂM\nNGUYỄN NHẬT ÁNH\nNXB TRẺ")
        self.assertEqual(
            results[0].normalized_ocr_text,
            "ĐẮC NHÂN TÂM NGUYỄN NHẬT ÁNH NXB TRẺ",
        )
        self.assertEqual(results[0].title, "ĐẮC NHÂN TÂM")
        self.assertEqual(results[0].author, "NGUYỄN NHẬT ÁNH")
        self.assertEqual(results[0].publisher, "NXB TRẺ")
        self.assertIn("Tên sách (ước tính từ cỡ chữ): ĐẮC NHÂN TÂM", report)
        self.assertIn("Tác giả (ước tính từ cỡ chữ): NGUYỄN NHẬT ÁNH", report)
        self.assertIn("Nhà xuất bản: NXB TRẺ", report)

    def test_spawned_ocr_worker_starts_and_stops(self) -> None:
        worker = _OCRProcessClient()
        worker.close()
        self.assertTrue(worker._closed)

    def test_spawned_worker_exit_is_reported(self) -> None:
        worker = _OCRProcessClient()
        worker._process.terminate()
        worker._process.join(timeout=5)
        with self.assertRaisesRegex(OCRWorkerError, "OCR child process"):
            worker.recognize(np.zeros((2, 2, 3), dtype=np.uint8))

    def test_pdf_keeps_running_when_ocr_child_cannot_start(self) -> None:
        document = manguon.pymupdf.open()
        document.new_page(width=300, height=400)
        pdf_bytes = document.tobytes()
        document.close()
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "result.txt"
            with patch(
                "manguon._OCRProcessClient",
                side_effect=OCRWorkerError("child failed"),
            ):
                results = process_pdf(pdf_bytes, output_path=output_path)
        self.assertEqual(len(results), 1)
        self.assertIn("child failed", results[0].note)

    def test_pdf_restarts_ocr_worker_once_and_retries_current_cover(self) -> None:
        class DeadWorker:
            close_calls = 0
            recognize_calls = 0

            def recognize(self, _image):
                assert _image.size > 0
                self.recognize_calls += 1
                raise OCRWorkerError("worker exited")

            def close(self):
                self.close_calls += 1

        class HealthyWorker:
            recognize_calls = 0

            def recognize(self, _image):
                assert _image.size > 0
                self.recognize_calls += 1
                return [
                    OCRLine(
                        "A RECOVERED BOOK",
                        0.9,
                        ((50, 100), (250, 100), (250, 150), (50, 150)),
                    )
                ]

            def close(self):
                pass

        document = manguon.pymupdf.open()
        document.new_page(width=300, height=400)
        document.new_page(width=300, height=400)
        pdf_bytes = document.tobytes()
        document.close()
        dead_worker = DeadWorker()
        healthy_worker = HealthyWorker()
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "manguon._OCRProcessClient",
            side_effect=[dead_worker, healthy_worker],
        ) as worker_factory, patch(
            "manguon._search_best_link",
            return_value=("", "offline test", [], False),
        ):
            results = process_pdf(
                pdf_bytes,
                output_path=Path(temp_dir) / "result.txt",
            )

        self.assertEqual(worker_factory.call_count, 2)
        self.assertEqual(dead_worker.close_calls, 1)
        self.assertEqual(dead_worker.recognize_calls, 1)
        self.assertEqual(healthy_worker.recognize_calls, 2)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].ocr_text, "A RECOVERED BOOK")
        self.assertFalse(any("worker failed" in result.note.lower() for result in results))

    def test_pdf_reports_ocr_worker_recovery_failure_for_remaining_covers(self) -> None:
        class DeadWorker:
            recognize_calls = 0

            def recognize(self, _image):
                assert _image.size > 0
                self.recognize_calls += 1
                raise OCRWorkerError("worker exited")

            def close(self):
                pass

        document = manguon.pymupdf.open()
        document.new_page(width=300, height=400)
        document.new_page(width=300, height=400)
        pdf_bytes = document.tobytes()
        document.close()
        dead_worker = DeadWorker()
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "manguon._OCRProcessClient",
            side_effect=[dead_worker, OCRWorkerError("replacement unavailable")],
        ) as worker_factory, patch(
            "manguon._search_best_link",
            return_value=("", "offline test", [], False),
        ):
            results = process_pdf(
                pdf_bytes,
                output_path=Path(temp_dir) / "result.txt",
            )

        self.assertEqual(worker_factory.call_count, 2)
        self.assertEqual(dead_worker.recognize_calls, 1)
        self.assertEqual(len(results), 2)
        self.assertTrue(all("replacement unavailable" in result.note for result in results))

    def test_grid_detection_supports_single_axis_and_multi_cell_grids(self) -> None:
        def grid_image(rows: int, columns: int) -> np.ndarray:
            cell_size = 320
            gutter = 40
            height = rows * cell_size + (rows - 1) * gutter + 40
            width = columns * cell_size + (columns - 1) * gutter + 40
            image = np.full((height, width, 3), 255, dtype=np.uint8)
            for row in range(rows):
                for column in range(columns):
                    y0 = 20 + row * (cell_size + gutter)
                    x0 = 20 + column * (cell_size + gutter)
                    image[y0:y0 + cell_size, x0:x0 + cell_size] = 60
            return image

        for expected_grid in ((1, 2), (2, 1), (2, 2), (2, 3)):
            with self.subTest(grid=expected_grid):
                image = grid_image(*expected_grid)
                self.assertEqual(_detect_cover_grid(image), expected_grid)
                covers = _split_page_covers(image, expected_grid)
                self.assertEqual(
                    [(row, column) for row, column, _ in covers],
                    [
                        (row, column)
                        for row in range(1, expected_grid[0] + 1)
                        for column in range(1, expected_grid[1] + 1)
                    ],
                )

    def test_configure_logging_uses_rotating_file_handler(self) -> None:
        test_logger = logging.Logger("manguon.test", level=logging.NOTSET)
        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "manguon._LOGGER", test_logger
        ), patch("manguon._LOGGING_CONFIGURED", False), patch.dict(
            os.environ, {"LOCALAPPDATA": temp_dir}
        ):
            configure_logging()
            file_handlers = [
                handler
                for handler in test_logger.handlers
                if isinstance(handler, RotatingFileHandler)
            ]
            self.assertEqual(len(file_handlers), 1)
            self.assertEqual(file_handlers[0].maxBytes, 2 * 1024 * 1024)
            self.assertEqual(file_handlers[0].backupCount, 3)
            self.assertEqual(file_handlers[0].encoding, "utf-8")
            for handler in test_logger.handlers:
                handler.close()

    def test_grid_split_is_capped_and_conservative(self) -> None:
        image = np.full((900, 900, 3), 255, dtype=np.uint8)
        cells = _split_page_covers(image, (3, 3))
        self.assertEqual(len(cells), 1)
        self.assertIsNone(cells[0][0])

        one_cover = image.copy()
        one_cover[160:740, 300:600] = 0
        self.assertIsNone(_detect_cover_grid(one_cover))

    def test_pdf_render_scale_respects_pixel_and_side_caps(self) -> None:
        class FakePage:
            rect = SimpleNamespace(width=100_000, height=50_000)

            def get_pixmap(self, matrix, alpha):
                self.matrix = matrix
                self.alpha = alpha
                return SimpleNamespace(
                    width=8,
                    height=4,
                    n=3,
                    samples=bytes(8 * 4 * 3),
                )

        page = FakePage()
        with patch("manguon.pymupdf.Matrix", side_effect=lambda x, y: (x, y)), patch(
            "manguon._enhance_for_ocr", side_effect=lambda image: image
        ):
            result = _prepare_page(page)
        scale = page.matrix[0]
        self.assertLessEqual(max(page.rect.width, page.rect.height) * scale, 4800)
        self.assertLessEqual(
            page.rect.width * page.rect.height * scale * scale,
            12_000_000,
        )
        self.assertEqual(result.shape, (4, 8, 3))
        self.assertFalse(page.alpha)

    def test_ocr_retry_budget_caps_inference_calls(self) -> None:
        class EmptyOCR:
            def __init__(self) -> None:
                self.calls = 0
                self.last_cls = None
                self.shapes = []

            def ocr(self, image, cls=True):
                self.calls += 1
                self.shapes.append(image.shape)
                self.last_cls = cls
                return []

        ocr = EmptyOCR()
        with patch.dict(os.environ, {"TIMSACH_OCR_MAX_RETRIES": "2"}), patch(
            "manguon._estimate_skew_angle", return_value=3.0
        ):
            _ocr_page(ocr, np.zeros((300, 200, 3), dtype=np.uint8))
        self.assertEqual(ocr.calls, 3)
        self.assertEqual(
            ocr.shapes,
            [(300, 200, 3), (300, 200, 3), (200, 300, 3)],
        )
        self.assertTrue(ocr.last_cls)


if __name__ == "__main__":
    unittest.main()
