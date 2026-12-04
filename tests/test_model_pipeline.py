import builtins
import logging
import os
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from pathlib import Path
from logging.handlers import RotatingFileHandler
from urllib.parse import urlparse
from unittest.mock import patch

import numpy as np

import manguon
from manguon import (
    CoverSignals,
    CoverResult,
    OCRLine,
    OCRWorkerError,
    _OCRProcessClient,
    _analyze_cover_signals,
    _build_cover_keywords,
    _clean_text_for_keywords,
    _correct_fields_from_search,
    _detect_cover_grid,
    _extract_cover_fields,
    _extract_keywords,
    _fold_cover_text,
    _get_semantic_model,
    _normalize_ocr_text,
    _ocr_page,
    _prepare_page,
    _publisher_from_line,
    _rank_grouped_search_results,
    _select_search_result,
    _search_best_link,
    _split_page_covers,
    _text_variants,
    configure_logging,
    process_pdf,
)


class ModelPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        manguon._SEARCH_BREAKERS.clear()
        manguon._SEARCH_RETRY_AFTER.clear()
        delay_patch = patch("manguon.random.uniform", return_value=0.0)
        delay_patch.start()
        self.addCleanup(delay_patch.stop)
        sleep_patch = patch("manguon.time.sleep", return_value=None)
        sleep_patch.start()
        self.addCleanup(sleep_patch.stop)

    def test_searxng_config_normalizes_and_persists_instance_url(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            os.environ, {"LOCALAPPDATA": temp_dir}, clear=True
        ):
            manguon.configure_searxng("http://127.0.0.1:8080/search/")
            config_path = (
                Path(temp_dir)
                / "TimSachTuAnhBia"
                / "searxng_config.json"
            )
            self.assertTrue(config_path.is_file())
            self.assertEqual(
                config_path.read_text(encoding="utf-8"),
                '{\n  "base_url": "http://127.0.0.1:8080"\n}',
            )
            self.assertTrue(manguon.searxng_configured())
            self.assertEqual(
                manguon._searxng_base_url(),
                "http://127.0.0.1:8080",
            )

    def test_searxng_environment_precedes_file_and_rejects_invalid_urls(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            os.environ,
            {
                "LOCALAPPDATA": temp_dir,
                "SEARXNG_URL": "https://search.example/search",
                "SEARXNG_BASE_URL": "http://ignored.example",
            },
            clear=True,
        ):
            manguon.configure_searxng("http://127.0.0.1:8080")
            self.assertEqual(
                manguon._searxng_base_url(),
                "https://search.example",
            )

        for invalid_url in (
            "",
            "ftp://search.example",
            "https:///search",
            "search.example",
        ):
            self.assertEqual(manguon._normalize_searxng_url(invalid_url), "")
            with self.assertRaises(ValueError):
                manguon.configure_searxng(invalid_url)

    def test_search_skips_unconfigured_searxng_and_keeps_duckduckgo_available(self) -> None:
        requests_module = ModuleType("requests")
        requests_module.get = lambda *_args, **_kwargs: self.fail(
            "SearXNG should not be called without a configured URL"
        )
        ddgs_module = ModuleType("ddgs")

        class FakeDDGS:
            def __init__(self, **_kwargs):
                pass

            def text(self, _query, **_kwargs):
                return [{
                    "href": "https://duck.example/the-hobbit",
                    "title": "The Hobbit",
                    "body": "A novel by J. R. R. Tolkien",
                }]

        ddgs_module.DDGS = FakeDDGS
        logged_messages = []

        def record_log(message, *args):
            logged_messages.append(message % args if args else message)

        with patch.dict(
            sys.modules,
            {"requests": requests_module, "ddgs": ddgs_module},
        ), patch("manguon._searxng_base_url", return_value=""), patch(
            "manguon._load_search_cache", return_value=None
        ), patch("manguon._save_search_cache"), patch(
            "manguon._log_step", side_effect=record_log
        ):
            link, _note, results, _ = _search_best_link(
                ["The Hobbit"],
                "The Hobbit",
                title="The Hobbit",
            )

        self.assertEqual(link, "https://duck.example/the-hobbit")
        self.assertEqual(results[0]["source"], "DuckDuckGo")
        self.assertTrue(any(
            "SearXNG" in message and "not configured or invalid" in message
            for message in logged_messages
        ))

    def test_keybert_can_be_explicitly_disabled(self) -> None:
        with patch.dict(os.environ, {"TIMSACH_ENABLE_KEYBERT": "0"}, clear=True):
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
                assert _kwargs["keyphrase_ngram_range"] == (1, 4)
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
            _keywords,
            _text,
            _title,
            _author,
            ensure_keywords,
            _publisher,
            allow_fused_queries=False,
        ):
            self.assertTrue(_text.strip())
            self.assertIn(_title, _text)
            self.assertIn(_title, _keywords)
            self.assertEqual(_author, "")
            self.assertEqual(_publisher, "")
            self.assertTrue(allow_fused_queries)
            ensure_keywords()
            return "", "offline test", [], False

        with patch.dict(os.environ, {}, clear=True), patch.dict(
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

    def test_cover_keywords_always_include_core_and_conditionally_enrich(self) -> None:
        def line(text, confidence=0.95):
            return OCRLine(
                text,
                confidence,
                ((20, 10), (280, 10), (280, 40), (20, 40)),
            )

        stable_lines = [
            line("The Hobbit"),
            line("J. R. R. Tolkien"),
            line("Penguin"),
            line("New York"),
            line("copyright 2025"),
        ]
        stable_signals = _analyze_cover_signals(stable_lines)
        keybert_calls = []
        stable_keywords = _build_cover_keywords(
            "The Hobbit",
            "J. R. R. Tolkien",
            "Penguin",
            stable_lines,
            stable_signals,
            lambda: keybert_calls.append(True) or ["Fantasy Adventure"],
        )
        self.assertIn("The Hobbit", stable_keywords)
        self.assertIn("J. R. R. Tolkien", stable_keywords)
        self.assertIn("Penguin", stable_keywords)
        self.assertEqual(keybert_calls, [])

        sparse_lines = [line("Quiet Story")]
        sparse_signals = _analyze_cover_signals(sparse_lines)
        sparse_keybert_calls = []
        sparse_keywords = _build_cover_keywords(
            "",
            "",
            "",
            sparse_lines,
            sparse_signals,
            lambda: sparse_keybert_calls.append(True) or ["Hidden Theme"],
        )
        self.assertIn("Quiet Story", sparse_keywords)
        self.assertNotIn("Quiet", sparse_keywords)
        self.assertEqual(sparse_keybert_calls, [True])
        self.assertIn("Hidden Theme", sparse_keywords)

        noise_lines = [line("ISBN 978-1-234-56789-0")]
        noise_keywords = _build_cover_keywords(
            "",
            "",
            "",
            noise_lines,
            _analyze_cover_signals(noise_lines),
            lambda: self.fail("KeyBERT should not run when OCR contains only noise"),
        )
        self.assertEqual(noise_keywords, [])

        anomalous_signals = CoverSignals(
            line_count=4,
            mean_confidence=0.9,
            long_tokens=("UNUSUALTOKEN",),
            isolated_character_count=0,
            has_low_confidence=False,
            has_fragmentation=False,
            has_layout_anomaly=False,
        )
        anomaly_keywords = _build_cover_keywords(
            "The Hobbit",
            "J. R. R. Tolkien",
            "Penguin",
            stable_lines,
            anomalous_signals,
            lambda: ["Middle Earth"],
        )
        self.assertIn("Middle Earth", anomaly_keywords)
        self.assertEqual(anomaly_keywords.count("The Hobbit"), 1)

    def test_keybert_input_cleanup_and_phrase_postprocessing(self) -> None:
        def line(text):
            return OCRLine(
                text,
                0.95,
                ((20, 10), (280, 10), (280, 40), (20, 40)),
            )

        lines = [
            line("BEST SELLER"),
            line("INTERNATIONAL"),
            line("NXB TRẺ"),
            line("Dịch"),
            line("# R"),
            line("haynhát thanhcông Cuönsäch"),
        ]
        raw_text = "\n".join(line_item.text for line_item in lines)
        self.assertEqual(
            _clean_text_for_keywords(raw_text, lines),
            "hay nhát thanh công Cuơn sach",
        )

        class CaptureModel:
            def extract_keywords(self, text, **kwargs):
                self.text = text
                self.options = kwargs
                return [
                    ("book of", 0.99),
                    ("New York City", 0.95),
                    ("The Hobbit", 0.20),
                    ("Hobbit", 0.80),
                    ("New York", 0.70),
                    ("J R Tolkien", 0.60),
                ]

        model = CaptureModel()
        with patch.dict(os.environ, {"TIMSACH_ENABLE_KEYBERT": "1"}), patch(
            "manguon._KEYBERT_MODEL", model
        ):
            keywords, returned_model = _extract_keywords(
                raw_text,
                lines,
                title="The Hobbit",
                author="J R Tolkien",
            )

        self.assertIs(returned_model, model)
        self.assertEqual(
            model.text,
            "hay nhát thanh công Cuơn sach",
        )
        self.assertEqual(model.options["keyphrase_ngram_range"], (1, 4))
        self.assertIn("The Hobbit", keywords)
        self.assertIn("J R Tolkien", keywords)
        self.assertNotIn("book of", keywords)
        self.assertEqual(
            sum(keyword in {"New York", "New York City"} for keyword in keywords),
            1,
        )
        self.assertNotIn("Hobbit", keywords)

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

    def test_search_query_cleanup_removes_slogans_and_fused_ocr_noise(self) -> None:
        self.assertEqual(
            manguon._clean_search_field(
                "Đắc Nhân Tâm cuốn sách hay nhất mọi thời đại"
            ),
            "dac nhan tam",
        )
        self.assertEqual(
            manguon._clean_search_field(
                "Đắc Nhân Tâm Cuonsachhaynhatmoithoidai NGUYENVANPHUOC"
            ),
            "Đắc Nhân Tâm",
        )

    def test_anomaly_signals_enable_bounded_layout_and_author_fallbacks(self) -> None:
        def line(text, confidence, left, top, width, height):
            return OCRLine(
                text,
                confidence,
                (
                    (left, top),
                    (left + width, top),
                    (left + width, top + height),
                    (left, top + height),
                ),
            )

        layout_lines = [
            line("THE ART", 0.96, 100, 100, 200, 40),
            line("OF", 0.92, 180, 145, 40, 20),
            line("WAR", 0.95, 110, 175, 180, 40),
            line("MARGARET ATWOOD", 0.94, 100, 500, 200, 24),
        ]
        signals = _analyze_cover_signals(layout_lines)
        self.assertIsInstance(signals, CoverSignals)
        self.assertTrue(signals.has_layout_anomaly)
        baseline = _extract_cover_fields(
            layout_lines,
            signals,
            allow_layout_fallback=False,
        )
        improved = _extract_cover_fields(layout_lines, signals)
        self.assertEqual(baseline[0], "THE ART WAR")
        self.assertEqual(improved[0], "THE ART OF WAR")
        self.assertEqual(improved[1], "MARGARET ATWOOD")

        fused_title_lines = [
            line("THELITTLEPRINCE", 0.20, 100, 200, 300, 60),
            line("JANE DOE", 0.93, 150, 650, 140, 12),
        ]
        fused_signals = _analyze_cover_signals(fused_title_lines)
        self.assertTrue(fused_signals.long_tokens)
        baseline_author = _extract_cover_fields(
            fused_title_lines,
            fused_signals,
            allow_layout_fallback=False,
        )[1]
        improved_author = _extract_cover_fields(fused_title_lines, fused_signals)[1]
        self.assertEqual(baseline_author, "")
        self.assertEqual(improved_author, "JANE DOE")

    def test_title_fragments_and_author_subtitles_are_separated(self) -> None:
        def line(text, left, top, width, height):
            return OCRLine(
                text,
                0.95,
                (
                    (left, top),
                    (left + width, top),
                    (left + width, top + height),
                    (left, top + height),
                ),
            )

        title_lines = [
            line("DAC", 100, 100, 140, 50),
            line("NHAN", 100, 155, 140, 50),
            line("TAM", 100, 210, 140, 50),
        ]
        subtitle_lines = [line("& Influence People", 100, 480, 250, 22)]
        title, author, _ = _extract_cover_fields(title_lines + subtitle_lines)
        self.assertEqual(title, "DAC NHAN TAM")
        self.assertEqual(author, "")

        labelled_author = line("Tác giả: Jane Doe", 100, 480, 250, 22)
        _, author, _ = _extract_cover_fields(title_lines + [labelled_author])
        self.assertEqual(author, "Jane Doe")

    def test_fused_token_variants_preserve_raw_and_split_only_confidently(self) -> None:
        variants = _text_variants("THELITTLEPRINCE", include_fused=True)
        self.assertEqual(variants[0], "THELITTLEPRINCE")
        self.assertIn("THE LITTLE PRINCE", variants)
        self.assertIn(
            "DAC NHAN TAM",
            _text_variants("DACNHANTAM", include_fused=True),
        )
        self.assertEqual(
            _text_variants("The Great Gatsby", include_fused=True),
            ["The Great Gatsby"],
        )
        self.assertEqual(
            _text_variants("UNFAMILIARLONGTOKEN", include_fused=True),
            ["UNFAMILIARLONGTOKEN"],
        )

    def test_fused_search_fallback_is_single_and_rejects_unrelated_titles(self) -> None:
        searx_queries = []
        ddg_queries = []

        class EmptyResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self.exit_details = (exc_type, exc_value, traceback)
                return False

            def raise_for_status(self):
                pass

            def json(self):
                return {"results": []}

        requests_module = ModuleType("requests")

        def fake_get(url, **kwargs):
            self.assertEqual(url, "http://searx.test/search")
            self.assertEqual(kwargs["timeout"], (5, 10))
            self.assertEqual(kwargs["headers"]["Accept"], "application/json")
            searx_queries.append(kwargs["params"]["q"])
            return EmptyResponse()

        requests_module.get = fake_get

        class EmptyDDGS:
            def __init__(self, timeout):
                self.timeout = timeout

            def text(self, query, **kwargs):
                self.last_query = query
                self.last_options = kwargs
                ddg_queries.append(query)
                return []

        ddgs_module = ModuleType("ddgs")
        ddgs_module.DDGS = EmptyDDGS
        with patch.dict(
            sys.modules,
            {
                "requests": requests_module,
                "ddgs": ddgs_module,
            },
        ), patch("manguon._searxng_base_url", return_value="http://searx.test"), patch(
            "manguon._load_search_cache", return_value=None
        ), patch("manguon._save_search_cache"):
            _search_best_link(
                [],
                "THELITTLEPRINCE",
                title="THELITTLEPRINCE",
                allow_fused_queries=True,
            )
            _search_best_link(
                ["Đắc", "Đắc Nhân Tâm", "Nguyễn Nhật Ánh"],
                "Đắc Nhân Tâm",
                title="Đắc",
                author="Nguyễn Nhật Ánh",
            )

        self.assertTrue(any("THE LITTLE PRINCE" in query for query in searx_queries))
        self.assertTrue(any(
            "Đắc" in query
            and "Nguyễn Nhật Ánh" in query
            for query in searx_queries
        ))
        self.assertTrue(all("(" not in query and " OR " not in query for query in searx_queries))
        self.assertTrue(ddg_queries)

        unrelated = {
            "title": "Prince of Persia",
            "canonical_title": "Prince of Persia",
            "href": "https://books.example/prince",
            "body": "",
            "query_tier": "6",
            "scoring_title": "THE LITTLE PRINCE",
            "scoring_author": "",
        }
        selected = _select_search_result(
            [unrelated],
            [],
            "THELITTLEPRINCE",
            "",
            "THELITTLEPRINCE",
            0,
        )
        self.assertIsNone(selected)
        self.assertEqual(unrelated["relevance_gate"], "reject")
        self.assertLess(float(unrelated["book_match_score"]), 0.60)
        wikipedia_result = {
            "title": "Darshan (Tamil actor)",
            "canonical_title": "Darshan (Tamil actor)",
            "href": "https://en.wikipedia.org/wiki/Darshan_(actor)",
            "body": "Indian film actor",
        }
        selected = _select_search_result(
            [wikipedia_result],
            ["Đắc Nhân Tâm"],
            "Đắc Nhân Tâm",
            "",
            "Đắc Nhân Tâm",
            0,
        )
        self.assertIsNone(selected)
        self.assertEqual(wikipedia_result["link_category"], "other")
        self.assertEqual(wikipedia_result["relevance_gate"], "reject")
        self.assertLess(float(wikipedia_result["title_match_score"]), 0.55)

        exact_wikipedia_result = {
            "title": "Đắc Nhân Tâm - Wikipedia",
            "canonical_title": "Đắc Nhân Tâm - Wikipedia",
            "href": "https://en.wikipedia.org/wiki/Dac_Nhan_Tam",
            "body": "",
        }
        selected = _select_search_result(
            [exact_wikipedia_result],
            ["Đắc Nhân Tâm"],
            "Đắc Nhân Tâm",
            "",
            "Đắc Nhân Tâm",
            0,
        )
        self.assertIs(selected, exact_wikipedia_result)
        self.assertEqual(exact_wikipedia_result["relevance_gate"], "pass")
        self.assertEqual(
            _correct_fields_from_search(
                "THELITTLEPRINCE",
                "",
                "",
                [unrelated],
            ),
            ("THELITTLEPRINCE", "", ""),
        )

    def test_search_collects_twenty_candidates_and_returns_global_top_ten(self) -> None:
        class BookResponse:
            def __init__(self, request_number):
                self.request_number = request_number

            ok = True

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "results": [
                        {
                            "title": "The Hobbit",
                            "url": f"https://searx-{self.request_number}-{index}.example/result-{index}",
                            "content": "A book by J. R. R. Tolkien",
                        } for index in range(8)
                    ],
                }

        requests_module = ModuleType("requests")
        request_calls = []

        def fake_get(url, **kwargs):
            self.assertEqual(url, "http://searx.test/search")
            self.assertEqual(kwargs["params"]["format"], "json")
            self.assertEqual(kwargs["params"]["safesearch"], "0")
            request_calls.append((url, kwargs))
            return BookResponse(len(request_calls))

        requests_module.get = fake_get
        ddgs_module = ModuleType("ddgs")
        ddgs_calls = []

        class FakeDDGS:
            def __init__(self, **_kwargs):
                pass

            def text(self, query, **_kwargs):
                ddgs_calls.append(query)
                source_call = len(ddgs_calls)
                return [
                    {
                        "href": f"https://duck.example/result-{source_call}-{index}",
                        "title": "The Hobbit",
                        "body": "A book by J. R. R. Tolkien",
                    }
                    for index in range(5)
                ]

        ddgs_module.DDGS = FakeDDGS
        observed_pool_sizes = []
        original_rank = manguon._rank_grouped_search_results

        def record_pool_size(results, *args):
            observed_pool_sizes.append(len(results))
            return original_rank(results, *args)

        with patch.dict(
            sys.modules,
            {
                "requests": requests_module,
                "ddgs": ddgs_module,
            },
        ), patch("manguon._searxng_base_url", return_value="http://searx.test"), patch(
            "manguon._load_search_cache", return_value=None
        ), patch("manguon._save_search_cache"), patch(
            "manguon._rank_grouped_search_results", side_effect=record_pool_size
        ):
            link, _, results, _ = _search_best_link(
                ["The Hobbit", "J. R. R. Tolkien"],
                "The Hobbit",
                title="The Hobbit",
                author="J. R. R. Tolkien",
            )

        self.assertGreaterEqual(len(request_calls), 3)
        self.assertIn(manguon._TARGET_CANDIDATE_POOL, observed_pool_sizes)
        self.assertEqual(len(results), 10)
        self.assertEqual(len({result["href"] for result in results}), 10)
        self.assertEqual(link, results[0]["href"])
        self.assertEqual(
            [float(item["final_score"]) for item in results],
            sorted(
                (float(item["final_score"]) for item in results),
                reverse=True,
            ),
        )

    def test_search_logs_source_status_skips_repeat_failures_and_simplifies_queries(self) -> None:
        class EmptyResponse:
            ok = True

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def raise_for_status(self):
                pass

            def json(self):
                return {"results": []}

        requests_module = ModuleType("requests")
        searx_queries = []

        def fake_get(url, params, timeout, headers):
            self.assertEqual(url, "http://searx.test/search")
            self.assertEqual(timeout, (5, 10))
            self.assertEqual(headers["Accept"], "application/json")
            searx_queries.append(params["q"])
            return EmptyResponse()

        requests_module.get = fake_get
        ddgs_module = ModuleType("ddgs")
        ddg_queries = []

        class FailingDDGS:
            def __init__(self, **_kwargs):
                pass

            def text(self, query, **_kwargs):
                ddg_queries.append(query)
                raise TimeoutError("network timed out")

        ddgs_module.DDGS = FailingDDGS
        logged_messages = []

        def record_log(message, *args):
            logged_messages.append(message % args if args else message)

        with patch.dict(
            sys.modules,
            {
                "requests": requests_module,
                "ddgs": ddgs_module,
            },
        ), patch("manguon._searxng_base_url", return_value="http://searx.test"), patch(
            "manguon._load_search_cache", return_value=None
        ), patch("manguon._save_search_cache"), patch(
            "manguon._log_step", side_effect=record_log
        ):
            link, note, results, _ = _search_best_link(
                ["The Hobbit"],
                "The Hobbit",
                title="The Hobbit",
            )

        self.assertIn("fahasa.com", link)
        self.assertEqual(len(results), 4)
        self.assertEqual(len(ddg_queries), 3)
        self.assertTrue(all(" OR " not in query and "(" not in query for query in searx_queries))
        self.assertTrue(any("ebook" in query for query in ddg_queries))
        self.assertIn("SearXNG", note)
        self.assertIn("DuckDuckGo", note)
        self.assertTrue(any("SearXNG: new_unique_links=0" in msg for msg in logged_messages))
        self.assertTrue(any("DuckDuckGo" in msg and "circuit open" in msg for msg in logged_messages))
        self.assertTrue(any("candidate pool before ranking: 0" in msg for msg in logged_messages))

    def test_ddgs_no_results_is_empty_and_search_continues_with_vietnamese_region(self) -> None:
        class DDGSException(Exception):
            pass

        calls = []
        cache_lookups = []

        class FakeDDGS:
            def __init__(self, timeout):
                self.timeout = timeout

            def text(self, query, **kwargs):
                calls.append((query, kwargs, self.timeout))
                if len(calls) == 1:
                    raise DDGSException("No results found.")
                return [{
                    "href": "https://books.google.com/books?id=the-hobbit",
                    "title": "The Hobbit",
                    "body": "The Hobbit by J. R. R. Tolkien, ebook",
                }]

        ddgs_module = ModuleType("ddgs")
        ddgs_module.DDGS = FakeDDGS
        requests_module = ModuleType("requests")
        requests_module.get = lambda *_args, **_kwargs: self.fail(
            "Unconfigured SearXNG must not be queried"
        )
        with patch.dict(
            sys.modules,
            {"ddgs": ddgs_module, "requests": requests_module},
        ), patch("manguon._searxng_base_url", return_value=""), patch(
            "manguon._load_search_cache",
            side_effect=lambda source, query: cache_lookups.append((source, query)) or None,
        ), patch("manguon._save_search_cache"):
            link, _note, results, requested = _search_best_link(
                ["The Hobbit", "J. R. R. Tolkien"],
                "The Hobbit",
                title="The Hobbit",
                author="J. R. R. Tolkien",
            )

        self.assertTrue(requested)
        self.assertGreaterEqual(len(calls), 2)
        self.assertEqual(calls[0][1]["region"], "vn-vi")
        self.assertEqual(calls[0][1]["max_results"], 10)
        self.assertEqual(calls[0][2], 10)
        self.assertTrue(all(
            "(" not in query and " OR " not in query
            for query, _options, _timeout in calls
        ))
        self.assertEqual(link, "https://books.google.com/books?id=the-hobbit")
        self.assertEqual(results[0]["link_category"], "ebook")
        self.assertEqual(manguon._SEARCH_BREAKERS, {})
        self.assertTrue(all(
            query.startswith("vn-vi:")
            for source, query in cache_lookups
            if source.endswith(":DuckDuckGo")
        ))

    def test_search_cache_persists_negative_results_in_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            os.environ, {"LOCALAPPDATA": temp_dir}, clear=True
        ), patch("manguon._SEARCH_CACHE_PATH", None):
            manguon._save_search_cache("ebook:DuckDuckGo", "vn-vi:the hobbit", [])
            self.assertEqual(
                manguon._load_search_cache(
                    "ebook:DuckDuckGo", "vn-vi:the hobbit"
                ),
                [],
            )
            connection = manguon.sqlite3.connect(
                Path(temp_dir) / "TimSachTuAnhBia" / "search_cache.sqlite3"
            )
            try:
                journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
            finally:
                connection.close()
        self.assertEqual(journal_mode, "wal")

    def test_search_without_ocr_data_still_returns_direct_search_links(self) -> None:
        link, note, results, requested = _search_best_link([], "")

        self.assertFalse(requested)
        self.assertIn("link tìm sẵn", note)
        self.assertEqual(len(results), 4)
        self.assertEqual(link, results[0]["href"])

    def test_non_transient_search_errors_do_not_open_circuit_breaker(self) -> None:
        class InvalidJSONResponse:
            def json(self):
                raise ValueError("invalid JSON response")

        class FakeDDGS:
            def __init__(self, **_kwargs):
                pass

            def text(self, _query, **_kwargs):
                return [{
                    "href": "https://books.google.com/books?id=the-hobbit",
                    "title": "The Hobbit",
                    "body": "The Hobbit ebook",
                }]

        ddgs_module = ModuleType("ddgs")
        ddgs_module.DDGS = FakeDDGS
        requests_module = ModuleType("requests")
        requests_module.get = lambda *_args, **_kwargs: InvalidJSONResponse()
        with patch.dict(
            sys.modules,
            {"ddgs": ddgs_module, "requests": requests_module},
        ), patch("manguon._searxng_base_url", return_value="http://searx.test"), patch(
            "manguon._load_search_cache", return_value=None
        ), patch("manguon._save_search_cache"):
            _search_best_link(["The Hobbit"], "The Hobbit", title="The Hobbit")

        self.assertNotIn("SearXNG", manguon._SEARCH_BREAKERS)
        self.assertNotIn("DuckDuckGo", manguon._SEARCH_BREAKERS)

    def test_pdf_output_keeps_completed_covers_if_later_cover_fails(self) -> None:
        class FakeWorker:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def recognize(self, _image):
                return [
                    OCRLine(
                        "THE HOBBIT",
                        0.95,
                        ((50, 100), (250, 100), (250, 140), (50, 140)),
                    )
                ]

            def close(self):
                pass

        document = manguon.pymupdf.open()
        document.new_page(width=300, height=400)
        document.new_page(width=300, height=400)
        pdf_bytes = document.tobytes()
        document.close()
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "partial-results.txt"
            with patch.dict(os.environ, {"TIMSACH_ENABLE_KEYBERT": "0"}), patch(
                "manguon._OCRProcessClient", return_value=FakeWorker()
            ), patch(
                "manguon._search_best_link",
                side_effect=[
                    ("", "offline test", [], False),
                    RuntimeError("simulated later-cover failure"),
                ],
            ), self.assertRaisesRegex(RuntimeError, "simulated later-cover failure"):
                process_pdf(pdf_bytes, output_path=output_path)

            saved = output_path.read_text(encoding="utf-8")

        self.assertIn("Bìa 01", saved)
        self.assertNotIn("Bìa 02", saved)

    def test_three_real_source_failures_open_shared_breaker_and_use_search_links(self) -> None:
        class RateLimitException(Exception):
            pass

        calls = []

        class RateLimitedDDGS:
            def __init__(self, **_kwargs):
                pass

            def text(self, query, **_kwargs):
                calls.append(query)
                raise RateLimitException("429 Too Many Requests")

        ddgs_module = ModuleType("ddgs")
        ddgs_module.DDGS = RateLimitedDDGS
        with patch.dict(sys.modules, {"ddgs": ddgs_module}), patch(
            "manguon._searxng_base_url", return_value=""
        ), patch("manguon._load_search_cache", return_value=None), patch(
            "manguon._save_search_cache"
        ), patch("manguon.time.sleep") as sleep_mock:
            link, note, links, _ = _search_best_link(
                ["The Hobbit"],
                "The Hobbit",
                title="The Hobbit",
            )

        self.assertEqual(len(calls), 3)
        self.assertEqual(
            [call.args[0] for call in sleep_mock.call_args_list if call.args[0]],
            [5, 15],
        )
        self.assertIn("circuit open", note)
        self.assertEqual(manguon._SEARCH_BREAKERS["DuckDuckGo"][0], 0)
        self.assertGreater(manguon._search_breaker_remaining("DuckDuckGo"), 0)
        self.assertEqual(link, links[0]["href"])
        self.assertEqual(links[0]["source"], "Link tìm sẵn")
        self.assertIn("fahasa.com", link)

    def test_ranker_returns_ten_links_with_group_quotas_and_domain_cap(self) -> None:
        candidates = []
        categories = (
            ("ebook", ("books.google.com", "archive.org", "openlibrary.org")),
            ("sales", ("fahasa.com", "tiki.vn", "nhanam.vn")),
            ("social_feedback", ("reddit.com", "tiktok.com", "facebook.com")),
            ("other", ("example.net",)),
        )
        index = 0
        for category, hosts in categories:
            count = {"ebook": 3, "sales": 3, "social_feedback": 2, "other": 12}[category]
            for item_number in range(count):
                index += 1
                host = hosts[item_number % len(hosts)]
                if category == "social_feedback":
                    href = f"https://www.{host}/r/books/comments/{index}"
                    query_group = "social"
                    body = "Reader review and feedback for The Hobbit"
                else:
                    href = f"https://{host}/book-{item_number}-{index}"
                    query_group = category
                    body = (
                        "The Hobbit ebook epub" if category == "ebook"
                        else "Buy The Hobbit book, price and review"
                    )
                candidates.append({
                    "title": "The Hobbit",
                    "canonical_title": "The Hobbit",
                    "href": href,
                    "body": body,
                    "query_group": query_group,
                })

        top = _rank_grouped_search_results(
            candidates, ["The Hobbit"], "The Hobbit", "", "The Hobbit"
        )

        self.assertEqual(len(top), 10)
        self.assertGreaterEqual(
            sum(item["link_category"] == "ebook" for item in top), 3
        )
        self.assertGreaterEqual(
            sum(item["link_category"] == "sales" for item in top), 3
        )
        self.assertGreaterEqual(
            sum(item["link_category"] == "social_feedback" for item in top), 2
        )
        domains = [
            ".".join((urlparse(item["href"]).hostname or "").split(".")[-2:])
            for item in top
        ]
        self.assertLessEqual(max(domains.count(domain) for domain in set(domains)), 2)

    def test_search_reports_partial_result_count_when_fewer_than_five_links_exist(self) -> None:
        class BookResponse:
            ok = True

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "results": [{
                        "title": "The Hobbit",
                        "url": "https://searx.example/one-result",
                        "content": "A novel by J. R. R. Tolkien",
                    }],
                }

        requests_module = ModuleType("requests")
        requests_module.get = lambda *_args, **_kwargs: BookResponse()
        ddgs_module = ModuleType("ddgs")

        class EmptyDDGS:
            def __init__(self, **_kwargs):
                pass

            def text(self, *_args, **_kwargs):
                return []

        ddgs_module.DDGS = EmptyDDGS
        with patch.dict(
            sys.modules,
            {
                "requests": requests_module,
                "ddgs": ddgs_module,
            },
        ), patch("manguon._searxng_base_url", return_value="http://searx.test"), patch(
            "manguon._load_search_cache", return_value=None
        ), patch("manguon._save_search_cache"):
            link, search_info, results, _ = _search_best_link(
                ["The Hobbit"],
                "The Hobbit",
                title="The Hobbit",
            )

        self.assertEqual(link, "https://searx.example/one-result")
        self.assertEqual(len(results), 1)
        self.assertIn("Chỉ tìm được 1/10 link khớp tên sách", search_info)

    def test_search_ranking_uses_entire_pool_and_report_includes_scores(self) -> None:
        candidates = [
            {
                "title": title,
                "canonical_title": title,
                "href": f"https://example.com/book-{index}",
                "source": "SearXNG",
                "query": "The Hobbit",
            }
            for index, title in enumerate([
                "The Hobbit",
                "The Hobbit: There and Back Again",
                "The Hobbit book",
                "The Hobbit story",
                "A Hobbit",
                "The Hobbit novel",
                "Hobbit",
            ])
        ]
        candidates.append({
            "title": "The Hobbit",
            "canonical_title": "The Hobbit",
            "href": "javascript:alert(1)",
            "source": "SearXNG",
            "query": "The Hobbit",
        })
        top = _rank_grouped_search_results(
            candidates,
            ["The Hobbit"],
            "The Hobbit",
            "",
            "The Hobbit",
        )
        self.assertLessEqual(len(top), 7)
        self.assertNotIn("javascript:alert(1)", [item["href"] for item in top])
        scores = [float(item["final_score"]) for item in top]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(
            [item["group_rank"] for item in top],
            [str(index) for index in range(1, len(top) + 1)],
        )

        result = CoverResult(
            cover_number=1,
            page_number=None,
            row=None,
            column=None,
            ocr_text="The Hobbit",
            keywords=["The Hobbit"],
            link=top[0]["href"],
            search_results=top,
            title="The Hobbit",
        )
        report = manguon.format_results([result])
        self.assertIn("Link đầu tiên tìm được: " + top[0]["href"], report)
        self.assertIn("[điểm " + top[0]["final_score"] + "]", report)
        self.assertEqual(report.count("Query: The Hobbit"), len(top))

        one_candidate = _rank_grouped_search_results(
            candidates[:1],
            ["The Hobbit"],
            "The Hobbit",
            "",
            "The Hobbit",
        )
        self.assertEqual(len(one_candidate), 1)

    def test_pdf_and_image_keep_top_five_and_first_link_consistent(self) -> None:
        lines = [
            OCRLine(
                "THE HOBBIT",
                0.96,
                ((100, 100), (500, 100), (500, 170), (100, 170)),
            ),
            OCRLine(
                "J. R. R. TOLKIEN",
                0.91,
                ((150, 200), (450, 200), (450, 230), (150, 230)),
            ),
        ]
        top_five = [
            {
                "title": f"The Hobbit result {index}",
                "canonical_title": "The Hobbit",
                "canonical_author": "J. R. R. Tolkien",
                "href": f"https://books.example/hobbit-{index}",
                "source": "SearXNG",
                "query": "The Hobbit",
                "link_category": "ebook",
                "final_score": f"0.{9 - index}",
            }
            for index in range(1, 6)
        ]

        class FakeWorker:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def recognize(self, image):
                assert image.size > 0
                return lines

            def close(self):
                pass

        pdf_document = manguon.pymupdf.open()
        pdf_document.new_page(width=300, height=400)
        pdf_document.new_page(width=300, height=400)
        pdf_bytes = pdf_document.tobytes()
        pdf_document.close()
        image_buffer = manguon.io.BytesIO()
        manguon.Image.new("RGB", (300, 400), "white").save(image_buffer, format="PNG")

        with tempfile.TemporaryDirectory() as temp_dir, patch.dict(
            os.environ, {"TIMSACH_ENABLE_KEYBERT": "0"}
        ), patch("manguon._OCRProcessClient", return_value=FakeWorker()), patch(
            "manguon._search_best_link",
            return_value=(top_five[0]["href"], "test source", top_five, False),
        ):
            pdf_results = process_pdf(
                pdf_bytes,
                output_path=Path(temp_dir) / "pdf-results.txt",
            )
            image_results = manguon.process_image(
                image_buffer.getvalue(),
                output_path=Path(temp_dir) / "image-results.txt",
            )

        self.assertEqual(len(pdf_results), 2)
        self.assertEqual(len(image_results), 1)
        for result in [*pdf_results, *image_results]:
            self.assertEqual(len(result.search_results), 5)
            self.assertEqual(result.link, result.search_results[0]["href"])
            self.assertEqual(result.title, "The Hobbit")
            self.assertEqual(result.author, "J. R. R. TOLKIEN")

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
        self.assertIn("fahasa.com", results[0].link)
        self.assertEqual(len(results[0].search_results), 4)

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
