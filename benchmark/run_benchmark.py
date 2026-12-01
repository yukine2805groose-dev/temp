"""Run the app against labeled covers and report OCR and search metrics."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlparse

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from manguon import _fold_cover_text, _is_cover_noise, process_image  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").casefold().removeprefix("www.")
    path = unquote(parsed.path).rstrip("/")
    ignored_params = {"fbclid", "gclid"}
    query = sorted(
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.casefold() not in ignored_params and not key.casefold().startswith("utm_")
    )
    query_string = "&".join(f"{key}={value}" for key, value in query)
    return f"{host}{path}" + (f"?{query_string}" if query_string else "")


def read_manifest(path: Path) -> list[dict[str, str]]:
    category_targets: dict[str, int] = {}
    if path.suffix.casefold() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        samples = data.get("samples", []) if isinstance(data, dict) else data
        category_targets = {
            name: int(details.get("min_count", details.get("target_count", 0)))
            for name, details in data.get("categories", {}).items()
        } if isinstance(data, dict) else {}
        rows = []
        for sample in samples:
            urls = sample.get("expected_urls", sample.get("expected_link", []))
            if isinstance(urls, str):
                urls = [urls] if urls else []
            tags = sample.get("tags", [])
            if isinstance(tags, str):
                tags = [tags] if tags else []
            rows.append({
                "sample_id": str(sample.get("sample_id", "")),
                "image": str(sample.get("image", "")),
                "category": str(sample.get("category", "")),
                "tags": "|".join(str(tag) for tag in tags),
                "title": str(sample.get("expected_title", sample.get("title", ""))),
                "author": str(sample.get("expected_author", sample.get("author", ""))),
                "publisher": str(sample.get("expected_publisher", sample.get("publisher", ""))),
                "expected_link_category": str(sample.get("expected_link_category", "")),
                "expected_urls": "|".join(str(url) for url in urls),
            })
    else:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    required = {"sample_id", "image", "title", "author", "expected_urls"}
    if not rows:
        raise ValueError(
            "benchmark.json chưa có ảnh/đáp án trong samples. Thêm 15–25 mẫu thật rồi chạy lại."
        )
    if not required.issubset(rows[0]):
        raise ValueError(f"Manifest must contain samples with: {', '.join(sorted(required))}")
    if not 15 <= len(rows) <= 25:
        print(f"Warning: manifest has {len(rows)} rows; target set size is 15–25 covers.")
    if category_targets:
        for tag, minimum in category_targets.items():
            count = sum(tag in row.get("tags", "").split("|") for row in rows)
            if count < minimum:
                print(f"Warning: tag '{tag}' has {count}/{minimum} required samples.")
    return rows


def metrics(rows: list[dict[str, str]]) -> tuple[float, float]:
    total = len(rows)
    if not total:
        return 0.0, 0.0
    recall = sum(row["link_found"] == "1" for row in rows) / total
    precision_at_1 = sum(row["correct_top1"] == "1" for row in rows) / total
    return recall, precision_at_1


def author_metrics(rows: list[dict[str, str]]) -> tuple[float | None, float | None]:
    if not rows or "predicted_author" not in rows[0]:
        return None, None
    assigned = [row for row in rows if row.get("predicted_author", "").strip()]
    noise_rate = (
        sum(_is_cover_noise(row["predicted_author"]) for row in assigned) / len(assigned)
        if assigned else 0.0
    )
    labeled = [row for row in rows if row.get("author", "").strip()]
    if not labeled:
        return noise_rate, None
    correct = 0
    for row in labeled:
        predicted = _fold_cover_text(row.get("predicted_author", ""))
        expected = _fold_cover_text(row["author"])
        if predicted and fuzz.token_set_ratio(predicted, expected) >= 75:
            correct += 1
    return noise_rate, correct / len(labeled)


def field_accuracy(rows: list[dict[str, str]], expected_key: str, predicted_key: str) -> float:
    """Fuzzy field accuracy; a deliberately blank expected field must stay blank."""
    if not rows:
        return 0.0
    correct = 0
    for row in rows:
        expected = row.get(expected_key, "").strip()
        predicted = row.get(predicted_key, "").strip()
        if not expected:
            correct += not predicted
        elif predicted and fuzz.token_set_ratio(
            _fold_cover_text(predicted), _fold_cover_text(expected)
        ) >= 75:
            correct += 1
    return correct / len(rows)


def field_matches(expected: str, predicted: str) -> bool:
    expected = expected.strip()
    predicted = predicted.strip()
    if not expected:
        return not predicted
    return bool(predicted) and fuzz.token_set_ratio(
        _fold_cover_text(predicted), _fold_cover_text(expected)
    ) >= 75


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("benchmark.json")
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.csv")
    )
    parser.add_argument(
        "--baseline", type=Path,
        help="Optional earlier results.csv to compare against the current run.",
    )
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    rows = read_manifest(manifest_path)

    report: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="cover-benchmark-") as temp_dir:
        for index, row in enumerate(rows, start=1):
            image_path = (manifest_path.parent / row["image"]).resolve()
            if not image_path.is_file():
                raise FileNotFoundError(f"Image for {row['sample_id']} not found: {image_path}")

            print(f"[{index}/{len(rows)}] {row['sample_id']}: {image_path.name}")
            try:
                result = process_image(
                    image_path.read_bytes(),
                    Path(temp_dir) / f"{row['sample_id']}.txt",
                )[0]
                predicted = result.link
                predicted_title = result.title
                predicted_author = result.author
                predicted_publisher = result.publisher
                ocr_text = result.ocr_text
                normalized_ocr_text = result.normalized_ocr_text
                predicted_title_raw = result.title_raw
                predicted_author_raw = result.author_raw
                predicted_publisher_raw = result.publisher_raw
                selected_candidate = next(
                    (
                        candidate for candidate in result.search_results
                        if normalize_url(candidate.get("href", "")) == normalize_url(predicted)
                    ),
                    {},
                ) if predicted else {}
                error = result.note if not predicted else ""
            except Exception as exc:
                predicted = ""
                predicted_title = ""
                predicted_author = ""
                predicted_publisher = ""
                ocr_text = ""
                normalized_ocr_text = ""
                predicted_title_raw = ""
                predicted_author_raw = ""
                predicted_publisher_raw = ""
                selected_candidate = {}
                error = f"{type(exc).__name__}: {exc}"

            expected = [
                normalize_url(value)
                for value in row["expected_urls"].split("|")
                if value.strip()
            ]
            correct = bool(predicted) and normalize_url(predicted) in expected
            report.append({
                "sample_id": row["sample_id"],
                "image": row["image"],
                "title": row["title"],
                "author": row["author"],
                "publisher": row.get("publisher", ""),
                "category": row.get("category", ""),
                "tags": row.get("tags", ""),
                "ocr_text": ocr_text,
                "normalized_ocr_text": normalized_ocr_text,
                "predicted_title": predicted_title,
                "predicted_author": predicted_author,
                "predicted_publisher": predicted_publisher,
                "predicted_title_raw": predicted_title_raw,
                "predicted_author_raw": predicted_author_raw,
                "predicted_publisher_raw": predicted_publisher_raw,
                "title_match": "1" if field_matches(row["title"], predicted_title) else "0",
                "author_match": "1" if field_matches(row["author"], predicted_author) else "0",
                "publisher_match": "1" if field_matches(row.get("publisher", ""), predicted_publisher) else "0",
                "expected_link_category": row.get("expected_link_category", ""),
                "selected_link_category": selected_candidate.get("link_category", ""),
                "link_category_match": (
                    "1" if row.get("expected_link_category", "")
                    and row["expected_link_category"] == selected_candidate.get("link_category", "")
                    else "0"
                ),
                "selected_book_match_score": selected_candidate.get("book_match_score", ""),
                "selected_relevance_gate": selected_candidate.get("relevance_gate", ""),
                "author_noise": "1" if _is_cover_noise(predicted_author) else "0",
                "expected_urls": row["expected_urls"],
                "predicted_url": predicted,
                "link_found": "1" if predicted else "0",
                "correct_top1": "1" if correct else "0",
                "error": error,
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)

    recall, precision_at_1 = metrics(report)
    print(f"Recall: {recall:.1%} ({sum(r['link_found'] == '1' for r in report)}/{len(report)})")
    print(
        "Precision@1: "
        f"{precision_at_1:.1%} ({sum(r['correct_top1'] == '1' for r in report)}/{len(report)})"
    )
    noise_rate, author_accuracy = author_metrics(report)
    print(f"Author publisher/noise rate: {noise_rate:.1%}")
    if author_accuracy is not None:
        print(f"Author accuracy (labeled covers): {author_accuracy:.1%}")
    print(f"Detailed report: {args.output.resolve()}")
    title_accuracy = field_accuracy(report, "title", "predicted_title")
    author_field_accuracy = field_accuracy(report, "author", "predicted_author")
    publisher_accuracy = field_accuracy(report, "publisher", "predicted_publisher")
    print(f"Title accuracy: {title_accuracy:.1%}")
    print(f"Author field accuracy: {author_field_accuracy:.1%}")
    print(f"Publisher accuracy: {publisher_accuracy:.1%}")
    category_labeled = [row for row in report if row.get("expected_link_category", "").strip()]
    if category_labeled:
        category_accuracy = sum(
            row["expected_link_category"] == row["selected_link_category"]
            for row in category_labeled
        ) / len(category_labeled)
        print(
            f"Selected link category accuracy: {category_accuracy:.1%} "
            f"({len(category_labeled)} labeled cases)"
        )
    for category in sorted({row.get("category", "") for row in report} - {""}):
        subset = [row for row in report if row.get("category") == category]
        category_recall, category_top1 = metrics(subset)
        print(
            f"[{category}] Title {field_accuracy(subset, 'title', 'predicted_title'):.1%}, "
            f"Author {field_accuracy(subset, 'author', 'predicted_author'):.1%}, "
            f"Publisher {field_accuracy(subset, 'publisher', 'predicted_publisher'):.1%}, "
            f"Hit Rate {category_recall:.1%}, Top-1 {category_top1:.1%} "
            f"({len(subset)} samples)"
        )
    for tag in sorted({tag for row in report for tag in row.get("tags", "").split("|") if tag}):
        subset = [row for row in report if tag in row.get("tags", "").split("|")]
        tag_recall, tag_top1 = metrics(subset)
        tagged_categories = [row for row in subset if row.get("expected_link_category", "").strip()]
        category_text = "n/a"
        if tagged_categories:
            category_text = f"{sum(row['expected_link_category'] == row['selected_link_category'] for row in tagged_categories) / len(tagged_categories):.1%}"
        print(
            f"Tag [{tag}]: Title {field_accuracy(subset, 'title', 'predicted_title'):.1%}, "
            f"Hit Rate {tag_recall:.1%}, Top-1 {tag_top1:.1%}, "
            f"Link category {category_text} ({len(subset)} samples)"
        )

    if args.baseline:
        with args.baseline.open("r", encoding="utf-8-sig", newline="") as handle:
            baseline = list(csv.DictReader(handle))
        current_ids = {row["sample_id"] for row in report}
        baseline_ids = {row["sample_id"] for row in baseline}
        if current_ids != baseline_ids:
            raise ValueError("Baseline and current reports must contain the same sample_id values.")
        baseline_recall, baseline_precision = metrics(baseline)
        baseline_title_accuracy = field_accuracy(baseline, "title", "predicted_title")
        baseline_author_field_accuracy = field_accuracy(
            baseline, "author", "predicted_author"
        )
        baseline_publisher_accuracy = field_accuracy(
            baseline, "publisher", "predicted_publisher"
        )
        baseline_category_rows = [
            row for row in baseline if row.get("expected_link_category", "").strip()
        ]
        baseline_category_accuracy = (
            sum(row["expected_link_category"] == row.get("selected_link_category", "")
                for row in baseline_category_rows) / len(baseline_category_rows)
            if baseline_category_rows else None
        )
        print(
            f"Baseline: Recall {baseline_recall:.1%}, "
            f"Precision@1 {baseline_precision:.1%}"
        )
        change = (
            f"Change: Recall {recall - baseline_recall:+.1%}, "
            f"Precision@1 {precision_at_1 - baseline_precision:+.1%}, "
            f"Title {title_accuracy - baseline_title_accuracy:+.1%}, "
            f"Author {author_field_accuracy - baseline_author_field_accuracy:+.1%}, "
            f"Publisher {publisher_accuracy - baseline_publisher_accuracy:+.1%}"
        )
        if baseline_category_accuracy is not None and category_labeled:
            change += f", Link category {category_accuracy - baseline_category_accuracy:+.1%}"
        print(change)
        baseline_noise, baseline_author_accuracy = author_metrics(baseline)
        if baseline_noise is not None:
            print(f"Baseline author noise rate: {baseline_noise:.1%}")
            if baseline_author_accuracy is not None and author_accuracy is not None:
                print(
                    "Author change: noise rate "
                    f"{noise_rate - baseline_noise:+.1%}, accuracy "
                    f"{author_accuracy - baseline_author_accuracy:+.1%}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
