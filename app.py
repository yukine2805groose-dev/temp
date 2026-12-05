"""Desktop chat-style interface for the book-cover search pipeline."""

from __future__ import annotations

import ctypes
import html
import json
import logging
import math
import multiprocessing
import shutil
import sys
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

import pymupdf
from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QPropertyAnimation,
    QSize,
    QThread,
    QTimer,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QImage,
    QImageReader,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from manguon import (
    CoverResult,
    configure_logging,
    format_results,
    process_image,
    process_pdf,
)


APP_NAME = "TimSach"
APP_USER_MODEL_ID = "TimSachTuAnhBia.Desktop"
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
APP_LOGO_PATH = ASSETS_DIR / "logo.png"
APP_ICON_PATH = ASSETS_DIR / "logo.ico"


def _load_app_icon() -> QIcon:
    """Load the desktop application icon from bundled logo assets."""
    icon = QIcon()
    if APP_ICON_PATH.is_file():
        icon.addFile(str(APP_ICON_PATH))
    if APP_LOGO_PATH.is_file():
        icon.addFile(str(APP_LOGO_PATH))
    return icon


def _load_brand_pixmap(size: int = 40) -> QPixmap:
    """Load a crisp scaled logo pixmap for the sidebar brand header."""
    source = APP_LOGO_PATH if APP_LOGO_PATH.is_file() else APP_ICON_PATH
    if not source.is_file():
        return QPixmap()
    pixmap = QPixmap(str(source))
    if pixmap.isNull():
        return pixmap
    scaled = pixmap.scaled(
        size * 2,
        size * 2,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    scaled.setDevicePixelRatio(2.0)
    return scaled


def _app_data_dir() -> Path:
    """Return a writable per-user folder for generated output."""
    root = Path.home() / "AppData" / "Local" / APP_NAME
    root.mkdir(parents=True, exist_ok=True)
    return root


class ProcessingWorker(QObject):
    progress = Signal(int, int, str)
    succeeded = Signal(object, str)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, source: Path, output: Path) -> None:
        super().__init__()
        self.source = source
        self.output = output

    @Slot()
    def run(self) -> None:
        try:
            configure_logging()
            logging.getLogger("manguon").info(
                "Reading input file %s (%d bytes on disk).",
                self.source,
                self.source.stat().st_size,
            )
            payload = self.source.read_bytes()
            report = lambda current, total, message: self.progress.emit(  # noqa: E731
                current, total, message
            )
            if self.source.suffix.lower() == ".pdf":
                results = process_pdf(payload, self.output, report)
            else:
                results = process_image(payload, self.output, report)
            self.succeeded.emit(results, format_results(results))
        except Exception as exc:
            logging.getLogger("manguon").exception("Desktop processing failed.")
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class BookAnimationWidget(QWidget):
    """Small, lightweight opening book with a looping page-turn animation."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("bookAnimation")
        self.setFixedSize(58, 42)
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(35)
        self._timer.timeout.connect(self._advance)
        self.hide()

    def set_running(self, running: bool) -> None:
        if running:
            self._phase = 0.0
            self.show()
            self._timer.start()
        else:
            self._timer.stop()
            self.hide()

    def _advance(self) -> None:
        self._phase = (self._phase + 0.035) % (2 * 3.14159)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = QColor("#6b9db5")
        paper = QColor("#f7fbfd")
        painter.setPen(QPen(ink, 1.5))
        painter.setBrush(paper)
        painter.drawRoundedRect(5, 9, 23, 27, 3, 3)
        painter.drawRoundedRect(30, 9, 23, 27, 3, 3)
        painter.drawLine(29, 10, 29, 35)
        width = 2 + int(abs(math.cos(self._phase)) * 19)
        painter.save()
        painter.translate(29, 10)
        painter.setBrush(QColor("#dceef6"))
        painter.drawPolygon([QPoint(0, 0), QPoint(width, 2), QPoint(width, 24), QPoint(0, 25)])
        painter.restore()
        painter.end()


class ResultCard(QFrame):
    def __init__(self, item: CoverResult) -> None:
        super().__init__()
        self.setObjectName("resultCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(10)

        if item.page_number is None:
            location = "Ảnh riêng"
        elif item.row is None or item.column is None:
            location = f"Trang {item.page_number} · nguyên trang"
        else:
            location = f"Trang {item.page_number} · hàng {item.row} · cột {item.column}"
        heading = QLabel(f"Bìa {item.cover_number:02d}  <span class='muted'>{location}</span>")
        heading.setObjectName("resultHeading")
        heading.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(heading)

        ocr = html.escape(item.ocr_text.strip() or "Không nhận dạng được chữ trên ảnh.")
        keywords = "".join(
            f"<span class='chip'>{html.escape(word)}</span> " for word in item.keywords
        ) or "<span class='muted'>Chưa trích được từ khóa.</span>"
        body = [
            "<div class='section'>VĂN BẢN NHẬN DẠNG</div>",
            f"<div class='ocr'>{ocr.replace(chr(10), '<br>')}</div>",
            "<div class='section'>TỪ KHÓA</div>",
            f"<div>{keywords}</div>",
            "<div class='section'>LINK TÌM ĐƯỢC</div>",
        ]
        if item.link:
            safe_link = html.escape(item.link, quote=True)
            body.append(f"<div>✨ Phù hợp nhất: <a href='{safe_link}'>{safe_link}</a></div>")
        elif item.note:
            body.append(f"<div class='muted'>{html.escape(item.note)}</div>")
        else:
            body.append("<div class='muted'>Chưa có link phù hợp.</div>")

        if item.search_results:
            body.append("<ol class='links'>")
            for candidate in item.search_results:
                category_label = {
                    "ebook": "Ebook / đọc sách",
                    "sales": "Web bán sách",
                    "review": "Feedback / review / tóm tắt",
                    "other": "Kết quả liên quan",
                }.get(candidate.get("link_category", "other"), "Kết quả liên quan")
                body.append(f"<div class='muted'><strong>{category_label}</strong></div>")
                title = html.escape(candidate.get("title") or candidate.get("href") or "Kết quả")
                href = html.escape(candidate.get("href", ""), quote=True)
                description = html.escape(candidate.get("body", ""))
                source = html.escape(candidate.get("source", ""))
                query = html.escape(candidate.get("query", ""))
                score = html.escape(candidate.get("final_score", "0"))
                if href:
                    body.append(f"<li><a href='{href}'>{title}</a>")
                else:
                    body.append(f"<li>{title}")
                details = [f"Điểm: {score}"]
                if source:
                    details.append(f"Nguồn: {source}")
                if query:
                    details.append(f"Query: {query}")
                body.append(f"<div class='muted'>{' · '.join(details)}</div>")
                if description:
                    body.append(f"<div class='muted'>{description}</div>")
                body.append("</li>")
            body.append("</ol>")
        elif not item.link:
            body.append("<div class='muted'>Không có URL ứng viên hợp lệ từ các nguồn tìm kiếm.</div>")

        if item.link and item.note:
            body.append(f"<div class='muted'>{html.escape(item.note)}</div>")

        details = QLabel("".join(body))
        details.setObjectName("resultBody")
        details.setWordWrap(True)
        details.setTextFormat(Qt.TextFormat.RichText)
        details.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        details.setOpenExternalLinks(True)
        details.setStyleSheet(
            "QLabel#resultBody { color: #35566a; font-size: 13px; }"
            "QLabel#resultBody a { color: #4b8eaf; text-decoration: none; }"
            "QLabel#resultBody .section { color: #8298a4; font-size: 10px;"
            " font-weight: 700; letter-spacing: 1px; margin-top: 8px; }"
            "QLabel#resultBody .muted { color: #81919a; }"
            "QLabel#resultBody .ocr { background: #f2f7fa; padding: 9px;"
            " border-radius: 8px; }"
            "QLabel#resultBody .chip { background: #e4f1f7; color: #4e8098;"
            " padding: 4px 8px; border-radius: 9px; }"
            "QLabel#resultBody .links { margin-top: 5px; }"
        )
        layout.addWidget(details)


GUIDE_CONTENT_HTML = """
<div class='intro'>
  <strong>Xin chào! Chào mừng bạn đến với ứng dụng Tìm sách từ ảnh bìa.</strong>
</div>

<div class='step'>
  <div class='step-title'>Bước 1: Chọn tài liệu</div>
  <ul>
    <li>Nhấn nút chọn ảnh để tải ảnh bìa sách lên.</li>
    <li>Có thể chọn ảnh JPG, JPEG, PNG, WEBP.</li>
    <li>Có thể chọn file PDF chứa nhiều trang hoặc nhiều bìa sách.</li>
  </ul>
</div>

<div class='step'>
  <div class='step-title'>Bước 2: Nhận diện sách</div>
  <ul>
    <li>Nhấn nút bắt đầu xử lý (nếu giao diện hiện tại yêu cầu).</li>
    <li>Ứng dụng sẽ tự động nhận diện và tách các bìa sách.</li>
    <li>Công nghệ OCR sẽ đọc nội dung trên bìa để trích xuất tên sách, tác giả và nhà xuất bản.</li>
  </ul>
</div>

<div class='step'>
  <div class='step-title'>Bước 3: Tìm kiếm thông tin</div>
  <ul>
    <li>Ứng dụng tự động tìm kiếm thông tin sách trên Internet.</li>
    <li>Kết quả được phân loại thành:
      <ul class='sub'>
        <li><strong>Ebook:</strong> Nguồn đọc hoặc tải sách điện tử.</li>
        <li><strong>Mua sách:</strong> Các trang bán sách.</li>
        <li><strong>Review:</strong> Các bài đánh giá và giới thiệu sách.</li>
      </ul>
    </li>
  </ul>
</div>

<div class='step'>
  <div class='step-title'>Bước 4: Xem kết quả</div>
  <ul>
    <li>Nhấn vào các liên kết để truy cập nguồn thông tin.</li>
    <li>Có thể xem kết quả của từng cuốn sách trong các thẻ kết quả.</li>
    <li>Kết quả xử lý được lưu vào file <code>ket_qua.txt</code> theo chức năng hiện có.</li>
  </ul>
</div>

<div class='note'>
  <div class='note-title'>Lưu ý:</div>
  <ul>
    <li>Nên sử dụng ảnh bìa rõ nét, không bị mờ hoặc che khuất.</li>
    <li>Ảnh chụp càng rõ thì khả năng nhận diện càng tốt.</li>
    <li>Kết quả tìm kiếm phụ thuộc vào dữ liệu có sẵn trên Internet.</li>
  </ul>
</div>

<div class='closing'>Chúc bạn tìm được những cuốn sách mình cần!</div>
"""


class GuideCard(QFrame):
    """Clickable sidebar card that opens the in-window user guide popup."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("guideCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Xem hướng dẫn sử dụng")
        self.setProperty("active", False)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 9, 10, 9)
        layout.setSpacing(9)

        icon_badge = QLabel("?")
        icon_badge.setObjectName("guideCardIcon")
        icon_badge.setFixedSize(30, 30)
        icon_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(icon_badge, alignment=Qt.AlignmentFlag.AlignVCenter)

        text_box = QVBoxLayout()
        text_box.setContentsMargins(0, 0, 0, 0)
        text_box.setSpacing(2)

        title = QLabel("Hướng dẫn sử dụng")
        title.setObjectName("guideCardTitle")
        desc = QLabel("Xem cách sử dụng ứng dụng")
        desc.setObjectName("guideCardDesc")
        desc.setWordWrap(True)

        text_box.addWidget(title)
        text_box.addWidget(desc)
        layout.addLayout(text_box, 1)

    def set_active(self, active: bool) -> None:
        self.setProperty("active", active)
        self.style().unpolish(self)
        self.style().polish(self)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class GuidePopup(QFrame):
    """In-window floating chat-style popup displaying step-by-step usage guide."""

    closed = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("guidePopup")
        self.setFixedWidth(420)
        self.hide()

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(26)
        shadow.setOffset(0, 8)
        shadow.setColor(QColor(36, 75, 98, 42))
        self.setGraphicsEffect(shadow)

        self._slide_anim = QPropertyAnimation(self, b"pos", self)
        self._slide_anim.setDuration(160)
        self._slide_anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 8)
        root.setSpacing(0)

        header = QFrame()
        header.setObjectName("guidePopupHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 12, 12, 11)
        header_layout.setSpacing(9)

        badge = QLabel("?")
        badge.setObjectName("guidePopupIcon")
        badge.setFixedSize(26, 26)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_layout.addWidget(badge, alignment=Qt.AlignmentFlag.AlignVCenter)

        title = QLabel("Hướng dẫn sử dụng")
        title.setObjectName("guidePopupTitle")
        header_layout.addWidget(title, 1, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.close_button = QPushButton("✕")
        self.close_button.setObjectName("guidePopupClose")
        self.close_button.setFixedSize(28, 28)
        self.close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_button.setToolTip("Đóng hướng dẫn")
        self.close_button.clicked.connect(self.close_popup)
        header_layout.addWidget(self.close_button, alignment=Qt.AlignmentFlag.AlignVCenter)
        root.addWidget(header)

        self.scroll = QScrollArea()
        self.scroll.setObjectName("guidePopupScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)

        body_wrap = QWidget()
        body_wrap.setObjectName("guidePopupBodyWrap")
        body_layout = QVBoxLayout(body_wrap)
        body_layout.setContentsMargins(16, 14, 16, 16)
        body_layout.setSpacing(0)

        body_label = QLabel(
            "<style>"
            "body, div { color: #35566a; font-size: 13px; line-height: 1.45; }"
            ".intro { background: #edf4f7; color: #244b62; padding: 11px 13px;"
            " border-radius: 12px; margin-bottom: 11px; }"
            ".step { background: #f8fbfd; border: 1px solid #e1edf3;"
            " border-radius: 11px; padding: 10px 12px; margin-bottom: 9px; }"
            ".step-title { color: #244b62; font-weight: 700; margin-bottom: 4px; }"
            "ul { margin: 2px 0 0 18px; padding: 0; }"
            "li { margin-bottom: 3px; }"
            "ul.sub { margin: 3px 0 0 16px; }"
            ".note { background: #eef6fa; border: 1px solid #d5e7f0;"
            " border-radius: 11px; padding: 10px 12px; margin-top: 2px; margin-bottom: 10px; }"
            ".note-title { color: #2d556c; font-weight: 700; margin-bottom: 4px; }"
            ".closing { color: #2d5c75; font-weight: 650; text-align: center;"
            " background: #dceef6; border-radius: 10px; padding: 9px 12px; }"
            "code { background: #e4f1f7; color: #244b62; padding: 1px 5px; border-radius: 4px; }"
            "</style>" + GUIDE_CONTENT_HTML
        )
        body_label.setObjectName("guidePopupBody")
        body_label.setWordWrap(True)
        body_label.setTextFormat(Qt.TextFormat.RichText)
        body_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body_layout.addWidget(body_label)
        self.scroll.setWidget(body_wrap)
        root.addWidget(self.scroll, 1)

    def open_at(self, target_pos: QPoint, popup_height: int) -> None:
        self._slide_anim.stop()
        self.setFixedHeight(popup_height)
        start_pos = QPoint(max(8, target_pos.x() - 12), target_pos.y())
        self.move(start_pos)
        self.show()
        self.raise_()
        self.scroll.verticalScrollBar().setValue(0)
        self._slide_anim.setStartValue(start_pos)
        self._slide_anim.setEndValue(target_pos)
        self._slide_anim.start()

    def close_popup(self) -> None:
        if self.isVisible():
            self._slide_anim.stop()
            self.hide()
            self.closed.emit()


class PdfPreviewWorker(QObject):
    """Render one PDF page off the UI thread for responsive document preview."""

    ready = Signal(int, int, int, QImage)
    failed = Signal(int, str)
    finished = Signal()

    def __init__(
        self,
        token: int,
        pdf_path: Path,
        page_index: int,
        max_side: int = 1100,
    ) -> None:
        super().__init__()
        self.token = token
        self.pdf_path = pdf_path
        self.page_index = page_index
        self.max_side = max_side

    @Slot()
    def run(self) -> None:
        document = None
        try:
            document = pymupdf.open(str(self.pdf_path))
            total_pages = document.page_count
            if total_pages <= 0:
                self.failed.emit(self.token, "Tệp PDF không có trang nào để xem trước.")
                return
            safe_index = max(0, min(self.page_index, total_pages - 1))
            page = document.load_page(safe_index)
            rect = page.rect
            longest = max(float(rect.width), float(rect.height), 1.0)
            scale = min(2.0, self.max_side / longest)
            scale = max(scale, 0.2)
            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale),
                colorspace=pymupdf.csRGB,
                alpha=False,
            )
            image = QImage(
                pix.samples,
                pix.width,
                pix.height,
                pix.stride,
                QImage.Format.Format_RGB888,
            ).copy()
            pix = None
            if image.isNull():
                self.failed.emit(self.token, "Không thể tạo ảnh xem trước cho trang PDF này.")
                return
            self.ready.emit(self.token, safe_index, total_pages, image)
        except Exception:
            self.failed.emit(
                self.token,
                "Không đọc được tệp PDF này. Vui lòng kiểm tra tệp có bị hỏng hoặc khóa mật khẩu không.",
            )
        finally:
            if document is not None:
                try:
                    document.close()
                except Exception:
                    pass
            self.finished.emit()


class ClickablePreviewLabel(QLabel):
    """QLabel that emits a click signal when showing an expandable preview."""

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._clickable = False

    def set_clickable(self, enabled: bool) -> None:
        self._clickable = enabled
        self.setCursor(
            Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor
        )

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if (
            self._clickable
            and event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.pos())
        ):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class ImageZoomOverlay(QFrame):
    """In-window lightbox overlay for inspecting a larger image or PDF page."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("zoomOverlay")
        self._source_image = QImage()
        self.hide()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(36, 28, 36, 28)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.card = QFrame()
        self.card.setObjectName("zoomCard")
        card_layout = QVBoxLayout(self.card)
        card_layout.setContentsMargins(16, 12, 16, 16)
        card_layout.setSpacing(10)

        header = QHBoxLayout()
        self.title_label = QLabel("")
        self.title_label.setObjectName("zoomTitle")
        header.addWidget(self.title_label, 1)

        close_btn = QPushButton("✕")
        close_btn.setObjectName("guidePopupClose")
        close_btn.setFixedSize(28, 28)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setToolTip("Đóng xem lớn")
        close_btn.clicked.connect(self.close_overlay)
        header.addWidget(close_btn)
        card_layout.addLayout(header)

        self.image_label = QLabel()
        self.image_label.setObjectName("zoomImage")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(self.image_label, 1)

        outer.addWidget(self.card)

    def open_image(self, image: QImage, title: str) -> None:
        if image.isNull():
            return
        self._source_image = image
        self.title_label.setText(title)
        self.sync_geometry()
        self.show()
        self.raise_()

    def sync_geometry(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self.setGeometry(0, 0, parent.width(), parent.height())
        max_w = max(320, parent.width() - 120)
        max_h = max(240, parent.height() - 130)
        self.card.setMaximumSize(max_w, max_h)
        if not self._source_image.isNull():
            target = QSize(max_w - 36, max_h - 72)
            scaled = QPixmap.fromImage(self._source_image).scaled(
                target,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.image_label.setPixmap(scaled)

    def close_overlay(self) -> None:
        if self.isVisible():
            self.hide()
            self._source_image = QImage()
            self.image_label.clear()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if (
            event.button() == Qt.MouseButton.LeftButton
            and not self.card.geometry().contains(event.pos())
        ):
            self.close_overlay()
        super().mouseReleaseEvent(event)


class FilePreviewPanel(QFrame):
    """Compact preview area for selected cover images and multi-page PDF files."""

    zoom_requested = Signal(QImage, str)
    pdf_first_page_ready = Signal(Path, int, QImage)
    MAX_CACHED_PDF_PAGES = 12
    MAX_IMAGE_PREVIEW_DECODE = 1800

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("previewPanel")
        self._request_token = 0
        self._active_path: Path | None = None
        self._active_mode = "empty"
        self._image_preview = QImage()
        self._image_orig_size = QSize()
        self._pdf_cache: OrderedDict[int, QImage] = OrderedDict()
        self._pdf_total_pages = 0
        self._pdf_current_page = 0
        self._pdf_loading = False
        self._active_threads: set[QThread] = set()
        self._active_workers: list[PdfPreviewWorker] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.stack = QStackedWidget()
        self.stack.setObjectName("previewStack")
        root.addWidget(self.stack)

        # Page 0: Empty placeholder
        placeholder_page = QFrame()
        placeholder_page.setObjectName("previewPlaceholder")
        placeholder_page.setFixedHeight(58)
        ph_layout = QHBoxLayout(placeholder_page)
        ph_layout.setContentsMargins(14, 10, 14, 10)
        ph_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.placeholder_label = QLabel("Chưa có tài liệu xem trước")
        self.placeholder_label.setObjectName("previewPlaceholderText")
        ph_layout.addWidget(self.placeholder_label)
        self.stack.addWidget(placeholder_page)

        # Page 1: Image preview
        image_page = QWidget()
        img_layout = QVBoxLayout(image_page)
        img_layout.setContentsMargins(0, 0, 0, 0)
        img_layout.setSpacing(6)

        img_box = QFrame()
        img_box.setObjectName("previewStage")
        img_box.setFixedHeight(172)
        img_box_layout = QVBoxLayout(img_box)
        img_box_layout.setContentsMargins(10, 8, 10, 8)
        self.image_label = ClickablePreviewLabel()
        self.image_label.setObjectName("previewImageLabel")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.image_label.setMinimumSize(1, 1)
        self.image_label.setToolTip("Bấm vào ảnh để xem kích thước lớn hơn")
        self.image_label.clicked.connect(self._emit_image_zoom)
        img_box_layout.addWidget(self.image_label)
        img_layout.addWidget(img_box)

        img_meta = QHBoxLayout()
        img_meta.setContentsMargins(2, 0, 2, 0)
        img_meta.setSpacing(6)
        self.image_badge = QLabel("🖼 ẢNH")
        self.image_badge.setObjectName("previewTypeBadge")
        img_meta.addWidget(self.image_badge)
        self.image_name_label = QLabel("")
        self.image_name_label.setObjectName("previewFileName")
        img_meta.addWidget(self.image_name_label, 1)
        self.image_dim_label = QLabel("")
        self.image_dim_label.setObjectName("previewMetaHint")
        img_meta.addWidget(self.image_dim_label)
        img_layout.addLayout(img_meta)
        self.stack.addWidget(image_page)

        # Page 2: PDF preview with vertical scroll and page navigation
        pdf_page = QWidget()
        pdf_layout = QVBoxLayout(pdf_page)
        pdf_layout.setContentsMargins(0, 0, 0, 0)
        pdf_layout.setSpacing(6)

        self.pdf_scroll = QScrollArea()
        self.pdf_scroll.setObjectName("previewPdfScroll")
        self.pdf_scroll.setWidgetResizable(True)
        self.pdf_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.pdf_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.pdf_scroll.verticalScrollBar().setSingleStep(16)
        self.pdf_scroll.setFixedHeight(172)

        pdf_stage = QWidget()
        pdf_stage.setObjectName("previewPdfStage")
        pdf_stage_layout = QVBoxLayout(pdf_stage)
        pdf_stage_layout.setContentsMargins(10, 8, 10, 8)
        pdf_stage_layout.setAlignment(
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop
        )

        self.pdf_page_label = ClickablePreviewLabel()
        self.pdf_page_label.setObjectName("previewPdfLabel")
        self.pdf_page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pdf_page_label.setToolTip("Cuộn để xem trang hoặc bấm để phóng to")
        self.pdf_page_label.clicked.connect(self._emit_pdf_zoom)

        self._pdf_opacity = QGraphicsOpacityEffect(self.pdf_page_label)
        self._pdf_opacity.setOpacity(1.0)
        self.pdf_page_label.setGraphicsEffect(self._pdf_opacity)
        self._pdf_fade = QPropertyAnimation(self._pdf_opacity, b"opacity", self)
        self._pdf_fade.setDuration(130)
        self._pdf_fade.setEasingCurve(QEasingCurve.Type.OutCubic)

        pdf_stage_layout.addWidget(self.pdf_page_label)
        self.pdf_scroll.setWidget(pdf_stage)
        pdf_layout.addWidget(self.pdf_scroll)

        pdf_nav = QHBoxLayout()
        pdf_nav.setContentsMargins(2, 0, 2, 0)
        pdf_nav.setSpacing(6)

        self.pdf_badge = QLabel("📄 PDF")
        self.pdf_badge.setObjectName("previewTypeBadge")
        pdf_nav.addWidget(self.pdf_badge)

        self.pdf_name_label = QLabel("")
        self.pdf_name_label.setObjectName("previewFileName")
        pdf_nav.addWidget(self.pdf_name_label, 1)

        self.prev_page_button = QPushButton("◀")
        self.prev_page_button.setObjectName("pdfNavButton")
        self.prev_page_button.setFixedSize(28, 24)
        self.prev_page_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.prev_page_button.setToolTip("Trang trước")
        self.prev_page_button.clicked.connect(self._go_prev_page)
        pdf_nav.addWidget(self.prev_page_button)

        self.pdf_page_info = QLabel("Trang 0/0")
        self.pdf_page_info.setObjectName("pdfPageInfo")
        self.pdf_page_info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pdf_nav.addWidget(self.pdf_page_info)

        self.next_page_button = QPushButton("▶")
        self.next_page_button.setObjectName("pdfNavButton")
        self.next_page_button.setFixedSize(28, 24)
        self.next_page_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_page_button.setToolTip("Trang tiếp theo")
        self.next_page_button.clicked.connect(self._go_next_page)
        pdf_nav.addWidget(self.next_page_button)

        pdf_layout.addLayout(pdf_nav)
        self.stack.addWidget(pdf_page)

        # Page 3: Error / invalid file message
        error_page = QFrame()
        error_page.setObjectName("previewError")
        error_page.setFixedHeight(68)
        err_layout = QHBoxLayout(error_page)
        err_layout.setContentsMargins(14, 10, 14, 10)
        err_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.error_label = QLabel("")
        self.error_label.setObjectName("previewErrorText")
        self.error_label.setWordWrap(True)
        self.error_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        err_layout.addWidget(self.error_label)
        self.stack.addWidget(error_page)

        self.clear()

    def clear(self) -> None:
        self._request_token += 1
        self._active_path = None
        self._active_mode = "empty"
        self._image_preview = QImage()
        self._image_orig_size = QSize()
        self._pdf_cache.clear()
        self._pdf_total_pages = 0
        self._pdf_current_page = 0
        self._pdf_loading = False
        self.image_label.clear()
        self.image_label.set_clickable(False)
        self.pdf_page_label.clear()
        self.pdf_page_label.set_clickable(False)
        self.stack.setCurrentIndex(0)
        self.setFixedHeight(58)
        self.updateGeometry()

    def show_error(self, message: str) -> None:
        self._request_token += 1
        self._active_mode = "error"
        self._image_preview = QImage()
        self._pdf_cache.clear()
        self._pdf_total_pages = 0
        self._pdf_current_page = 0
        self._pdf_loading = False
        self.image_label.clear()
        self.pdf_page_label.clear()
        self.error_label.setText(message)
        self.stack.setCurrentIndex(3)
        self.setFixedHeight(68)
        self.updateGeometry()

    def load_file(self, path: Path) -> bool:
        suffix = path.suffix.lower()
        if suffix != ".pdf" and suffix not in SUPPORTED_IMAGE_SUFFIXES:
            self.show_error("Định dạng không hợp lệ. Vui lòng chọn ảnh JPG, JPEG, PNG, WEBP hoặc PDF.")
            return False
        if not path.is_file():
            self.show_error(f"Không tìm thấy tệp: {path.name}")
            return False

        self.clear()
        self._active_path = path
        if suffix == ".pdf":
            self._start_pdf_preview(path)
        else:
            self._load_image_preview(path)
        return True

    def _set_elided_filename(self, label: QLabel, name: str, full_path: Path) -> None:
        metrics = QFontMetrics(label.font())
        max_px = max(140, label.width() or 280)
        label.setText(metrics.elidedText(name, Qt.TextElideMode.ElideMiddle, max_px))
        label.setToolTip(str(full_path))

    def _load_image_preview(self, path: Path) -> None:
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        orig_size = reader.size()
        if orig_size.isValid() and max(orig_size.width(), orig_size.height()) > self.MAX_IMAGE_PREVIEW_DECODE:
            scaled_target = orig_size.scaled(
                QSize(self.MAX_IMAGE_PREVIEW_DECODE, self.MAX_IMAGE_PREVIEW_DECODE),
                Qt.AspectRatioMode.KeepAspectRatio,
            )
            reader.setScaledSize(scaled_target)
        image = reader.read()
        if image.isNull():
            self.show_error(f"Không đọc được tệp ảnh {path.name}. Vui lòng kiểm tra lại.")
            return

        self._active_mode = "image"
        self._image_preview = image
        self._image_orig_size = orig_size if orig_size.isValid() else image.size()
        self.stack.setCurrentIndex(1)
        self.setFixedHeight(208)
        self.updateGeometry()
        self._set_elided_filename(self.image_name_label, path.name, path)
        self.image_dim_label.setText(
            f"{self._image_orig_size.width()} × {self._image_orig_size.height()} px · Bấm để phóng to"
        )
        self.image_label.set_clickable(True)
        self._render_scaled_image()
        QTimer.singleShot(0, self._render_scaled_image)

    def _render_scaled_image(self) -> None:
        if self._image_preview.isNull():
            return
        avail = self.image_label.size()
        w = avail.width() if avail.width() >= 120 else max(self.width() - 28, 380)
        h = avail.height() if avail.height() >= 80 else 152
        target = QSize(w, h)
        pixmap = QPixmap.fromImage(self._image_preview).scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(pixmap)

    def _start_pdf_preview(self, path: Path) -> None:
        self._active_mode = "pdf"
        self._pdf_current_page = 0
        self._pdf_total_pages = 0
        self.stack.setCurrentIndex(2)
        self.setFixedHeight(210)
        self.updateGeometry()
        self._set_elided_filename(self.pdf_name_label, path.name, path)
        self.pdf_page_label.clear()
        self.pdf_page_label.setText("Đang tải xem trước trang PDF…")
        self.pdf_page_label.set_clickable(False)
        self._update_pdf_nav_controls()
        self._request_pdf_page(0)

    def _request_pdf_page(self, page_index: int) -> None:
        if self._active_path is None:
            return
        if page_index in self._pdf_cache:
            self._pdf_cache.move_to_end(page_index)
            self._display_pdf_page(page_index, self._pdf_cache[page_index], fade=True)
            return

        self._pdf_loading = True
        self._update_pdf_nav_controls()
        if self._pdf_total_pages > 0:
            self.pdf_page_info.setText(f"Trang {page_index + 1}/{self._pdf_total_pages}")

        token = self._request_token
        thread = QThread()
        worker = PdfPreviewWorker(token, self._active_path, page_index)
        worker.moveToThread(thread)
        self._active_threads.add(thread)
        self._active_workers.append(worker)

        thread.started.connect(worker.run)
        worker.ready.connect(self._on_pdf_page_ready)
        worker.failed.connect(self._on_pdf_page_failed)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(partial(self._cleanup_thread, thread, worker))
        thread.finished.connect(thread.deleteLater)
        thread.start()

    @Slot(int, int, int, QImage)
    def _on_pdf_page_ready(
        self, token: int, page_index: int, total_pages: int, image: QImage
    ) -> None:
        if token != self._request_token or self._active_mode != "pdf":
            return
        self._pdf_loading = False
        self._pdf_total_pages = total_pages
        self._pdf_cache[page_index] = image
        self._pdf_cache.move_to_end(page_index)
        while len(self._pdf_cache) > self.MAX_CACHED_PDF_PAGES:
            self._pdf_cache.popitem(last=False)
        if page_index == 0 and self._active_path is not None:
            self.pdf_first_page_ready.emit(self._active_path, total_pages, image)
        if page_index == self._pdf_current_page:
            self._display_pdf_page(page_index, image, fade=True)
        else:
            self._update_pdf_nav_controls()

    @Slot(int, str)
    def _on_pdf_page_failed(self, token: int, message: str) -> None:
        if token != self._request_token:
            return
        self._pdf_loading = False
        self.show_error(message)

    def _cleanup_thread(self, thread: QThread, worker: PdfPreviewWorker) -> None:
        self._active_threads.discard(thread)
        if worker in self._active_workers:
            self._active_workers.remove(worker)

    def _display_pdf_page(self, page_index: int, image: QImage, fade: bool = False) -> None:
        self._pdf_current_page = page_index
        viewport_w = max(220, self.pdf_scroll.viewport().width() - 42)
        source_pixmap = QPixmap.fromImage(image)
        if source_pixmap.width() > viewport_w:
            scaled = source_pixmap.scaledToWidth(
                viewport_w, Qt.TransformationMode.SmoothTransformation
            )
        else:
            scaled = source_pixmap
        self.pdf_page_label.setPixmap(scaled)
        self.pdf_page_label.set_clickable(True)
        self.pdf_scroll.verticalScrollBar().setValue(0)
        self._update_pdf_nav_controls()
        if fade:
            self._pdf_fade.stop()
            self._pdf_opacity.setOpacity(0.35)
            self._pdf_fade.setStartValue(0.35)
            self._pdf_fade.setEndValue(1.0)
            self._pdf_fade.start()

    def _update_pdf_nav_controls(self) -> None:
        if self._pdf_total_pages <= 0:
            self.pdf_page_info.setText("Đang đọc…")
            self.prev_page_button.setEnabled(False)
            self.next_page_button.setEnabled(False)
            return
        self.pdf_page_info.setText(
            f"Trang {self._pdf_current_page + 1}/{self._pdf_total_pages}"
        )
        self.prev_page_button.setEnabled(self._pdf_current_page > 0)
        self.next_page_button.setEnabled(self._pdf_current_page < self._pdf_total_pages - 1)

    def _go_prev_page(self) -> None:
        if self._pdf_current_page > 0:
            self._pdf_current_page -= 1
            self._request_pdf_page(self._pdf_current_page)

    def _go_next_page(self) -> None:
        if self._pdf_current_page + 1 < self._pdf_total_pages:
            self._pdf_current_page += 1
            self._request_pdf_page(self._pdf_current_page)

    def _emit_image_zoom(self) -> None:
        if self._active_path is not None and not self._image_preview.isNull():
            self.zoom_requested.emit(self._image_preview, self._active_path.name)

    def _emit_pdf_zoom(self) -> None:
        if self._active_path is None:
            return
        image = self._pdf_cache.get(self._pdf_current_page)
        if image is not None and not image.isNull():
            title = (
                f"{self._active_path.name} · Trang "
                f"{self._pdf_current_page + 1}/{self._pdf_total_pages}"
            )
            self.zoom_requested.emit(image, title)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._active_mode == "image" and not self._image_preview.isNull():
            self._render_scaled_image()
            if self._active_path is not None:
                self._set_elided_filename(
                    self.image_name_label, self._active_path.name, self._active_path
                )
        elif self._active_mode == "pdf":
            if self._active_path is not None:
                self._set_elided_filename(
                    self.pdf_name_label, self._active_path.name, self._active_path
                )
            cached = self._pdf_cache.get(self._pdf_current_page)
            if cached is not None:
                self._display_pdf_page(self._pdf_current_page, cached, fade=False)

    def current_image(self, path: Path) -> QImage:
        """Return the already-decoded preview QImage if it matches path."""
        if self._active_path == path and self._active_mode == "image":
            return self._image_preview
        return QImage()

    def current_pdf_first_page(self, path: Path) -> tuple[int, QImage]:
        """Return (total_pages, first_page_image) from preview state without re-reading."""
        if self._active_path == path and self._active_mode == "pdf":
            return self._pdf_total_pages, self._pdf_cache.get(0, QImage())
        return 0, QImage()

    def shutdown(self) -> None:
        self._request_token += 1
        for thread in list(self._active_threads):
            thread.quit()
            thread.wait(1500)
        self._active_threads.clear()
        self._active_workers.clear()
        self._pdf_cache.clear()


def _rounded_pixmap(pixmap: QPixmap, radius: int = 10) -> QPixmap:
    """Clip a scaled preview pixmap with smooth rounded corners."""
    if pixmap.isNull():
        return pixmap
    out = QPixmap(pixmap.size())
    out.setDevicePixelRatio(pixmap.devicePixelRatio())
    out.fill(Qt.GlobalColor.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    logical_w = pixmap.width() / pixmap.devicePixelRatio()
    logical_h = pixmap.height() / pixmap.devicePixelRatio()
    path.addRoundedRect(0, 0, logical_w, logical_h, radius, radius)
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, pixmap)
    painter.end()
    return out


class UserAttachmentBubble(QFrame):
    """Right-aligned user chat bubble showing the uploaded image or PDF card."""

    zoom_requested = Signal(QImage, str)
    pdf_clicked = Signal(Path, int, QImage)
    MAX_IMAGE_WIDTH = 220
    MAX_IMAGE_HEIGHT = 280
    MAX_PDF_THUMB_HEIGHT = 165

    def __init__(
        self,
        source_path: Path,
        is_pdf: bool,
        image: QImage | None = None,
        total_pages: int = 0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.source_path = source_path
        self.is_pdf = is_pdf
        self._image = image if image is not None else QImage()
        self._total_pages = total_pages
        self.setObjectName("userPdfBubble" if is_pdf else "userImageBubble")
        self.setMaximumWidth(246)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.thumb_label = ClickablePreviewLabel()
        self.thumb_label.setObjectName("userBubbleThumb")
        self.thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.thumb_label)

        if is_pdf:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip("Bấm để xem trước trang PDF")
            self.thumb_label.clicked.connect(self._on_pdf_clicked)

            meta_row = QHBoxLayout()
            meta_row.setContentsMargins(2, 0, 2, 0)
            meta_row.setSpacing(6)

            badge = QLabel("📄 PDF")
            badge.setObjectName("userPdfBadge")
            meta_row.addWidget(badge)

            info_col = QVBoxLayout()
            info_col.setContentsMargins(0, 0, 0, 0)
            info_col.setSpacing(1)

            self.name_label = QLabel()
            self.name_label.setObjectName("userBubbleFileName")
            metrics = QFontMetrics(self.name_label.font())
            self.name_label.setText(
                metrics.elidedText(source_path.name, Qt.TextElideMode.ElideMiddle, 152)
            )
            self.name_label.setToolTip(str(source_path))

            self.pages_label = QLabel()
            self.pages_label.setObjectName("userPdfPages")
            info_col.addWidget(self.name_label)
            info_col.addWidget(self.pages_label)
            meta_row.addLayout(info_col, 1)
            layout.addLayout(meta_row)

            self._apply_pdf_visuals()
        else:
            self.thumb_label.setToolTip("Bấm vào ảnh để xem kích thước lớn hơn")
            self.thumb_label.clicked.connect(self._on_image_clicked)

            self.name_label = QLabel()
            self.name_label.setObjectName("userBubbleFileName")
            self.name_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
            metrics = QFontMetrics(self.name_label.font())
            self.name_label.setText(
                metrics.elidedText(source_path.name, Qt.TextElideMode.ElideMiddle, 218)
            )
            self.name_label.setToolTip(str(source_path))
            layout.addWidget(self.name_label)

            self._apply_image_visuals()

    def _apply_image_visuals(self) -> None:
        if self._image.isNull():
            self.thumb_label.setText("Không hiển thị được ảnh")
            self.thumb_label.set_clickable(False)
            return
        scaled = QPixmap.fromImage(self._image).scaled(
            QSize(self.MAX_IMAGE_WIDTH, self.MAX_IMAGE_HEIGHT),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        rounded = _rounded_pixmap(scaled, radius=10)
        self.thumb_label.setPixmap(rounded)
        self.thumb_label.setFixedSize(rounded.size())
        self.thumb_label.set_clickable(True)

    def _apply_pdf_visuals(self) -> None:
        if self._total_pages > 0:
            self.pages_label.setText(f"{self._total_pages} trang · Bấm để xem")
        else:
            self.pages_label.setText("Đang đọc số trang…")
        if not self._image.isNull():
            scaled = QPixmap.fromImage(self._image).scaled(
                QSize(self.MAX_IMAGE_WIDTH, self.MAX_PDF_THUMB_HEIGHT),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            rounded = _rounded_pixmap(scaled, radius=8)
            self.thumb_label.setPixmap(rounded)
            self.thumb_label.setFixedSize(rounded.size())
            self.thumb_label.set_clickable(True)
        else:
            self.thumb_label.setText("Đang tải trang đầu…")
            self.thumb_label.setFixedSize(216, 76)
            self.thumb_label.set_clickable(True)

    @Slot(Path, int, QImage)
    def update_pdf_first_page(self, path: Path, total_pages: int, image: QImage) -> None:
        if not self.is_pdf or path != self.source_path:
            return
        self._total_pages = total_pages
        if not image.isNull():
            self._image = image
        self._apply_pdf_visuals()

    @Slot(int, int, int, QImage)
    def update_pdf_preview(
        self, token: int, page_index: int, total_pages: int, image: QImage
    ) -> None:
        del token, page_index
        self.update_pdf_first_page(self.source_path, total_pages, image)

    @Slot(int, str)
    def show_pdf_preview_error(self, token: int, message: str) -> None:
        del token
        self.thumb_label.setText("Không tạo được xem trước PDF")
        self.thumb_label.setToolTip(message)
        self.thumb_label.set_clickable(True)

    def _on_image_clicked(self) -> None:
        if not self._image.isNull():
            self.zoom_requested.emit(self._image, self.source_path.name)

    def _on_pdf_clicked(self) -> None:
        self.pdf_clicked.emit(self.source_path, self._total_pages, self._image)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if (
            self.is_pdf
            and event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.pos())
        ):
            self._on_pdf_clicked()
        super().mouseReleaseEvent(event)


@dataclass
class ChatAttachmentMessage:
    source_path: Path
    widget: UserAttachmentBubble
    filename: str
    order: int


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Tìm Sách · Trợ lý bìa sách")
        app_icon = _load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.resize(1180, 800)
        self.setMinimumSize(840, 600)
        self.selected_path: Path | None = None
        self._processing_path: Path | None = None
        self.thread: QThread | None = None
        self.worker: ProcessingWorker | None = None
        self._chat_pdf_threads: set[QThread] = set()
        self._chat_pdf_workers: list[PdfPreviewWorker] = []
        self.last_report = ""
        self.output_path = _app_data_dir() / "ket_qua.txt"
        self.history_path = _app_data_dir() / "lich_su.json"
        self.history_entries: list[dict[str, object]] = []
        self.chat_attachments: list[ChatAttachmentMessage] = []
        self._processing_message: QLabel | None = None
        self._chat_message_order = 0
        self._build_ui()
        self.guide_popup = GuidePopup(self)
        self.guide_popup.closed.connect(self._on_guide_popup_closed)
        self.zoom_overlay = ImageZoomOverlay(self)
        app_instance = QApplication.instance()
        if app_instance is not None:
            app_instance.installEventFilter(self)
            app_instance.aboutToQuit.connect(self.preview_panel.shutdown)
            app_instance.aboutToQuit.connect(self._shutdown_chat_pdf_previews)
        self._load_history()
        self._render_history()
        self._apply_style()
        self._show_welcome()

    def _build_ui(self) -> None:
        # [ĐÃ SỬA] Bố cục kiểu ChatGPT: thanh bên, lịch sử và khung hội thoại.
        root = QWidget()
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(258)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 20, 16, 18)
        side.setSpacing(14)

        brand_row = QWidget()
        brand_layout = QHBoxLayout(brand_row)
        brand_layout.setContentsMargins(2, 4, 2, 4)
        brand_layout.setSpacing(10)

        brand_pixmap = _load_brand_pixmap(40)
        if not brand_pixmap.isNull():
            brand_logo = QLabel()
            brand_logo.setObjectName("brandLogo")
            brand_logo.setFixedSize(40, 40)
            brand_logo.setPixmap(brand_pixmap)
            brand_layout.addWidget(brand_logo, alignment=Qt.AlignmentFlag.AlignVCenter)

        brand = QLabel("Tìm Sách")
        brand.setObjectName("brand")
        brand_layout.addWidget(brand, alignment=Qt.AlignmentFlag.AlignVCenter)
        brand_layout.addStretch(1)
        side.addWidget(brand_row)

        self.new_chat_button = QPushButton("＋  Cuộc trò chuyện mới")
        self.new_chat_button.setObjectName("newChat")
        self.new_chat_button.clicked.connect(self._reset_chat)
        side.addWidget(self.new_chat_button)

        self.guide_card = GuideCard()
        self.guide_card.clicked.connect(self._toggle_guide_popup)
        side.addWidget(self.guide_card)

        section = QLabel("LỊCH SỬ")
        section.setObjectName("sideSection")
        side.addWidget(section)

        self.history_search = QLineEdit()
        self.history_search.setObjectName("historySearch")
        self.history_search.setPlaceholderText("⌕  Tìm cuộc trò chuyện")
        self.history_search.textChanged.connect(self._render_history)
        side.addWidget(self.history_search)

        self.history_scroll = QScrollArea()
        self.history_scroll.setObjectName("historyScroll")
        self.history_scroll.setWidgetResizable(True)
        self.history_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.history_scroll.verticalScrollBar().setSingleStep(16)
        self.history_list = QWidget()
        self.history_list.setObjectName("historyList")
        self.history_layout = QVBoxLayout(self.history_list)
        self.history_layout.setContentsMargins(0, 0, 0, 0)
        self.history_layout.setSpacing(5)
        self.history_scroll.setWidget(self.history_list)
        side.addWidget(self.history_scroll, 1)

        tip = QLabel("Lịch sử được lưu trên máy này.")
        tip.setObjectName("sideCaption")
        tip.setWordWrap(True)
        side.addWidget(tip)
        formats = QLabel("Hỗ trợ JPG · PNG · WEBP · PDF")
        formats.setObjectName("sideCaption")
        formats.setWordWrap(True)
        side.addWidget(formats)
        root_layout.addWidget(sidebar)

        content = QWidget()
        content.setObjectName("content")
        column = QVBoxLayout(content)
        column.setContentsMargins(34, 24, 34, 22)
        column.setSpacing(14)

        topbar = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("Trợ lý tìm sách")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Tìm thông tin sách từ ảnh bìa hoặc PDF")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        topbar.addLayout(title_box)
        topbar.addStretch(1)
        self.save_button = QPushButton("↓  Xuất kết quả TXT")
        self.save_button.setObjectName("saveButton")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self._export_report)
        topbar.addWidget(self.save_button, alignment=Qt.AlignmentFlag.AlignVCenter)
        column.addLayout(topbar)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setObjectName("conversationScroll")
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll.verticalScrollBar().setSingleStep(16)
        self.scroll.horizontalScrollBar().setSingleStep(16)
        self.messages = QWidget()
        self.message_layout = QVBoxLayout(self.messages)
        self.message_layout.setContentsMargins(8, 10, 8, 18)
        self.message_layout.setSpacing(16)
        self.message_layout.addStretch(1)
        self.scroll.setWidget(self.messages)
        column.addWidget(self.scroll, 1)

        status_row = QHBoxLayout()
        self.book_animation = BookAnimationWidget()
        status_row.addWidget(self.book_animation)
        self.status = QLabel("Sẵn sàng nhận ảnh bìa hoặc PDF")
        self.status.setObjectName("status")
        status_row.addWidget(self.status, 1)
        column.addLayout(status_row)
        self._status_text = "Sẵn sàng nhận ảnh bìa hoặc PDF"
        self._status_dots = 0
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(420)
        self._status_timer.timeout.connect(self._animate_status_dots)

        composer = QFrame()
        composer.setObjectName("composer")
        composer_layout = QVBoxLayout(composer)
        composer_layout.setContentsMargins(16, 13, 16, 13)
        composer_layout.setSpacing(10)
        attach_row = QHBoxLayout()
        self.attach_button = QPushButton("＋  Thêm ảnh / PDF")
        self.attach_button.setObjectName("attachButton")
        self.attach_button.clicked.connect(self._choose_file)
        attach_row.addWidget(self.attach_button)
        self.file_label = QLabel("Hỗ trợ JPG · PNG · WEBP · PDF")
        self.file_label.setObjectName("fileLabel")
        attach_row.addWidget(self.file_label, 1)
        composer_layout.addLayout(attach_row)

        self.preview_panel = FilePreviewPanel()
        self.preview_panel.zoom_requested.connect(self._open_image_zoom)
        composer_layout.addWidget(self.preview_panel)

        send_row = QHBoxLayout()
        self.prompt_label = QLabel("Chọn ảnh bìa hoặc PDF để bắt đầu")
        self.prompt_label.setObjectName("promptLabel")
        self.prompt_label.setWordWrap(True)
        send_row.addWidget(self.prompt_label, 1)
        self.send_button = QPushButton("Phân tích  ↗")
        self.send_button.setObjectName("sendButton")
        self.send_button.setEnabled(False)
        self.send_button.clicked.connect(self._start_processing)
        send_row.addWidget(self.send_button)
        composer_layout.addLayout(send_row)
        column.addWidget(composer)
        root_layout.addWidget(content, 1)
        self.setCentralWidget(root)

    def _apply_style(self) -> None:
        # [ĐÃ SỬA] Giao diện xanh pastel và kiểu hiển thị các mục lịch sử.
        self.setStyleSheet(
            "QMainWindow { background: #f7fafc; }"
            "QWidget#content { background: #f7fafc; }"
            "QFrame#sidebar { background: #eaf3f8; border-right: 1px solid #d9e8ef; }"
            "QLabel#brand { color: #244b62; font-size: 19px; font-weight: 750; padding: 0; }"
            "QLabel#sideSection { color: #7893a2; font-size: 10px; font-weight: 700;"
            " letter-spacing: 1px; padding: 12px 3px 2px; }"
            "QLabel#tip { color: #55717f; background: #f4f9fc; border: 1px solid #dceaf1;"
            " border-radius: 12px; padding: 13px; font-size: 12px; }"
            "QLabel#sideCaption { color: #7893a2; font-size: 11px; padding: 4px; }"
            "QLineEdit#historySearch { color: #456579; background: #f8fbfd;"
            " border: 1px solid #d8e7ef; border-radius: 9px; padding: 9px 10px; font-size: 12px; }"
            "QLineEdit#historySearch:focus { border-color: #9dc6da; }"
            "QLineEdit#historySearch::placeholder { color: #91a4ae; }"
            "QScrollArea#historyScroll { background: transparent; border: 0; }"
            "QWidget#historyList { background: transparent; }"
            "QLabel#historyGroup { color: #8198a5; font-size: 10px; font-weight: 700;"
            " padding: 12px 8px 4px; }"
            "QLabel#historyItem { color: #496779; background: transparent; border-radius: 8px;"
            " padding: 9px 10px; font-size: 12px; }"
             "QPushButton#historyItem { color: #496779; background: transparent; border: 0;"
             " border-radius: 8px; padding: 9px 10px; text-align: left; font-size: 12px; }"
             "QPushButton#historyItem:hover { background: #dceef6; }"
            "QLabel#pageTitle { color: #263f50; font-size: 22px; font-weight: 700; }"
            "QLabel#subtitle, QLabel#status { color: #80919d; font-size: 12px; }"
            "QPushButton#newChat, QPushButton#saveButton { background: #ffffff; color: #456579;"
            " border: 1px solid #d8e7ef; border-radius: 10px; padding: 10px 12px; font-weight: 600; }"
            "QPushButton#newChat { text-align: left; }"
            "QPushButton#newChat:hover, QPushButton#saveButton:hover { background: #dceef7; border-color: #b8d8e8; }"
            "QPushButton#newChat:disabled { color: #aababb; }"
            "QFrame#guideCard { background: #ffffff; border: 1px solid #d8e7ef;"
            " border-radius: 12px; }"
            "QFrame#guideCard:hover { background: #dceef7; border-color: #9dc6da; }"
            "QFrame#guideCard[active='true'] { background: #dceef7; border-color: #83b9d2; }"
            "QLabel#guideCardIcon { background: #e4f1f7; color: #244b62;"
            " border-radius: 15px; font-size: 14px; font-weight: 800; }"
            "QLabel#guideCardTitle { color: #244b62; font-size: 12px; font-weight: 700; }"
            "QLabel#guideCardDesc { color: #6f8593; font-size: 11px; }"
            "QFrame#guidePopup { background: #ffffff; border: 1px solid #cfe1eb;"
            " border-radius: 16px; }"
            "QFrame#guidePopupHeader { background: #f2f8fb; border-bottom: 1px solid #e1edf3;"
            " border-top-left-radius: 16px; border-top-right-radius: 16px; }"
            "QLabel#guidePopupIcon { background: #dceef6; color: #244b62;"
            " border-radius: 13px; font-size: 13px; font-weight: 800; }"
            "QLabel#guidePopupTitle { color: #244b62; font-size: 15px; font-weight: 700; }"
            "QPushButton#guidePopupClose { background: transparent; color: #5b798b;"
            " border: 0; border-radius: 8px; font-size: 13px; font-weight: 700; }"
            "QPushButton#guidePopupClose:hover { background: #dceef6; color: #244b62; }"
            "QScrollArea#guidePopupScroll { background: transparent; border: 0; }"
            "QWidget#guidePopupBodyWrap { background: #ffffff; border-bottom-left-radius: 16px;"
            " border-bottom-right-radius: 16px; }"
            "QScrollArea#conversationScroll { background: transparent; }"
            "QWidget#conversationScroll QWidget { background: transparent; }"
            "QScrollBar:vertical { background: transparent; width: 8px; margin: 0; border: 0; }"
            "QScrollBar:horizontal { background: transparent; height: 8px; margin: 0; border: 0; }"
            "QScrollBar::handle:vertical, QScrollBar::handle:horizontal {"
            " background: #B8D2E3; border-radius: 4px; min-width: 28px; min-height: 28px;"
            " margin: 1px; }"
            "QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {"
            " background: #78AFCB; }"
            "QScrollBar::handle:vertical:pressed, QScrollBar::handle:horizontal:pressed {"
            " background: #5597BA; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,"
            " QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {"
            " width: 0; height: 0; border: 0; background: transparent; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical,"
            " QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {"
            " background: transparent; }"
            "QFrame#composer { background: white; border: 1px solid #d8e7ef;"
            " border-radius: 18px; }"
            "QFrame#previewPlaceholder { background: #f5f9fc; border: 1px dashed #cddfe9;"
            " border-radius: 12px; }"
            "QLabel#previewPlaceholderText { color: #8096a3; font-size: 12px; font-weight: 600; }"
            "QFrame#previewStage, QScrollArea#previewPdfScroll { background: #f4f8fb;"
            " border: 1px solid #dce8ee; border-radius: 12px; }"
            "QWidget#previewPdfStage { background: transparent; }"
            "QLabel#previewTypeBadge { background: #e4f1f7; color: #355b70;"
            " border-radius: 6px; padding: 2px 7px; font-size: 11px; font-weight: 700; }"
            "QLabel#previewFileName { color: #35566a; font-size: 12px; font-weight: 600; }"
            "QLabel#previewMetaHint { color: #7893a2; font-size: 11px; }"
            "QPushButton#pdfNavButton { background: #edf4f7; color: #35566a;"
            " border: 1px solid #d5e5ee; border-radius: 7px; font-size: 11px; font-weight: 700; }"
            "QPushButton#pdfNavButton:hover { background: #dceef7; border-color: #9dc6da; }"
            "QPushButton#pdfNavButton:disabled { background: #f5f8fa; color: #b5c6cf;"
            " border-color: #e4edf2; }"
            "QLabel#pdfPageInfo { color: #35566a; font-size: 12px; font-weight: 650;"
            " min-width: 78px; }"
            "QFrame#previewError { background: #fdf4f4; border: 1px solid #edd0d0;"
            " border-radius: 12px; }"
            "QLabel#previewErrorText { color: #9c4a4a; font-size: 12px; font-weight: 600; }"
            "QFrame#zoomOverlay { background: rgba(26, 48, 63, 145); }"
            "QFrame#zoomCard { background: #ffffff; border: 1px solid #cfe1eb;"
            " border-radius: 16px; }"
            "QLabel#zoomTitle { color: #244b62; font-size: 14px; font-weight: 700; }"
            "QPushButton#attachButton { background: #e8f3f8; color: #477894;"
            " border: 0; border-radius: 10px; padding: 9px 12px; font-weight: 650; }"
            "QPushButton#attachButton:hover { background: #d8eaf3; }"
            "QLabel#fileLabel, QLabel#promptLabel { color: #6f8593; font-size: 12px; }"
            "QPushButton#sendButton { background: #83b9d2; color: white;"
            " border: 0; border-radius: 10px; padding: 10px 17px; font-weight: 700; }"
            "QPushButton#sendButton:hover { background: #659fbd; }"
            "QPushButton#sendButton:disabled { background: #c5dce8; color: #f8ffff; }"
            "QLabel#bookAnimation { background: transparent; }"
            "QFrame#resultCard { background: white; border: 1px solid #dce8ee;"
            " border-radius: 14px; }"
            "QLabel#resultHeading { color: #31566a; font-size: 15px; font-weight: 700; }"
            "QLabel#assistantBubble { color: #4b6370; background: #edf4f7;"
            " border-radius: 12px; padding: 12px 15px; font-size: 13px; }"
            "QLabel#userBubble { color: #355b70; background: #dceef6;"
            " border-radius: 12px; padding: 11px 15px; font-size: 13px; }"
            "QFrame#userImageBubble, QFrame#userPdfBubble { background: #dceef6;"
            " border: 1px solid #c6e0ee; border-radius: 14px; }"
            "QFrame#userPdfBubble:hover { background: #d2e8f4; border-color: #9dc6da; }"
            "QLabel#userBubbleThumb { background: #eef6fa; border-radius: 8px;"
            " color: #5b798b; font-size: 11px; }"
            "QLabel#userBubbleFileName { color: #2b5166; font-size: 11px; font-weight: 600; }"
            "QLabel#userPdfBadge { background: #ffffff; color: #2d5870;"
            " border-radius: 6px; padding: 2px 6px; font-size: 10px; font-weight: 700; }"
            "QLabel#userPdfPages { color: #557a8f; font-size: 11px; }"
        )

    def _guide_popup_geometry(self) -> tuple[QPoint, int]:
        margin = 16
        card_top_left = self.guide_card.mapTo(self, QPoint(0, 0))
        x = min(
            card_top_left.x() + self.guide_card.width() + 14,
            max(margin, self.width() - self.guide_popup.width() - margin),
        )
        max_avail_height = max(260, self.height() - 2 * margin)
        popup_height = min(560, max_avail_height)
        y = max(margin, min(card_top_left.y(), self.height() - popup_height - margin))
        return QPoint(x, y), popup_height

    def _toggle_guide_popup(self) -> None:
        if self.guide_popup.isVisible():
            self.guide_popup.close_popup()
            return
        target_pos, popup_height = self._guide_popup_geometry()
        self.guide_card.set_active(True)
        self.guide_popup.open_at(target_pos, popup_height)

    @Slot()
    def _on_guide_popup_closed(self) -> None:
        self.guide_card.set_active(False)

    def _open_image_zoom(self, image: QImage, title: str) -> None:
        self.zoom_overlay.open_image(image, title)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if hasattr(self, "zoom_overlay") and self.zoom_overlay.isVisible():
            if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self.zoom_overlay.close_overlay()
                return True
        if self.guide_popup.isVisible():
            if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self.guide_popup.close_popup()
                return True
            if event.type() == QEvent.Type.MouseButtonPress:
                global_pos = event.globalPosition().toPoint()
                in_popup = self.guide_popup.rect().contains(
                    self.guide_popup.mapFromGlobal(global_pos)
                )
                in_card = self.guide_card.rect().contains(
                    self.guide_card.mapFromGlobal(global_pos)
                )
                if not in_popup and not in_card:
                    self.guide_popup.close_popup()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "guide_popup") and self.guide_popup.isVisible():
            target_pos, popup_height = self._guide_popup_geometry()
            self.guide_popup.setFixedHeight(popup_height)
            self.guide_popup.move(target_pos)
        if hasattr(self, "zoom_overlay") and self.zoom_overlay.isVisible():
            self.zoom_overlay.sync_geometry()

    def _insert_before_stretch(self, widget: QWidget) -> int:
        bar = self.scroll.verticalScrollBar()
        old_value = bar.value()
        follow_chat = bar.maximum() - old_value <= 48
        self._chat_message_order += 1
        widget.setProperty("chatMessageOrder", self._chat_message_order)
        self.message_layout.insertWidget(self.message_layout.count() - 1, widget)
        if follow_chat:
            def scroll_if_still_near_end() -> None:
                if bar.value() == old_value:
                    bar.setValue(bar.maximum())

            QTimer.singleShot(16, scroll_if_still_near_end)
        return self._chat_message_order

    def _load_history(self) -> None:
        """Load previous searches from the user's local app-data folder."""
        try:
            payload = json.loads(self.history_path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                self.history_entries = [item for item in payload if isinstance(item, dict)]
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            self.history_entries = []

    def _save_history(self) -> None:
        try:
            self.history_path.write_text(
                json.dumps(self.history_entries[:50], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            # Searching still works when the history file cannot be written.
            pass

    def _history_group(self, timestamp: str) -> str:
        try:
            created = datetime.fromisoformat(timestamp)
        except ValueError:
            return "Trước đó"
        today = datetime.now().date()
        if created.date() == today:
            return "Hôm nay"
        if created.date() == today - timedelta(days=1):
            return "Hôm qua"
        return "7 ngày qua" if (today - created.date()).days <= 7 else "Trước đó"

    def _clear_history_widgets(self) -> None:
        while self.history_layout.count():
            item = self.history_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()

    def _render_history(self, query_text: str = "") -> None:
        query = (query_text or self.history_search.text()).strip().casefold()
        self._clear_history_widgets()
        visible = [
            item for item in self.history_entries
            if not query or query in str(item.get("name", "")).casefold()
        ]
        current_group = None
        for item in visible:
            group = self._history_group(str(item.get("created_at", "")))
            if group != current_group:
                heading = QLabel(group)
                heading.setObjectName("historyGroup")
                self.history_layout.addWidget(heading)
                current_group = group
            button = QPushButton(str(item.get("name", "Tìm kiếm không tên")))
            button.setObjectName("historyItem")
            button.setFlat(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setToolTip("Bấm để chọn lại tệp này")
            button.clicked.connect(partial(self._open_history_button, item))
            self.history_layout.addWidget(button)
        if not visible:
            empty = QLabel("Chưa có lịch sử tìm kiếm")
            empty.setObjectName("sideCaption")
            empty.setWordWrap(True)
            self.history_layout.addWidget(empty)
        self.history_layout.addStretch(1)

    def _open_history(self, entry: dict[str, object]) -> None:
        path = Path(str(entry.get("path", "")))
        if path.is_file():
            self._set_file(path)
        else:
            QMessageBox.information(
                self,
                "Tệp không còn tồn tại",
                f"Không tìm thấy tệp lịch sử:\n{path}",
            )

    def _open_history_button(self, entry: dict[str, object], checked: bool = False) -> None:
        del checked
        self._open_history(entry)

    def _add_history(self, source: Path, result_count: int) -> None:
        self.history_entries = [
            item for item in self.history_entries if str(item.get("path", "")) != str(source)
        ]
        self.history_entries.insert(
            0,
            {
                "name": source.name,
                "path": str(source),
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "result_count": result_count,
            },
        )
        self._save_history()
        self._render_history()

    def _bubble(self, text: str, user: bool = False) -> QLabel:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        bubble = QLabel(text)
        bubble.setObjectName("userBubble" if user else "assistantBubble")
        bubble.setWordWrap(True)
        bubble.setMaximumWidth(700)
        bubble.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        if user:
            layout.addStretch(1)
            layout.addWidget(bubble)
        else:
            layout.addWidget(bubble)
            layout.addStretch(1)
        self._insert_before_stretch(row)
        return bubble

    def _user_attachment_bubble(self, source: Path) -> ChatAttachmentMessage:
        is_pdf = source.suffix.lower() == ".pdf"
        if is_pdf:
            total_pages, first_page = self.preview_panel.current_pdf_first_page(source)
            card = UserAttachmentBubble(
                source_path=source,
                is_pdf=True,
                image=first_page,
                total_pages=total_pages,
            )
            if first_page.isNull():
                self._start_chat_pdf_preview(card)
            card.pdf_clicked.connect(self._on_chat_pdf_clicked)
        else:
            image = self.preview_panel.current_image(source)
            if image.isNull() and source.is_file():
                reader = QImageReader(str(source))
                reader.setAutoTransform(True)
                image = reader.read()
            card = UserAttachmentBubble(
                source_path=source,
                is_pdf=False,
                image=image,
            )
            card.zoom_requested.connect(self._open_image_zoom)

        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch(1)
        layout.addWidget(card)
        order = self._insert_before_stretch(row)
        message = ChatAttachmentMessage(source, card, source.name, order)
        self.chat_attachments.append(message)
        return message

    def _start_chat_pdf_preview(self, card: UserAttachmentBubble) -> None:
        thread = QThread(self)
        worker = PdfPreviewWorker(0, card.source_path, 0)
        worker.moveToThread(thread)
        self._chat_pdf_threads.add(thread)
        self._chat_pdf_workers.append(worker)
        thread.started.connect(worker.run)
        worker.ready.connect(card.update_pdf_preview)
        worker.failed.connect(card.show_pdf_preview_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(partial(self._cleanup_chat_pdf_preview, thread, worker))
        thread.finished.connect(thread.deleteLater)
        thread.start()

    def _cleanup_chat_pdf_preview(
        self, thread: QThread, worker: PdfPreviewWorker
    ) -> None:
        self._chat_pdf_threads.discard(thread)
        if worker in self._chat_pdf_workers:
            self._chat_pdf_workers.remove(worker)

    def _shutdown_chat_pdf_previews(self) -> None:
        for thread in list(self._chat_pdf_threads):
            thread.quit()
            thread.wait(1500)

    @Slot(Path, int, QImage)
    def _on_chat_pdf_clicked(
        self, path: Path, total_pages: int, first_page: QImage
    ) -> None:
        is_busy = self.thread is not None and self.thread.isRunning()
        if path.is_file() and self.selected_path != path and not is_busy:
            self._set_file(path)
        if not first_page.isNull():
            label = (
                f"{path.name} · Trang 1/{total_pages}"
                if total_pages > 0
                else path.name
            )
            self._open_image_zoom(first_page, label)
        elif path.is_file():
            self.preview_panel.load_file(path)

    def _show_welcome(self) -> None:
        welcome = QLabel("Hôm nay thật tuyệt để đọc sách")
        welcome.setObjectName("assistantBubble")
        welcome.setAlignment(Qt.AlignmentFlag.AlignCenter)
        welcome.setWordWrap(True)
        welcome.setMinimumHeight(64)
        welcome.setMaximumWidth(700)
        welcome.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        self._insert_before_stretch(welcome)
        self.message_layout.setAlignment(welcome, Qt.AlignmentFlag.AlignHCenter)
        effect = QGraphicsOpacityEffect(welcome)
        welcome.setGraphicsEffect(effect)
        animation = QPropertyAnimation(effect, b"opacity", welcome)
        animation.setDuration(650)
        animation.setStartValue(0.0)
        animation.setEndValue(1.0)
        animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        animation.start()
        self._welcome_animation = animation

    def _choose_file(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh bìa hoặc PDF",
            str(Path.home()),
            "Ảnh và PDF (*.jpg *.jpeg *.png *.webp *.pdf)",
        )
        if file_name:
            self._set_file(Path(file_name))

    def _set_file(self, path: Path) -> None:
        suffix = path.suffix.lower()
        if suffix != ".pdf" and suffix not in SUPPORTED_IMAGE_SUFFIXES:
            self.preview_panel.show_error(
                "Định dạng không hợp lệ. Hãy chọn ảnh JPG, JPEG, PNG, WEBP hoặc PDF."
            )
            QMessageBox.warning(self, "Định dạng chưa hỗ trợ", "Hãy chọn ảnh JPG, PNG, WEBP hoặc PDF.")
            return
        self.selected_path = path
        self.file_label.setText(f"Đã chọn: {path.name}")
        self.file_label.setToolTip(str(path))
        self.preview_panel.load_file(path)
        self.send_button.setEnabled(self.thread is None)
        self.prompt_label.setText("Tệp đã sẵn sàng. Nhấn Phân tích để bắt đầu.")

    def _reset_composer(self) -> None:
        self.preview_panel.clear()
        self.selected_path = None
        self.file_label.setText("Hỗ trợ JPG · PNG · WEBP · PDF")
        self.file_label.setToolTip("")
        self.prompt_label.setText("Chọn ảnh bìa hoặc PDF để bắt đầu")
        self.send_button.setEnabled(False)

    def _start_processing(self) -> None:
        if self.thread is not None:
            return
        if not self.selected_path or not self.selected_path.is_file():
            QMessageBox.information(self, "Chưa có tệp", "Hãy chọn ảnh bìa hoặc PDF trước.")
            return
        source = self.selected_path
        self._user_attachment_bubble(source)
        self._processing_path = source
        self._reset_composer()
        self._processing_message = self._bubble(
            "Đang phân tích tài liệu"
        )
        self._set_busy(True)
        self._status_text = "Đang phân tích tài liệu"
        self._status_dots = 0
        self.status.setText(self._status_text)
        self._status_timer.start()
        self.book_animation.set_running(True)

        self.thread = QThread(self)
        self.worker = ProcessingWorker(source, self.output_path)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._on_progress)
        self.worker.succeeded.connect(self._on_success)
        self.worker.failed.connect(self._on_failure)
        self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.thread.finished.connect(self._on_thread_finished)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    @Slot(int, int, str)
    def _on_progress(self, current: int, total: int, message: str) -> None:
        del message  # The callback identifies the combined OCR and search stage.
        self._status_text = f"Đang nhận dạng và tìm kiếm thông tin sách · {current}/{max(total, 1)}"
        self.status.setText(self._status_text)
        if self._processing_message is not None:
            self._processing_message.setText(self._status_text)

    @Slot()
    def _animate_status_dots(self) -> None:
        self._status_dots = (self._status_dots + 1) % 4
        suffix = "." * self._status_dots
        self.status.setText(f"{self._status_text}{suffix}")

    @Slot(object, str)
    def _on_success(self, results: list[CoverResult], report: str) -> None:
        self.last_report = report
        if self._processing_path is not None:
            self._add_history(self._processing_path, len(results))
        self.save_button.setEnabled(True)
        self._processing_message = None
        links_found = sum(bool(item.link) for item in results)
        self._bubble(
            f"Đã xử lý xong {len(results)} bìa. Tìm được link phù hợp cho "
            f"{links_found}/{len(results)} bìa. Bạn có thể bấm vào link để mở."
        )
        for item in results:
            self._insert_before_stretch(ResultCard(item))
        self._status_text = f"Hoàn tất · {len(results)} bìa · Kết quả lưu tại {self.output_path}"
        self.status.setText(self._status_text)

    @Slot(str)
    def _on_failure(self, message: str) -> None:
        self._status_text = "Không xử lý được tệp"
        self.status.setText(self._status_text)
        self._processing_message = None
        self._bubble(f"Mình chưa xử lý được tệp này: {message}")

    @Slot()
    def _on_thread_finished(self) -> None:
        self._status_timer.stop()
        self.book_animation.set_running(False)
        self._set_busy(False)
        self.worker = None
        self.thread = None
        self._processing_path = None

    def _set_busy(self, busy: bool) -> None:
        self.attach_button.setEnabled(True)
        self.send_button.setEnabled(not busy and self.selected_path is not None)
        self.new_chat_button.setEnabled(not busy)

    def _export_report(self) -> None:
        if not self.last_report:
            return
        target, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu kết quả tìm sách",
            str(Path.home() / "ket_qua.txt"),
            "Tệp văn bản (*.txt)",
        )
        if target:
            destination = Path(target)
            if destination.suffix.lower() != ".txt":
                destination = destination.with_suffix(".txt")
            shutil.copyfile(self.output_path, destination)
            self.status.setText(f"Đã lưu kết quả: {destination}")

    def _reset_chat(self) -> None:
        while self.message_layout.count() > 1:
            item = self.message_layout.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        self.chat_attachments.clear()
        self._processing_message = None
        self._chat_message_order = 0
        self.last_report = ""
        self._reset_composer()
        self.zoom_overlay.close_overlay()
        self.save_button.setEnabled(False)
        self.status.setText("Sẵn sàng nhận ảnh bìa hoặc PDF")
        self._show_welcome()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.preview_panel.shutdown()
        self._shutdown_chat_pdf_previews()
        super().closeEvent(event)
        

   


def main() -> int:
    configure_logging()
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app_icon = _load_app_icon()
    if not app_icon.isNull():
        app.setWindowIcon(app_icon)
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
