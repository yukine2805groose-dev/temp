"""Desktop chat-style interface for the book-cover search pipeline."""

from __future__ import annotations

import html
import json
import logging
import multiprocessing
import shutil
import sys
from functools import partial
from datetime import datetime, timedelta
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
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
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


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


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Tìm Sách · Trợ lý bìa sách")
        self.resize(1180, 800)
        self.setMinimumSize(840, 600)
        self.selected_path: Path | None = None
        self.thread: QThread | None = None
        self.worker: ProcessingWorker | None = None
        self.last_report = ""
        self.output_path = _app_data_dir() / "ket_qua.txt"
        self.history_path = _app_data_dir() / "lich_su.json"
        self.history_entries: list[dict[str, object]] = []
        self._build_ui()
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

        brand = QLabel("📚  Tìm Sách")
        brand.setObjectName("brand")
        side.addWidget(brand)

        self.new_chat_button = QPushButton("＋  Cuộc trò chuyện mới")
        self.new_chat_button.setObjectName("newChat")
        self.new_chat_button.clicked.connect(self._reset_chat)
        side.addWidget(self.new_chat_button)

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
        self.messages = QWidget()
        self.message_layout = QVBoxLayout(self.messages)
        self.message_layout.setContentsMargins(8, 10, 8, 18)
        self.message_layout.setSpacing(16)
        self.message_layout.addStretch(1)
        self.scroll.setWidget(self.messages)
        column.addWidget(self.scroll, 1)

        self.progress = QProgressBar()
        self.progress.setObjectName("progress")
        self.progress.setTextVisible(False)
        self.progress.hide()
        column.addWidget(self.progress)
        self.status = QLabel("Sẵn sàng nhận ảnh bìa hoặc PDF")
        self.status.setObjectName("status")
        column.addWidget(self.status)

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
        self.file_label = QLabel("Chưa chọn tệp")
        self.file_label.setObjectName("fileLabel")
        attach_row.addWidget(self.file_label, 1)
        composer_layout.addLayout(attach_row)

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
            "QLabel#brand { color: #244b62; font-size: 19px; font-weight: 750; padding: 4px 2px; }"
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
            "QScrollArea#conversationScroll { background: transparent; }"
            "QWidget#conversationScroll QWidget { background: transparent; }"
            "QFrame#composer { background: white; border: 1px solid #d8e7ef;"
            " border-radius: 18px; }"
            "QPushButton#attachButton { background: #e8f3f8; color: #477894;"
            " border: 0; border-radius: 10px; padding: 9px 12px; font-weight: 650; }"
            "QPushButton#attachButton:hover { background: #d8eaf3; }"
            "QLabel#fileLabel, QLabel#promptLabel { color: #6f8593; font-size: 12px; }"
            "QPushButton#sendButton { background: #83b9d2; color: white;"
            " border: 0; border-radius: 10px; padding: 10px 17px; font-weight: 700; }"
            "QPushButton#sendButton:hover { background: #659fbd; }"
            "QPushButton#sendButton:disabled { background: #c5dce8; color: #f8ffff; }"
            "QProgressBar#progress { height: 7px; border: 0; border-radius: 3px;"
            " background: #e3edf2; }"
            "QProgressBar#progress::chunk { background: #83b9d2; border-radius: 3px; }"
            "QFrame#resultCard { background: white; border: 1px solid #dce8ee;"
            " border-radius: 14px; }"
            "QLabel#resultHeading { color: #31566a; font-size: 15px; font-weight: 700; }"
            "QLabel#assistantBubble { color: #4b6370; background: #edf4f7;"
            " border-radius: 12px; padding: 12px 15px; font-size: 13px; }"
            "QLabel#userBubble { color: #355b70; background: #dceef6;"
            " border-radius: 12px; padding: 11px 15px; font-size: 13px; }"
        )

    def _insert_before_stretch(self, widget: QWidget) -> None:
        self.message_layout.insertWidget(self.message_layout.count() - 1, widget)
        self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum())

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

    def _bubble(self, text: str, user: bool = False) -> None:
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

    def _show_welcome(self) -> None:
        self._bubble(
            "Bắt đầu thật đơn giản: chọn ảnh bìa hoặc PDF, rồi nhấn “Phân tích”. "
            "Mình sẽ nhận dạng chữ và tìm thông tin cuốn sách cho bạn."
        )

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
            QMessageBox.warning(self, "Định dạng chưa hỗ trợ", "Hãy chọn ảnh JPG, PNG, WEBP hoặc PDF.")
            return
        self.selected_path = path
        self.file_label.setText(f"📎  {path.name}")
        self.file_label.setToolTip(str(path))
        self.send_button.setEnabled(True)
        self.prompt_label.setText("Tệp đã sẵn sàng. Nhấn Phân tích để bắt đầu.")

    def _start_processing(self) -> None:
        if not self.selected_path or not self.selected_path.is_file():
            QMessageBox.information(self, "Chưa có tệp", "Hãy chọn ảnh bìa hoặc PDF trước.")
            return
        source = self.selected_path
        self._bubble(f"Đã gửi tệp: {source.name}", user=True)
        self._bubble("Mình đang đọc nội dung và tìm các trang sách phù hợp. Quá trình có thể mất vài phút.")
        self._set_busy(True)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.status.setText("Đang khởi tạo OCR và mô hình từ khóa…")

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
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(current)
        self.status.setText(message)

    @Slot(object, str)
    def _on_success(self, results: list[CoverResult], report: str) -> None:
        self.last_report = report
        if self.selected_path is not None:
            self._add_history(self.selected_path, len(results))
        self.save_button.setEnabled(True)
        links_found = sum(bool(item.link) for item in results)
        self._bubble(
            f"Đã xử lý xong {len(results)} bìa. Tìm được link phù hợp cho "
            f"{links_found}/{len(results)} bìa. Bạn có thể bấm vào link để mở."
        )
        for item in results:
            self._insert_before_stretch(ResultCard(item))
        self.status.setText(f"Hoàn tất · {len(results)} bìa · Kết quả lưu tại {self.output_path}")

    @Slot(str)
    def _on_failure(self, message: str) -> None:
        self.status.setText("Không xử lý được tệp")
        self._bubble(f"Mình chưa xử lý được tệp này: {message}")

    @Slot()
    def _on_thread_finished(self) -> None:
        self.progress.hide()
        self._set_busy(False)
        self.worker = None
        self.thread = None

    def _set_busy(self, busy: bool) -> None:
        self.attach_button.setEnabled(not busy)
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
        self.selected_path = None
        self.last_report = ""
        self.file_label.setText("Chưa chọn tệp")
        self.prompt_label.setText("Chọn ảnh bìa hoặc PDF để bắt đầu")
        self.send_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.status.setText("Sẵn sàng nhận ảnh bìa hoặc PDF")
        self._show_welcome()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.thread and self.thread.isRunning():
            QMessageBox.information(
                self,
                "Đang xử lý",
                "Vui lòng chờ quá trình xử lý kết thúc rồi đóng ứng dụng.",
            )
            event.ignore()
            return
        event.accept()


def main() -> int:
    configure_logging()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
