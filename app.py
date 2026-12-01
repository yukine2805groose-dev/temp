"""Desktop chat-style interface for the book-cover search pipeline."""

from __future__ import annotations

import html
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from manguon import CoverResult, format_results, process_image, process_pdf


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
                title = html.escape(candidate.get("title") or candidate.get("href") or "Kết quả")
                href = html.escape(candidate.get("href", ""), quote=True)
                description = html.escape(candidate.get("body", ""))
                if href:
                    body.append(f"<li><a href='{href}'>{title}</a>")
                else:
                    body.append(f"<li>{title}")
                if description:
                    body.append(f"<div class='muted'>{description}</div>")
                body.append("</li>")
            body.append("</ol>")
        elif not item.link:
            body.append("<div class='muted'>Bing không trả về link ứng viên.</div>")

        details = QLabel("".join(body))
        details.setObjectName("resultBody")
        details.setWordWrap(True)
        details.setTextFormat(Qt.TextFormat.RichText)
        details.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
        details.setOpenExternalLinks(True)
        details.setStyleSheet(
            "QLabel#resultBody { color: #365860; font-size: 13px; }"
            "QLabel#resultBody a { color: #438e95; text-decoration: none; }"
            "QLabel#resultBody .section { color: #789397; font-size: 10px;"
            " font-weight: 700; letter-spacing: 1px; margin-top: 8px; }"
            "QLabel#resultBody .muted { color: #819699; }"
            "QLabel#resultBody .ocr { background: #f1f8f7; padding: 9px;"
            " border-radius: 8px; }"
            "QLabel#resultBody .chip { background: #e5f3f2; color: #438087;"
            " padding: 4px 8px; border-radius: 9px; }"
            "QLabel#resultBody .links { margin-top: 5px; }"
        )
        layout.addWidget(details)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Tìm Sách · Trợ lý bìa sách")
        self.resize(1040, 760)
        self.setMinimumSize(700, 560)
        self.selected_path: Path | None = None
        self.thread: QThread | None = None
        self.worker: ProcessingWorker | None = None
        self.last_report = ""
        self.output_path = _app_data_dir() / "ket_qua.txt"
        self._build_ui()
        self._apply_style()
        self._show_welcome()

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)

        content = QWidget()
        content.setObjectName("content")
        column = QVBoxLayout(content)
        column.setContentsMargins(30, 24, 30, 22)
        column.setSpacing(12)

        topbar = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("📚  Tìm Sách")
        title.setObjectName("pageTitle")
        subtitle = QLabel("Tìm thông tin sách từ ảnh bìa hoặc PDF")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        topbar.addLayout(title_box)
        topbar.addStretch(1)
        self.new_chat_button = QPushButton("Làm mới")
        self.new_chat_button.setObjectName("newChat")
        self.new_chat_button.clicked.connect(self._reset_chat)
        topbar.addWidget(self.new_chat_button)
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
        self.setStyleSheet(
            "QMainWindow { background: #f2f8f8; }"
            "QWidget#content { background: #f2f8f8; }"
            "QLabel#pageTitle { color: #244b53; font-size: 24px; font-weight: 750; }"
            "QLabel#subtitle, QLabel#status { color: #789096; font-size: 12px; }"
            "QPushButton#newChat, QPushButton#saveButton { background: #ffffff; color: #42636a;"
            " border: 1px solid #dce9e9; border-radius: 10px; padding: 9px 13px; font-weight: 600; }"
            "QPushButton#newChat:hover, QPushButton#saveButton:hover { background: #e8f5f4; border-color: #afd6d4; }"
            "QPushButton#newChat:disabled { color: #aababb; }"
            "QScrollArea#conversationScroll { background: transparent; }"
            "QWidget#conversationScroll QWidget { background: transparent; }"
            "QFrame#composer { background: white; border: 1px solid #dcebea;"
            " border-radius: 16px; }"
            "QPushButton#attachButton { background: #e4f3f2; color: #397277;"
            " border: 0; border-radius: 10px; padding: 9px 12px; font-weight: 650; }"
            "QPushButton#attachButton:hover { background: #d4ebea; }"
            "QLabel#fileLabel, QLabel#promptLabel { color: #678187; font-size: 12px; }"
            "QPushButton#sendButton { background: #79b9bc; color: white;"
            " border: 0; border-radius: 10px; padding: 10px 17px; font-weight: 700; }"
            "QPushButton#sendButton:hover { background: #5b9fa4; }"
            "QPushButton#sendButton:disabled { background: #c4dedd; color: #f8ffff; }"
            "QProgressBar#progress { height: 7px; border: 0; border-radius: 3px;"
            " background: #dfebeb; }"
            "QProgressBar#progress::chunk { background: #78babc; border-radius: 3px; }"
            "QFrame#resultCard { background: white; border: 1px solid #dcebea;"
            " border-radius: 14px; }"
            "QLabel#resultHeading { color: #315960; font-size: 15px; font-weight: 700; }"
            "QLabel#assistantBubble { color: #49666d; background: #e5f1f0;"
            " border-radius: 12px; padding: 12px 15px; font-size: 13px; }"
            "QLabel#userBubble { color: #315960; background: #d8eeee;"
            " border-radius: 12px; padding: 11px 15px; font-size: 13px; }"
        )

    def _insert_before_stretch(self, widget: QWidget) -> None:
        self.message_layout.insertWidget(self.message_layout.count() - 1, widget)
        self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum())

    def _bubble(self, text: str, user: bool = False) -> None:
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        bubble = QLabel(text)
        bubble.setObjectName("userBubble" if user else "assistantBubble")
        bubble.setWordWrap(True)
        bubble.setMaximumWidth(560)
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
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
