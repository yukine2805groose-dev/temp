# Module và tệp quan trọng

| Tệp | Vai trò |
|---|---|
| `app.py` | Giao diện desktop PySide6 dạng chat; chọn ảnh/PDF, xử lý nền, xem OCR/từ khóa/link và xuất TXT. |
| `manguon.py` | Pipeline ảnh/PDF, OCR, KeyBERT, tìm Bing, định dạng kết quả và CLI. Phần này được giao diện mới tái sử dụng. |
| `requirements.txt` | Thư viện chạy ứng dụng, bao gồm PySide6 và pipeline ML. |
| `requirements-build.txt` | Runtime dependencies cùng PyInstaller để đóng gói Windows. |
| `ChayUngDung.bat` | Khởi chạy app desktop từ `.venv` mà không mở cửa sổ console. |
| `build_windows.bat` | Tạo app folder bằng PyInstaller, sau đó gọi Inno Setup nếu có. |
| `installer.iss` | Cấu hình `TimSach-Setup.exe`, đường dẫn cài theo user và shortcut. |
| `README.md`, `SETUP.md` | Hướng dẫn chức năng, cài đặt, chạy và đóng gói. |

## Pipeline chính (`manguon.py`)

- `_prepare_page`, `_prepare_uploaded_image`: render/chuẩn hóa ảnh.
- `_split_page_covers`: chia PDF theo 3 cột × 2 hàng cố định.
- `_make_ocr`, `_ocr_page`: PaddleOCR và thử góc xoay.
- `_extract_keywords`: KeyBERT với mô hình đa ngôn ngữ.
- `_search_best_link`: truy vấn Bing, parse tối đa 5 kết quả và xếp hạng.
- `process_pdf`, `process_image`: điều phối pipeline và ghi báo cáo.
- `format_results`, `main`: định dạng TXT và hỗ trợ chạy terminal.

## Giao diện (`app.py`)

- `ProcessingWorker`: thực hiện pipeline trong `QThread` và phát tín hiệu tiến độ/kết quả/lỗi.
- `ResultCard`: trình bày từng bìa, OCR, từ khóa và link có thể bấm mở.
- `MainWindow`: dựng bố cục chat, hộp chọn tệp, trạng thái xử lý và xuất báo cáo.
- `main`: khởi tạo QApplication và cửa sổ chính.

Đầu vào UI hiện giữ nguyên pipeline: một ảnh riêng hoặc một PDF mỗi lượt; PDF dùng lưới 3×2 mỗi trang.
