# Tổng quan dự án

## Mục đích

`d-n-ocr` là ứng dụng desktop Windows tìm sách từ ảnh bìa. Người dùng chọn ảnh hoặc PDF trong giao diện chat; ứng dụng nhận dạng chữ, trích từ khóa, tìm kiếm web và hiển thị kết quả.

## Giao diện và pipeline

- `app.py` dùng PySide6 để tạo cửa sổ desktop dạng chat, chọn tệp, hiển thị tiến độ/kết quả và xuất TXT.
- `manguon.py` giữ pipeline OCR, KeyBERT, Bing và các hàm xử lý ảnh/PDF. Giao diện desktop gọi `process_image` hoặc `process_pdf`.
- `requirements.txt` chứa runtime dependencies. `requirements-build.txt`, `build_windows.bat` và `installer.iss` phục vụ đóng gói.

## Chức năng được giữ nguyên

- Mỗi lượt chọn một ảnh JPG/JPEG, PNG, WEBP hoặc một PDF.
- Ảnh riêng được xử lý như một bìa.
- PDF được chia cố định thành 6 ô mỗi trang theo lưới 3 cột × 2 hàng.
- Kết quả gồm văn bản OCR, từ khóa, link được chọn nếu đủ tin cậy và tối đa 5 kết quả Bing.

## Nền tảng

Python 3.10 64-bit trên Windows; PySide6; PyMuPDF, Pillow, NumPy; PaddleOCR/PaddlePaddle; KeyBERT/sentence-transformers; requests/BeautifulSoup. Xem `requirements.txt`.

## Trạng thái kiểm tra

Repo có remote GitHub `https://github.com/yukine2805groose-dev/d-n-ocr`. Trước khi đổi giao diện, môi trường khảo sát không có lệnh `py`, không truy cập được `python.exe` và không có `.venv`; do đó chưa chạy được app cũ. Sau khi chuyển sang PySide6, cần cài runtime dependencies rồi kiểm tra khởi chạy và đóng gói trên Windows. Các kiểm tra này chưa được thực hiện trong lần sửa giao diện này.
