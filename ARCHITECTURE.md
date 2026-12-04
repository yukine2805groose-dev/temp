# Kiến trúc hệ thống

## Tổng quan

Ứng dụng chạy cục bộ trên Windows. `app.py` là giao diện desktop PySide6; `manguon.py` là pipeline xử lý nghiệp vụ. Không có backend HTTP riêng hay database.

```text
Người dùng
   │ chọn ảnh/PDF, yêu cầu phân tích
   ▼
app.py · PySide6 chat UI
   │ worker thread gọi process_image / process_pdf
   ▼
manguon.py
   ├─ PyMuPDF / Pillow / NumPy: đọc và chuẩn bị đầu vào
   ├─ PaddleOCR: nhận dạng chữ
   ├─ KeyBERT + sentence-transformers: trích từ khóa
   ├─ requests + BeautifulSoup → Bing Search HTML
   └─ ghi ket_qua.txt và trả danh sách CoverResult
   ▼
UI hiển thị OCR, từ khóa, link; người dùng xuất TXT
```

## Quan hệ module

- `app.py` import `CoverResult`, `format_results`, `process_image`, `process_pdf` từ `manguon.py`. Công việc OCR/search chạy trong `QThread` để UI tiếp tục phản hồi.
- `manguon.py` định nghĩa dữ liệu kết quả, tiền xử lý, OCR, trích từ khóa, tìm kiếm Bing, định dạng đầu ra và CLI.
- `requirements.txt` là dependency runtime; `requirements-build.txt` thêm PyInstaller.
- `build_windows.bat` tạo bản PyInstaller và gọi Inno Setup nếu được cài. `installer.iss` định nghĩa Setup, shortcut và thư mục cài theo user.
- `ChayUngDung.bat` khởi chạy giao diện desktop từ môi trường ảo.

## Luồng dữ liệu

1. Người dùng chọn một ảnh hoặc PDF qua hộp thoại file trong `app.py`.
2. UI gửi đường dẫn cho worker; worker đọc bytes và gọi hàm tương ứng trong `manguon.py`.
3. Ảnh được chỉnh tương phản/làm nét; PDF được render rồi chia mỗi trang thành lưới cố định 3×2.
4. PaddleOCR đọc chữ. Nếu lượt đầu nhận ít hơn 24 ký tự không tính khoảng trắng, thử xoay ảnh 90° và 270°.
5. KeyBERT trích tối đa 8 từ/cụm từ. Từ khóa tạo truy vấn Bing; tối đa 5 ứng viên được lấy và xếp hạng theo mức trùng khớp.
6. Pipeline ghi báo cáo UTF-8 vào `%LOCALAPPDATA%\TimSach\ket_qua.txt` và trả `CoverResult`. UI hiển thị từng bìa; nút Xuất TXT cho phép chọn nơi lưu bản sao.

## API, database và dịch vụ ngoài

- API nội bộ là lời gọi hàm Python giữa UI và module pipeline; không có web API.
- Không có database; trạng thái hội thoại chỉ nằm trong phiên chạy UI, báo cáo gần nhất lưu thành TXT.
- Tìm kiếm dùng HTTP GET trực tiếp đến Bing rồi parse HTML (`manguon.py`); đây không phải Bing Search API chính thức.
- Thư viện tải model học sâu vào cache máy người dùng khi chạy lần đầu; lần đầu cần Internet.

## Giới hạn

PDF hiện cần mỗi trang đúng lưới 3×2. UI giữ nguyên khả năng đầu vào của pipeline: một ảnh hoặc một PDF mỗi lượt. PyInstaller cần được xác minh trên Windows vì Paddle/PyTorch chứa native binaries lớn; bộ cài hiện cấu hình theo kiểu onedir.
