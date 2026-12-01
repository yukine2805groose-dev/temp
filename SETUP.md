# Cài đặt và chạy ứng dụng Windows

## Chạy từ mã nguồn

Yêu cầu Windows 64-bit và Python 3.10 64-bit. Trong PowerShell, vào `C:\duan\d-n-ocr` rồi chạy:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Bạn cũng có thể nhấp đúp `ChayUngDung.bat` sau khi cài thư viện. Nếu máy không nhận lệnh `py -3.10`, cần cài Python 3.10 64-bit và bật Python Launcher.

## Cài bản Setup.exe

Trên máy phát triển, cài Inno Setup 6, sau đó:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.
build_windows.bat
```

Bản chạy dạng thư mục được tạo tại `dist\TimSach`; bộ cài được tạo tại `installer\TimSach-Setup.exe` nếu Inno Setup được phát hiện. Hãy mở thử Setup trên máy Windows sạch để xác nhận các thư viện native Paddle/PyTorch được đóng gói đầy đủ.

## Sử dụng

Chọn một ảnh bìa hoặc một PDF rồi nhấn **Phân tích**. Với PDF, mỗi trang hiện được chia theo lưới 3 cột × 2 hàng. Kết quả gồm OCR, từ khóa, link phù hợp nhất và tối đa 5 ứng viên Bing. Nhấn **Xuất kết quả TXT** để lưu báo cáo.

Bản kết quả gần nhất được lưu trong `%LOCALAPPDATA%\TimSach\ket_qua.txt`. Lần chạy đầu có thể cần Internet để tải mô hình OCR/KeyBERT; việc tìm kiếm link cũng cần Internet.
