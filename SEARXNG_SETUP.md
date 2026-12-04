# Cấu hình tìm kiếm SearXNG

Ứng dụng tìm kiếm qua SearXNG và DuckDuckGo. SearXNG là tùy chọn; khi chưa cấu hình, ứng dụng ghi rõ trạng thái và tiếp tục với DuckDuckGo.

## Chạy SearXNG

Đảm bảo instance SearXNG đang chạy và truy cập được từ máy chạy ứng dụng. Endpoint phải bật định dạng JSON, ví dụ trong `settings.yml`:

```yaml
search:
  formats:
    - html
    - json
```

Đặt biến môi trường trước khi chạy:

```powershell
$env:SEARXNG_URL = "http://127.0.0.1:8080"
.\.venv\Scripts\python.exe app.py
```

Có thể dùng `SEARXNG_BASE_URL` thay cho `SEARXNG_URL`. Các biến môi trường được ưu tiên hơn cấu hình đã lưu. URL có thể kết thúc bằng `/search`; ứng dụng chuẩn hóa URL gốc trước khi gửi yêu cầu.

Để lưu cấu hình cục bộ từ Python:

```powershell
.\.venv\Scripts\python.exe -c "import manguon; manguon.configure_searxng('http://127.0.0.1:8080')"
```

Cấu hình được lưu tại `%LOCALAPPDATA%\TimSachTuAnhBia\searxng_config.json` (hoặc `~\.tim_sach_tu_anh_bia\searxng_config.json` nếu `LOCALAPPDATA` chưa được đặt). Không chia sẻ file cấu hình nếu URL instance là thông tin nội bộ.

Mỗi nguồn tra cache SQLite trước khi gọi mạng. Nếu truy vấn phức tạp không có URL hợp lệ, ứng dụng thử lại một lần với truy vấn đã bỏ dấu ngoặc kép, ngoặc tròn và toán tử Boolean. Khi SearXNG không được cấu hình hoặc gặp lỗi, DuckDuckGo vẫn được thử; trạng thái và số URL đóng góp từ mỗi nguồn được ghi trong `manguon.log`.
