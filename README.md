# Tìm sách từ ảnh bìa

Ứng dụng nhận ảnh bìa riêng (JPG/JPEG, PNG, WEBP) hoặc PDF. File `anh.pdf` có 5 trang, mỗi trang chứa 6 bìa theo lưới 3 cột × 2 hàng; ứng dụng nhận lưới có dấu phân cách rõ (tối đa 6 ô, kể cả nhiều bìa xếp trong một hàng hoặc một cột) và xử lý từng ô riêng. Nếu không nhận diện được lưới chắc chắn, ứng dụng giữ nguyên trang để tránh tách nhầm bìa:

1. Render từng trang PDF thành ảnh rõ hơn, dò dấu phân cách lưới, cắt từng ô với phần đệm nhỏ rồi tự trim viền trắng ngoài mỗi ô.
2. Dùng PaddleOCR nhận dạng chữ tiếng Việt và tiếng Anh; chỉ thử tối đa hai biến thể xoay khi OCR nhận được quá ít chữ.
3. Giữ confidence và bounding box của OCR để ước tính tên sách/tác giả theo cỡ chữ; dùng KeyBERT làm phương án dự phòng.
4. Xếp hạng kết quả bằng so khớp fuzzy, cosine similarity và ưu tiên domain bán sách uy tín.
5. Tìm bằng SearXNG và DuckDuckGo; SearXNG có thể cấu hình qua biến môi trường hoặc file cục bộ, còn DuckDuckGo vẫn chạy nếu SearXNG chưa được cấu hình. Query DuckDuckGo dùng vùng `vn-vi`; các query được làm sạch và tách theo ebook, bán sách, và review/cảm nhận. Kết quả rỗng không bị tính là lỗi nguồn.
6. Hiển thị và lưu văn bản OCR, tên sách/tác giả ước tính, từ khóa, link được chọn cùng link ứng viên trong `ket_qua.txt`.

## Yêu cầu

- Windows 64-bit và Python 3.10 64-bit.
- Kết nối Internet ổn định khi cài thư viện và khi chạy tìm kiếm. PaddleOCR tải mô hình khi chạy OCR lần đầu. EasyOCR fallback, KeyBERT và semantic similarity được tắt mặc định; chỉ tải mô hình tương ứng khi bật bằng biến môi trường.
- SearXNG là tùy chọn. Để dùng instance riêng, đặt `$env:SEARXNG_URL = "http://127.0.0.1:8080"` trước khi mở app; endpoint cần bật JSON. Hướng dẫn chi tiết ở [SEARXNG_SETUP.md](./SEARXNG_SETUP.md). DuckDuckGo tiếp tục được dùng khi chưa cấu hình SearXNG.
- Đồ án chạy trên CPU; xử lý 30 bìa có thể mất vài phút. Công cụ tìm kiếm có thể giới hạn tần suất truy vấn.
- Mỗi trang PDF được giới hạn tối đa 12 triệu pixel và cạnh dài 4.800 pixel khi render; ảnh tải lên lớn hơn 48 triệu pixel sẽ bị từ chối. Số lần thử OCR lại mặc định tối đa hai lần.

## Cài đặt trên Windows PowerShell

Mở terminal tại thư mục đồ án và chạy:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
python -c "import struct; print(struct.calcsize('P') * 8)"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip uninstall -y opencv-python opencv-contrib-python
python -m pip install --force-reinstall --no-deps "opencv-python-headless>=4.8,<5"
```

Hai dòng kiểm tra cần hiện Python 3.10.x và `64`. Nếu không đúng, dừng tại đây và tạo lại `.venv` bằng Python 3.10 64-bit.
Sau khi cài dependencies, đóng các app Python đang chạy trước khi chạy hai lệnh sửa OpenCV trên; PaddleOCR và EasyOCR có thể cài thêm các bản OpenCV không headless, gây xung đột DLL.

Nếu PowerShell không cho kích hoạt môi trường ảo, có thể bỏ qua bước Activate và gọi trực tiếp Python trong `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import struct; print(struct.calcsize('P') * 8)"
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-contrib-python
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps "opencv-python-headless>=4.8,<5"
```

Nếu bước cài `paddlepaddle` báo lỗi, cài bản CPU từ kho chính thức rồi cài lại các gói còn lại:

```powershell
.\.venv\Scripts\python.exe -m pip install paddlepaddle==2.6.2 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Chạy giao diện desktop

Tại thư mục dự án:

```powershell
.\.venv\Scripts\python.exe app.py
```

Ứng dụng desktop sẽ mở. Chọn một ảnh bìa hoặc PDF, rồi nhấn **Phân tích**. Không chạy file này bằng `streamlit run`: `app.py` là ứng dụng PySide6, không phải ứng dụng Streamlit.

Sau khi cài đặt lần đầu, có thể mở app mà không gõ lệnh bằng cách nhấp đúp `ChayUngDung.bat`. Cửa sổ ứng dụng sẽ mở; đóng cửa sổ đó để dừng app.

Log chẩn đoán được ghi và flush sau từng bước vào `%LOCALAPPDATA%\TimSachTuAnhBia\logs\manguon.log` (hoặc thư mục tạm của Windows nếu không ghi được vào Local AppData); file log giới hạn 2 MiB và giữ tối đa 3 bản sao luân phiên. Nếu OCR worker thoát đột ngột, ứng dụng thử khởi động lại worker một lần rồi mới đánh dấu các bìa còn lại là lỗi OCR. Trước khi import thư viện số học/native, ứng dụng giới hạn mặc định mỗi luồng tính toán ở 2 thread. Có thể đặt `TIMSACH_NATIVE_THREADS` từ 1 đến 8 trước khi chạy để đổi giới hạn này.

### Bật các model tùy chọn

PaddleOCR chạy trong process con riêng. EasyOCR fallback và semantic similarity không được nạp mặc định. KeyBERT được nạp trễ, tối đa một lần mỗi process, chỉ khi bộ từ khóa OCR có dưới 3 cụm hoặc tín hiệu OCR bất thường; văn bản được lọc dòng rác/NXB, bỏ token đơn lẻ, thử tách từ dính và giới hạn 2.000 ký tự trước khi gửi model. KeyBERT tìm cụm 1–4 từ, sau đó lọc stopword và khử trùng lặp. Có thể tắt KeyBERT bằng `TIMSACH_ENABLE_KEYBERT=0`. Để bật các tùy chọn còn lại, đặt biến môi trường trong PowerShell trước khi khởi chạy:

```powershell
$env:TIMSACH_ENABLE_EASYOCR = "1"       # Chỉ dùng làm fallback với TIMSACH_OCR_ENGINE=auto
$env:TIMSACH_OCR_ENGINE = "auto"
$env:TIMSACH_ENABLE_SEMANTIC = "1"
$env:TIMSACH_NATIVE_THREADS = "2"
$env:TIMSACH_OCR_MAX_RETRIES = "2"
.\.venv\Scripts\python.exe app.py
```

Để giữ luồng mặc định nhẹ, có thể bỏ qua các biến không cần dùng. Có thể đặt `TIMSACH_OCR_ENGINE` thành `paddle` hoặc `easyocr`; `easyocr` chọn engine tường minh, còn `auto` chỉ gọi EasyOCR khi đặt `TIMSACH_ENABLE_EASYOCR=1`. `TIMSACH_OCR_TIMEOUT_SECONDS` giới hạn thời gian chờ process OCR (mặc định 600 giây).

## Đóng gói ứng dụng Windows

Trên máy Windows có Python 3.10 64-bit, mở PowerShell tại thư mục dự án và chạy:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\build_exe.ps1
```

Sau khi build, thư mục phân phối nằm ở `dist\TimSachTuAnhBia`. Gửi toàn bộ thư mục này cho người dùng; chạy `TimSachTuAnhBia.exe` để mở ứng dụng. Thư mục chứa Python và thư viện dự án nên có thể khá lớn. Lần xử lý đầu tiên vẫn cần Internet để tải mô hình OCR/KeyBERT.

## Chạy bằng terminal

`manguon.py` mặc định đọc `anh.pdf` và ghi `ket_qua.txt`:

```powershell
python manguon.py
```

Có thể truyền PDF và tên file đầu ra khác:

```powershell
python manguon.py "anh.pdf" --output "ket_qua.txt"
```

## Cách đọc kết quả và giới hạn

Với mỗi bìa, `ket_qua.txt` ghi văn bản OCR, từ khóa KeyBERT, link đứng đầu và tối đa 10 ứng viên được xếp hạng từ pool 20 URL duy nhất. Xếp hạng kết hợp độ khớp tên sách (loại kết quả dưới 0,45 hoặc không đủ từ tên sách trùng), loại link, độ tin cậy domain và bằng chứng trong mô tả; kết quả top ưu tiên ebook, bán sách và phản hồi mạng xã hội khi có. Mỗi link có điểm, nhóm, nguồn, query và mô tả; giao diện cũng hiển thị các thông tin này. Nếu không tìm được trang cụ thể phù hợp, kết quả vẫn có bốn link tìm sẵn trên Fahasa, Tiki, Google và Facebook. Mỗi bìa giới hạn 10 request mạng và 45 giây; cache SQLite dùng WAL và lưu cả kết quả rỗng trong 30 phút. Ba lỗi nguồn thật mở circuit breaker 2 phút dùng chung trong phiên; lỗi giới hạn tần suất chờ 5 rồi 15 giây trước khi thử tiếp, còn lỗi “No results found” được coi là kết quả rỗng. Kết quả PDF được ghi ra sau mỗi bìa đã xử lý để giữ lại phần hoàn tất nếu bìa sau gặp lỗi. Log ghi số request, số URL, kết quả rỗng, lỗi và thời gian breaker còn mở của từng nguồn. Các nguồn tìm kiếm có thể giới hạn tần suất; OCR cũng có thể nhầm chữ nếu bìa quá mờ, nhỏ hoặc chụp nghiêng nhiều. Hãy mở link để xác nhận đúng tên sách. Xoay bìa 90/270 độ được thử lại khi lượt OCR đầu tiên nhận ra quá ít chữ.

File `ket_qua.txt` được tạo tự động khi xử lý xong. Các gói thư viện và mô hình được cài đặt hoặc tải riêng, không nằm trong các file của dự án. PDF `anh.pdf` là dữ liệu đầu vào cục bộ và không được đưa vào Git; khi clone dự án, hãy tải PDF lên giao diện hoặc cung cấp đường dẫn PDF khi chạy terminal.
