# Benchmark bìa sách

`benchmark.json` là manifest chính. Workspace hiện chưa có ảnh bìa thực tế, nên `samples` còn trống và chưa thể đưa ra số đo OCR/link có ý nghĩa. Mục tiêu là 20 ảnh (chấp nhận 15–25), gắn tag nhiều nhãn để bao phủ tiếng Việt có dấu/mất dấu, tiếng Anh, chữ trang trí, ebook-only, sales-only và review-only.

Đặt ảnh vào `benchmark/covers/`, rồi thêm một đối tượng cho mỗi ảnh:

```json
{
  "sample_id": "vi-accent-001",
  "image": "covers/vi-accent-001.jpg",
  "category": "vietnamese",
  "tags": ["vietnamese_diacritics", "ebook_only"],
  "expected_title": "Tên sách chính xác",
  "expected_author": "Tên tác giả",
  "expected_publisher": "Nhà xuất bản",
  "expected_link_category": "ebook",
  "expected_urls": ["https://example.org/trang-sach-dung"]
}
```

`expected_link_category` nhận `ebook`, `sales` hoặc `review`, tương ứng với link đúng theo nguồn có thể tìm được cho mẫu đó. `expected_urls` có thể có nhiều URL đúng. Nếu bìa không ghi tác giả/NXB, để đáp án tương ứng là chuỗi rỗng; benchmark sẽ kiểm tra mô hình cũng để trống thay vì đoán.

Chạy đánh giá:

```powershell
.\.venv\Scripts\python.exe benchmark\run_benchmark.py --output benchmark\results.csv
```

Báo cáo CSV lưu nguyên văn bản OCR, title/author/publisher dự đoán, URL top‑1, category link, Book Match Score, trạng thái Relevance Gate và lỗi xử lý. Phần tổng kết tính độ chính xác ba trường, Hit Rate, Top‑1 accuracy, category accuracy và breakdown theo tag. Nếu `samples` chưa đủ hoặc tag chưa đạt số lượng tối thiểu, script cảnh báo.

So sánh với lần chạy trước (cùng ảnh và đáp án):

```powershell
.\.venv\Scripts\python.exe benchmark\run_benchmark.py --output benchmark\after.csv --baseline benchmark\before.csv
```

Kết quả mạng có thể thay đổi theo SearXNG/DuckDuckGo. Cache giúp lặp lại kết quả đã lưu; xóa cache ứng dụng trước lần chạy cần truy vấn mạng mới.
