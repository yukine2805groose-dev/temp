# Cấu hình Google Search

Trong app, mở mục **Cấu hình Google Search API** ở thanh bên, nhập API Key và Search Engine ID (`cx`), rồi chọn **Lưu cấu hình trên máy này**. App lưu cấu hình trong `%LOCALAPPDATA%\TimSachTuAnhBia\google_search_config.json`; không đưa file này lên Git hoặc chia sẻ công khai. Có thể dùng biến môi trường `GOOGLE_CSE_API_KEY` và `GOOGLE_CSE_ID` thay cho form.

Google Books được gọi trước để xác nhận tên sách/tác giả và chuẩn hóa dấu. Sau đó app truy vấn Custom Search theo ba nhóm ebook, bán sách, review; kết quả được giới hạn ưu tiên tiếng Việt (`lr=lang_vi`) và Việt Nam (`gl=vn`). Nếu API chưa cấu hình hoặc Google trả lỗi, app tự chuyển sang DuckDuckGo. Cache chỉ lưu các kết quả đã vượt qua bộ lọc khớp sách.

## Tình trạng cung cấp API

Google hiện ghi Custom Search JSON API chỉ dành cho khách hàng hiện hữu; API này không mở đăng ký mới. Tài liệu Google cũng ghi từ ngày 20/01/2026, công cụ tìm toàn web không còn bật cho Programmable Search Engine mới. Vì vậy, nếu chưa có quyền truy cập API từ trước, form cấu hình sẽ không thể tạo quyền mới; DuckDuckGo vẫn là nguồn tìm web dự phòng, còn Google Books vẫn cung cấp metadata sách.

- [Custom Search JSON API: tình trạng, hạn mức và giá](https://developers.google.com/custom-search/v1/overview)
- [Tạo Programmable Search Engine và lựa chọn phạm vi tìm kiếm](https://support.google.com/programmable-search/answer/12495704?hl=vi)
- [Tham số Custom Search JSON API](https://developers.google.com/custom-search/v1/reference/rest/v1/cse/list)
- [Google Books API: tìm volumes](https://developers.google.com/books/docs/v1/reference/volumes/list)
