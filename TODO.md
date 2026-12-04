# TODO / vấn đề còn lại

- [ ] Cài dependencies và xác nhận giao diện PySide6 khởi động trên Windows Python 3.10 64-bit.
- [ ] Build PyInstaller/Inno Setup trên Windows; kiểm tra các native DLL của Paddle/PyTorch được đóng gói đủ.
- [ ] Cài thử `TimSach-Setup.exe` trên máy Windows sạch và xác nhận model tải được lần chạy đầu.
- [ ] Kiểm tra thao tác chọn ảnh/PDF, tiến độ worker, link mở được và xuất TXT với đầu vào mẫu.
- [ ] PDF hiện vẫn chia cứng lưới 3×2; đây là giới hạn của pipeline được giữ nguyên theo yêu cầu.
- [ ] Bing HTML có thể đổi cấu trúc hoặc giới hạn truy vấn; OCR và xếp hạng link cần được kiểm tra với dữ liệu thực.
- [ ] PyInstaller onedir có thể tạo gói lớn do Paddle/PyTorch; cần đo dung lượng sau lần build thực tế.

Chưa chạy build hoặc test trong môi trường hiện tại vì không có Python launcher/executable khả dụng. Không có thay đổi nào trong `manguon.py`.
