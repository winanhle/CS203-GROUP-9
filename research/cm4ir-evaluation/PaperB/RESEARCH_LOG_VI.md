# Paper B · Nhật ký nghiên cứu ngày 29/12/2026

**Câu hỏi của nhóm**  
Khi mô hình dùng lại phép đo bị nhiễu để khôi phục ảnh, một thay đổi nhỏ ở lần dùng nào sẽ ảnh hưởng mạnh nhất đến ảnh cuối? Nếu đầu vào mạng gần ảnh sạch hơn, ảnh cuối có chắc tốt hơn không?

**Cách trình bày với thầy**  
Nhóm bắt đầu từ việc tái lập CM4IR. Trong lúc thử thay đổi phần tín hiệu được truyền từ bước trước, nhóm gặp trường hợp đầu vào mạng sai hơn nhưng ảnh cuối lại tốt hơn. Vì vậy nhóm giữ nguyên ảnh, nhiễu và các bước trước, chỉ thay đổi một lần sử dụng phép đo rồi đo sự thay đổi của ảnh cuối. Với hai mô hình đã thử, độ nhạy thay đổi theo chiều ngược nhau giữa bước 2 và bước 4. Điểm còn thiếu là tách ảnh hưởng của công thức cập nhật khỏi tác động của mạng. Đó là việc cần giải quyết trong Paper B.

## 1. Từ hồ sơ binokt2 đến câu hỏi hiện tại

Đã rà cấu trúc dự án, đọc báo cáo tổng hợp, bản SC203, ghi chú trao đổi với thầy, điều lệ nghiên cứu, chỉ dẫn tiếp tục và mã thí nghiệm liên quan. Phần rà tự động bao gồm 19.191 nội dung văn bản khác nhau, 97 mục nhật ký và 24 nhóm chứng cứ E01–E24. Đã đối chiếu 17.533 mã băm và gói lưu trữ. Xem `records/history.json`. Việc kiểm kê tệp không đồng nghĩa với xem thủ công từng ảnh, trọng số hay tệp nhị phân.

| Chặng trước | Bằng chứng | Ý nghĩa cho Paper B |
|---|---|---|
| Tái lập trên 300 ảnh LSUN Cat | Cấu hình bài báo đạt 26,534 dB so với 26,452 dB khi bỏ offset. LPIPS là 0,35012 so với 0,34297. | PSNR và LPIPS có thể ưu tiên hai cấu hình khác nhau. Giữ cả hai khi báo cáo. |
| Can thiệp vào phản hồi của CM4IR | Trên Oxford, bỏ thành phần phản hồi nằm trong không gian đo giúp tăng 0,467 dB ở σ = 0,025 nhưng làm giảm khoảng 2,05 dB ở σ = 0,050. | Cần giải thích cả trường hợp có lợi lẫn có hại. |
| Quy tắc đã thử trên COCO Cat | 130 ảnh, 416 quan sát. Ở σ = 0,025, PSNR cao hơn 0,159 dB và LPIPS thấp hơn 0,01291 so với đối chứng đã chỉnh hệ số. | Kết quả lịch sử có phạm vi hẹp. 130 ảnh này đã được dùng. |
| Các hướng khác | Hồ sơ có thử sửa vùng ảnh cục bộ, chứng nhận thống kê, sửa quỹ đạo và bỏ lượt gọi mạng. Kiểm toán khử mờ phát hiện sai thứ tự hệ số RGB. | Giữ riêng các kết quả âm và cấu hình cũ. Chỉ so sánh hai mô hình sau khi kiểm tra toán tử bằng cách tính độc lập. |

Đối chiếu số gốc ở `records/reaggregation.json` và `records/lineage.json`. Trên 16 ảnh Oxford và 10 mức nhiễu, thay đổi MSE trước và sau lần gọi thứ tư trái dấu ở 60/160 cặp ảnh–mức nhiễu. Tại 0,032 và 0,035, cả 16 ảnh đều có đầu vào xấu hơn và ảnh cuối tốt hơn. Điểm đổi dấu trung bình là 0,02844 ở đầu vào và 0,03937 ở đầu ra. Ước lượng 0,03900 trước đây dùng PSNR trung bình nên khác với số tính từ MSE trung bình.

## 2. Thí nghiệm mới trên GPU

Dùng lại 12 ảnh phát triển từ LSUN Bedroom, Kodak và CelebA-HQ. Ba ảnh dành cho chọn tham số, chín ảnh dành cho tính kết quả. Hai mô hình dùng chung ảnh, phép đo, trọng số theo miền và các trường nhiễu tương ứng. Kiểm tra phép biến đổi thuận, toán tử liên hợp, 24 trường hợp đối chiếu với mã tham chiếu và 48 lần chạy lại với tác động bằng 0. Các lần đối chiếu đầu ra đều khớp.

Quy trình chính và mã suy luận được khóa cục bộ trước khi chấm các can thiệp. Quy trình bổ sung được khóa riêng sau khi thí nghiệm đầu bắt đầu và trước khi tạo các đường cong mới. Hai mốc này được lưu trong `records/lock.json` và `records/transfer/followup_lock.json`. Chưa có đăng ký công khai hay đánh giá độc lập.

Mỗi trường hợp thử 2 thời điểm × 3 cường độ × 6 hướng. Tổng cộng 84 trường hợp, 3.024 nhánh can thiệp, 6.480 lượt gọi mạng kể cả đối chứng. Phép thử bổ sung dùng 336 lượt cho 42 đường cong. Cả hai mất khoảng 23,6 phút trên RTX 4050, chưa tính khâu chuẩn bị và chọn tham số. Đơn vị thống kê là ảnh. Các lần lặp cùng ảnh được gộp trước khi lấy mẫu bootstrap.

## 3. Quyết định sau khi xem kết quả

1. **Giữ nhận xét về thời điểm.** Ở σ = 0,050 và mức tác động 0,25σ, lấy PSNR khi đẩy ngược chiều nhiễu trừ PSNR khi đẩy cùng chiều. Khi phóng ảnh ×4, chênh lệch này tăng từ 0,284 lên 1,278 dB với CM4IR và giảm từ 0,177 còn 0,009 dB với PnP-CM. Khi khử mờ, hai cặp số tương ứng là 0,531 lên 1,727 và 0,396 xuống 0,045. Chênh lệch giữa hai mức thay đổi, trung bình trên hai tác vụ, là 1,355 dB với khoảng bootstrap 95% từ 0,817 đến 2,024. Cả chín ảnh đều cho giá trị dương. Đây là thước đo độ nhạy. Không thể suy ra mức tăng PSNR so với mô hình gốc.
2. **Chưa quy nguyên nhân cho mạng.** Với PnP-CM phóng ×4 ở σ = 0,050, dịch chuyển đầu vào lớn nhất tại bước 4 chỉ bằng 68,6–68,8% mức nhỏ nhất tại bước 2. Dữ liệu hiện tại không có vùng giao để so khớp hai bước. Xem `analysis/support_by_direction.csv`. So khớp mức nhiễu hiệu dụng vẫn để lại chênh lệch −0,156 dB giữa hướng phần dư và hướng đối chứng. Phổ và biên độ thực sự đi vào mạng vẫn có thể khác nhau.
3. **Bác bỏ dự báo độ lớn đã thử.** Ngoại suy từ 0,05σ đến 0,50σ cho điểm đúng dấu 86,6% nhưng sai số tuyệt đối trung bình 373,27 so với 171,78 khi luôn dự báo thay đổi bằng 0, tính theo MSE × 10⁶. Không dùng công thức này để quyết định mức can thiệp.
4. **Bác bỏ thứ tự tuyệt đối của lượng phản hồi nên giữ.** Trong 330 quan sát cũ, tối ưu sai số đầu vào giữ nhiều phản hồi hơn tối ưu sai số đầu ra ở 281 trường hợp và bằng nhau ở 49 trường hợp. Trong 42 quan sát mới có 35 cao hơn, 6 bằng nhau và 1 thấp hơn. Ảnh Kodak 4 khi khử mờ ở σ = 0,025 là phản ví dụ. Giữ 50% cho MSE đầu vào thấp nhất, nhưng PSNR cuối là 32,749 dB so với 33,399 dB khi giữ 100%. Xem bảng 8. Hai cách lựa chọn đều cần biết ảnh sạch.

## 4. Thí nghiệm quyết định tiếp theo

Đây là đề xuất cho vòng phát triển sau, chưa phải quy trình đã khóa.

- Chọn mức dịch chuyển RMS chung tại đầu vào mạng bằng các ảnh chỉnh tham số. Dùng ánh xạ tuyến tính của từng bước để tính cường độ tác động cần thiết. Đo lại RMS thực tế và công bố mức sai lệch. So sánh cùng hướng trong từng dải giá trị kỳ dị và thử thêm lịch phạt của PnP-CM với ngân sách chỉnh tham số ngang nhau.
- Nếu hiệu ứng thời điểm biến mất khi so khớp, thu hẹp kết luận về vai trò của bước cập nhật dữ liệu. Nếu hiệu ứng còn, xác định phần nào do hướng dịch chuyển so với sai số sẵn có. Thử tín hiệu chỉ dùng thông tin quan sát được trên các ảnh phát triển tách riêng.
- Trước khi đánh giá độc lập, khóa giả thuyết còn lại, mức hiệu ứng hữu ích, biên chất lượng, cỡ mẫu, phép so sánh, xử lý lặp, quy tắc dừng và ghi nhận việc mở bộ đánh giá. 128 ảnh COCO dog/couch và 214 ảnh CelebA-HQ dự trữ vẫn được giữ nguyên.
- Paper B có thể kết thúc bằng một cơ chế dự báo được hoặc bằng một kết quả âm có giới hạn rõ. Chỉ chuyển sang Paper A khi cơ chế và tín hiệu quan sát được đều vượt các phép thử liên quan.

## 5. Đọc và kiểm tra

Đọc bản thảo trong `manuscript/`, xem `PROTOCOL.md` và `FOLLOWUP.md` để phân biệt các giả thuyết đã khóa với phân tích sau khi xem kết quả. `analysis/primary_images.csv` chứa từng ảnh. `analysis/retention_transfer.csv` chứa cả phản ví dụ. `README.md` hướng dẫn kiểm tra gói và tính lại số liệu trên CPU. Chạy lại mạng cần kho ảnh, mã nguồn gốc và trọng số trên máy nghiên cứu.

