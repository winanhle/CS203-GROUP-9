# Các trường hợp thất bại và giới hạn

| Sự kiện | Bằng chứng | Cách xử lý |
|---|---|---|
| Khoảng dịch chuyển sớm và muộn không chồng lấp trong ô PnP-CM, SR, σ = 0,05 của Stage 1 | reuse/support_by_direction.csv | Không dùng so sánh liều thô để suy ra cơ chế. Dùng hai xung trùng biên độ và phổ. |
| Mã đầu dịch hai phản hồi về trung điểm | Kiểm tra tổng hai C đầu vào dừng ca 1. Đã dùng 20 lượt gọi ngoài 3.504 lượt được giữ. 32 ảnh đã được mở để sàng lọc. Khi dừng, không có điểm nào được lưu hoặc xem. | Lưu mã lỗi cùng khóa, sửa duy nhất hệ số nửa hiệu thành toàn hiệu qua source/run_confirm.py. Tất cả vị trí, ngưỡng, hạt giống và kiểm tra ban đầu được giữ. Xem AMENDMENT.md. |
| Nội suy MSE đầu ra CM4IR sai quá 10% | 6/6 ảnh, sai lệch tương đối của trung bình 20,42%. Xem analysis/rotation_images.csv, điều kiện base. | Bác bỏ mở rộng định lượng sang đầu ra ở điều kiện này. Không đổi ngưỡng. |
| Ngoại suy hệ số 1,2 từ 0,8 và 1 đánh giá thấp độ lớn tương tác cuối | Chênh tuyệt đối 30,4–174,5 đơn vị 10⁻⁶ MSE. Kiểm tra hậu nghiệm cùng sáu ảnh. | Giới hạn công thức vào đầu vào mạng, tránh diễn giải sai thành luật tối ưu hệ số. |
| Độ lớn sai số quanh ảnh trung bình chưa đủ để chứng nhận chiều hiệu ứng CM4IR | Tất cả 36 cặp SR thông thường đều có cả hai dấu trong miền tham chiếu hình cầu. | Phân tích hậu nghiệm dùng bán kính biết từ ảnh sạch. Hình cầu cho phép cả ảnh phi vật lý. Kết quả này không chứng minh tồn tại ảnh thật làm đảo dấu. |
| Giới hạn về suy rộng | Tập kiểm định chỉ gồm khuôn mặt, một mức nhiễu mô phỏng, 4 bước, một kernel phụ gần dạng hộp. | Giữ nguyên phạm vi. Chưa chứng minh độc lập theo người, theo tập tiền huấn luyện hay trên nhiễu máy ảnh thật. |

Không loại ảnh sau khi xem kết quả. Không xem các nhánh chung ảnh hoặc lần lặp là mẫu độc lập. Chênh lệch PSNR không có diễn giải như một cải tiến thuật toán từ một phép đo.
