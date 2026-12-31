# Paper B đã trả lời được gì?

**Bản để nhóm phản biện nội bộ • 29/12/2026**

## Từ baseline đến câu hỏi khoa học

Khi quan sát ảnh phục hồi, sai số nhỏ dần có thể do bước cuối đọc dữ liệu rất yếu, do mô hình lọc được nhiễu, hoặc do một sai số cũ vô tình triệt tiêu sai số mới. Trong thí nghiệm cũ của nhóm, ở PnP-CM trên ảnh giảm kích thước bốn lần với σ = 0,05, dịch chuyển lớn nhất ở lần gọi thứ tư chỉ bằng khoảng 69% dịch chuyển nhỏ nhất ở lần thứ hai. So sánh trực tiếp hai thời điểm dễ nhầm độ mạnh của bước cập nhật với khả năng phục hồi.

Vì vậy đợt này cố định mô hình, lịch, ảnh, chất lượng biên của phép đo và cùng nguồn ngẫu nhiên nội bộ. Chỉ đổi phép đo cuối liên hệ với lịch sử như thế nào. Có thể nghĩ đến hai ảnh chụp cùng một cảnh tĩnh, cả hai đều nhiễu ngang nhau. Nếu chỉ thay ảnh chụp ở bước cuối, điều gì xảy ra với nhiễu đã đi vào trạng thái của thuật toán?

## Phát hiện đáng trình bày với thầy

Trên 32 ảnh CelebA-HQ chưa dùng trong nghiên cứu trước, bài toán siêu phân giải bicubic ×4, CM4IR bốn bước đạt trung bình 27,783 dB khi giữ nguyên phép đo và 24,653 dB khi đổi phép đo cuối. Hiệu là +3,130 dB, khoảng bootstrap 95% từ 2,813 đến 3,451. Cả 32 ảnh cùng chiều. Kết quả vẫn đúng theo MSE, SSIM, LPIPS và sai số phép đo sạch ở mức trung bình.

Ở hệ số chiếu bằng một, đại số cho biết phần phản hồi nằm trong không gian đo là đường duy nhất đóng góp vào tương tác MSE ngay trước mạng cuối. Đổi đúng phần này giữa hai lịch sử vẫn giữ tâm, năng lượng từng đường và thành phần thuộc không gian không của mỗi lịch sử. Dấu bắt buộc đảo trước mạng. Sau mạng, chính dữ liệu mới trả lời được câu hỏi. Chênh lệch PSNR đảo thành −3,212 dB trên trung bình, âm ở cả 32 ảnh. Nếu chỉ có phát hiện đầu tiên, ta chưa phân biệt được vai trò của phản hồi.

PnP-CM dùng cùng prior trong miền ảnh tương ứng, cho −0,029 dB. DPIR bốn bước dùng DRUNet cho −0,269 dB. Với hai xung có cùng biên độ và phổ tại lần thứ ba, thứ tư, CM4IR cho +0,356 dB còn PnP-CM cho −1,226 dB. Độ lớn bước cập nhật đơn thuần không giải thích hết sự khác dấu. Tâm hoạt động, thời gian điều kiện và động lực trạng thái vẫn khác giữa các bộ giải.

## Điều gì buộc nhóm thu hẹp kết luận?

Khi thay đổi tương quan nhiễu, MSE trung bình trước mạng cuối nằm đúng trên đường nối hai đầu mút. Ở đầu ra CM4IR, sáu ảnh phát triển bổ sung đều vượt ngưỡng sai lệch 10%. Sai lệch của trung bình là 20,42% khoảng cách đầu mút, PnP-CM là 0,019%. Vì vậy công thức mô tả được một cơ chế nhưng chưa đủ để chọn liều cập nhật.

Phụ lục B kiểm tra hậu nghiệm độ nhạy với ảnh chuẩn. Trong 36 cặp CM4IR ở điều kiện chính, chỉ riêng độ dài sai số tâm không bảo đảm dấu ở bất kỳ cặp nào. Với PnP-CM ở cùng điều kiện, cả 36 cặp đều có bảo đảm ở bán kính đã quan sát. Bán kính đó dùng ảnh chuẩn. Đây là giới hạn thông tin của phép phân tích.

## Đề nghị thảo luận

Đóng góp đề xuất là phép can thiệp có dự đoán chính xác trước giải mã và phép kiểm tra dự đoán ấy sau giải mã. Mức chứng cứ hiện đủ để phản biện một phát biểu hẹp về cấu hình đã thử. Muốn nói rộng hơn về phục hồi ảnh cần thêm một đánh giá độc lập ngoài khuôn mặt, kiểm tra khác lịch hoặc checkpoint và đối chiếu chi tiết với công trình gần nhất. Chưa có cơ sở để khẳng định mức chấp nhận ở hội nghị A* hoặc tạp chí Q1. Nhóm chưa nộp bài.
