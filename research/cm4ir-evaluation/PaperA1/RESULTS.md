# A1 • Kết quả và cách diễn giải

Ngày 30/12/2026. Không thay thế kết quả Paper B. Phạm vi là siêu phân giải bicubic ×4 từ một quan sát RGB 64 × 64 có nhiễu Gaussian với σ đã biết, trên các trọng số có sẵn.

## Vì sao thử cách này

Trong Paper B, thay phép đo cuối cùng mà vẫn giữ nguyên trạng thái cũ có thể khiến chất lượng giảm mạnh. Trên cấu hình đã thử, chiều chênh lệch đổi khi hoán đổi đúng phần phản hồi mà phép đo nhìn thấy. Thí nghiệm đó dùng nhiều phép đo để tách cơ chế. Khi triển khai, chỉ có một phép đo. Ta có thể giữ phản hồi có dấu ở phần thông tin bị mất, và điều khiển riêng việc đọc lại thông tin mà cảm biến có ghi được.

A1 thực hiện việc này từ lúc khởi tạo. Trong ba lượt CM, nó dùng phép đo gốc. Một lượt DRUNet 64 × 64 cung cấp ước lượng đã khử nhiễu, chỉ dùng để hiệu chỉnh bước cuối. Không thêm dữ liệu huấn luyện vào quy trình. Hai mạng đã được huấn luyện từ trước và mạng CM phụ thuộc miền ảnh.

## Đợt 1 • Đạt tiêu chí đã đặt

Mỗi miền có trọng số một phần ba. Từng ảnh có hai độ nhiễu và sáu ảnh có thêm một lần đo ở σ = 0,050. Gộp lần lặp trước để không tăng trọng số của sáu ảnh đó.

| Chỉ số | CM4IR mặc định | A1 · 3+1 | Hiệu và khoảng bootstrap 95% |
|---|---:|---:|---|
| PSNR ↑ | 27,314 dB | 27,786 dB | +0,471 [+0,414 đến +0,533] |
| LPIPS ↓ | 0,3089 | 0,2999 | −0,0090 [−0,0106 đến −0,0073] |
| SSIM ↑ | 0,7581 | 0,7765 | +0,0184 [+0,0143 đến +0,0229] |
| Trung vị thời gian trên RTX 4050 Laptop | 1.093 ms | 819 ms | −25,1% trên máy này |

Kết quả PSNR tốt hơn ở 63/64 ảnh. LPIPS tốt hơn ở 54/64. Hai điểm cùng tốt hơn ở 53/64. Một phòng ngủ, vị trí 13, giảm 0,041 dB khi gộp hai độ nhiễu và lại tốt hơn 0,0085 LPIPS. Ở từng miền, mức tăng PSNR là 0,163 dB với phòng ngủ, 0,372 dB với mèo, 0,879 dB với mặt. Nếu cho từng ảnh trọng số bằng nhau, mức tăng sẽ là 0,573 dB vì có nhiều ảnh mặt hơn. Kết quả chính dùng 0,471 dB theo kế hoạch đã chốt.

**Điều cần tránh khi báo số.** Đừng gắn +0,471 dB cho LSUN hay cho cấu hình có δ của bài gốc. Trong 32 ảnh LSUN của đợt 1, chênh lệch với CM4IR có δ là +0,151 dB [0,101 đến 0,206] và −0,0114 LPIPS. Cấu hình khuôn mặt là phép chuyển miền của nhóm. Ngoài ra, ở σ = 0,050 trung bình ba miền, ΔLPIPS bằng +0,00007 với khoảng 95% [−0,00194 đến +0,00221]. Chưa có bằng chứng LPIPS giảm ở mức nhiễu đó.

**Lợi ích của mạng phụ.** Đối chứng 4 CM có chiếu nhưng không có DRUNet tăng 0,365 dB trên trung bình ba miền, cải thiện PSNR ở 64/64 ảnh, giảm LPIPS 0,0112. So trực tiếp với bản này, 3+1 nhanh hơn và tăng thêm 0,107 dB nhưng LPIPS cao hơn 0,0022. Biến thể 4 CM có chiếu kèm DRUNet tăng 0,539 dB so với mốc gốc và giảm LPIPS 0,0107, với năm lượt gọi. Bản 3+1 không thắng mọi thước đo. DPIR bốn vòng rất nhanh trên máy nhóm, khoảng 129 ms, nhưng có LPIPS kém hơn.

**Cơ chế.** Trên trung bình ba miền, tổng MSE giảm khoảng 151,1 phần triệu và MSE ở phần đo được giảm 136,2 phần triệu. Tỉ lệ giữa hai mức giảm là khoảng 90,2%. Tỉ lệ này không phải phần trăm chi tiết phục hồi được. Ở σ = 0,050, MSE trên phần phép đo bỏ mất tăng 13,0 phần triệu. Có thể đạt PSNR cao hơn ngay cả khi thiếu chi tiết. Ở bản bốn lượt CM, hệ số theo từng hướng hơn hệ số chung 0,039 dB nhưng LPIPS kém hơn 0,0018. Lập luận tối ưu trong METHOD.md chỉ xét giới hạn nhiễu trực tiếp.

## Vòng phát triển bổ sung

Sau khi thấy đợt 1, nhóm quay về sáu ảnh phát triển. Từ 29 cấu hình bước cuối, giảm bớt phần phản hồi thường đổi LPIPS để lấy PSNR. Nhóm thử thêm 48 cách trộn chi tiết từ các trạng thái đã tính. Một cách đơn giản lấy 15% của dự đoán áp chót và 85% của dự đoán cuối trong phần Q, chuẩn hóa cục bộ rồi chiếu lại vào Q. Trên sáu ảnh, thay đổi PSNR lần lượt là +0,0375 và +0,0200 dB so với A1, LPIPS là −0,0003 và −0,0009. Đây là kết quả chọn cấu hình. Các biến thể dự phòng, kể cả trộn trực tiếp và chuẩn hóa toàn ảnh, đều phải được báo ở đợt kiểm tra sau.

## Đợt 2 • Cùng trọng số và cùng số lượt gọi

Đợt này dùng hai miền LSUN với 32 ảnh mỗi miền và không trùng đợt 1. Đối chứng chính có ba lượt CM ở cùng mốc thời gian và một lượt DRUNet ở cùng độ phân giải. Giữ đúng hệ số sửa cuối 0,65. So với đối chứng đó, A1 đạt +0,237 dB [0,194 đến 0,295] và −0,0293 LPIPS [−0,0350 đến −0,0244]. Cả hai điểm tốt hơn ở 64/64 ảnh sau khi gộp hai mức nhiễu. Thời gian trung vị cả hai cùng xấp xỉ 605 ms. Tác dụng chung của khởi tạo và phép cập nhật còn tồn tại khi kiểm soát mạng phụ. Đây là kết quả cho một đối chứng thiết kế riêng.

| Mốc trừ khỏi A1 · 3+1 | ΔPSNR | ΔLPIPS | Ảnh tăng cả hai thước đo theo chiều có lợi |
|---|---:|---:|---:|
| Cập nhật gốc ba mốc cuối và DRUNet | +0,237 | −0,0293 | 64/64 |
| CM4IR mặc định | +0,212 | −0,0108 | 54/64 |
| CM4IR có δ theo Bảng 5 | +0,087 | −0,0129 | 40/64 |
| CM4IR có δ và thêm DRUNet, năm lượt | −0,040 | −0,0087 | 28/64 |
| A1 dùng một hệ số chung | −0,0025 | +0,0012 | 2/64 |

**Mốc mạnh hơn.** So với CM4IR có δ, khoảng 95% của ΔPSNR là [0,045 đến 0,133] dB. Tách riêng phòng ngủ là −0,004 dB, mèo là +0,179 dB. Ở σ = 0,050, trung bình hai miền là −0,002 dB và −0,0049 LPIPS. Không thể nói A1 thắng PSNR trong mọi điều kiện. Thời gian tuyệt đối giữa hai đợt khác nhau, nên chỉ so trong cùng đợt.

**Vì sao phần phản hồi đáng nghiên cứu.** Cộng lại đúng phần phản hồi đo được ở lần cuối, trước sửa DRUNet, làm giảm 0,186 dB và tăng LPIPS 0,0424 so với bản giữ phản hồi ở Q. Sau sửa, chênh PSNR chỉ còn 0,012 dB, nhưng chênh LPIPS vẫn là 0,0197. Đảo dấu phần phản hồi khiến PSNR sau sửa giảm 0,851 dB. Việc sửa bằng DRUNet có thể che bớt sự khác biệt giữa các cách cập nhật. Cận trước cắt ngưỡng của bước sửa A1 dự báo đúng chiều giảm MSE cho 128/128 trường hợp. Khác biệt với hệ số chung lại quá nhỏ để gán kết quả cho công thức theo từng hướng.

**Quan sát ngoài dự kiến.** Cách trộn cục bộ tăng 0,0216 dB nhưng ΔLPIPS là +0,00029 [−0,00002 đến +0,00058]. Trái lại, nhân riêng phần Q của dự đoán cuối với 1,15 trước cắt ngưỡng tăng 0,0284 dB và giảm LPIPS 0,00284 trên hai miền LSUN. Đây là một đối chứng phụ đã chọn sau khi thấy nhiều kết quả. Nó còn làm giảm trung bình PSNR trên sáu ảnh phát triển, khoảng 0,038 và 0,032 dB. Vì vậy nhóm khóa hệ số và kiểm tra lại riêng, kể cả khi áp dụng cùng thao tác cho CM4IR có δ.

## Đợt 3 • Lặp lại trên 64 ảnh LSUN khác

Nhóm khóa mức tăng 15% trước khi mở 32 phòng ngủ và 32 ảnh mèo. Trên A1, bước này tăng PSNR 0,0310 dB [0,0231 đến 0,0391], giảm LPIPS 0,00277 [−0,00330 đến −0,00223] và làm SSIM giảm 0,00115. PSNR tăng ở 52/64 ảnh. Cả PSNR lẫn LPIPS tốt hơn ở 48/64 ảnh. Trung vị thời gian tăng từ 605,3 lên 605,7 ms, không thêm lượt gọi mạng. Hiệu ứng nhỏ nhưng lặp lại ở cả hai mức nhiễu. Cách tăng từ ảnh đã cắt ngưỡng cũng cho mức tăng 0,0313 dB.

| Phương pháp trừ đối chứng | ΔPSNR và khoảng 95% | ΔLPIPS | Hai điểm cùng tốt hơn |
|---|---:|---:|---:|
| A1 tăng Q trừ A1 | +0,031 [0,023 đến 0,039] | −0,0028 | 48/64 |
| CM4IR có δ tăng Q trừ CM4IR có δ | +0,027 [0,019 đến 0,036] | −0,0014 | 43/64 |
| A1 tăng Q trừ CM4IR có δ nguyên bản | +0,087 [0,031 đến 0,139] | −0,0154 | 46/64 |
| A1 tăng Q trừ CM4IR có δ cũng tăng Q | +0,060 [−0,001 đến 0,117] | −0,0140 | 40/64 |

**Điểm quan trọng nhất khi phản biện.** Cùng một thao tác cũng giúp CM4IR. Hiệu chênh lệch mức tăng PSNR giữa hai thuật toán là +0,0037 dB [−0,0020 đến +0,0096]. Chưa chứng minh hiệu quả PSNR của thao tác này đặc thù cho A1. Khi cả hai đều tăng Q, chênh lệch LPIPS là −0,0140 [−0,0182 đến −0,0103] và chênh lệch PSNR có khoảng 95% chứa 0. Trên cùng máy và cùng đợt, trung vị là 606 ms cho A1 tăng Q và 804 ms cho CM4IR có δ tăng Q. Đây là khác biệt thời gian suy luận của các đoạn đã đồng bộ khi mô hình ở trong bộ nhớ.

**Giải thích từ hình học.** Chỉ tăng biên độ khi chi tiết dự đoán đã đủ thẳng hướng với chi tiết thật mới có lợi cho MSE. Gọi v là phần Q của dự đoán. Tỉ số giữa tích vô hướng của v với chi tiết thật và bình phương độ dài v phải lớn hơn 1,075 để phép tăng 15% có ích trước cắt ngưỡng. Trung vị đo ở A1 là 1,272. Khi tính cả phần lợi đã có từ cắt ngưỡng, cận trong METHOD.md bảo đảm chiều cải thiện cho 106/128 trường hợp, thực tế có 107/128 trường hợp giảm MSE. Đây là hậu kiểm cần ảnh chuẩn. Không được dùng tỉ số đó để chọn hệ số khi phục hồi.

## Kết luận cho Paper A

Giữ A1 · 3+1 làm mốc chính. Phép thử đối chứng cùng trọng số cho thấy cách sử dụng phép đo trong ba lượt CM có tác dụng. Nên trình bày tăng Q như một phép hiệu chỉnh có thể dùng chung. Cả hệ số vô hướng và CM4IR có δ kèm cùng thao tác phải được giữ khi so sánh. Điểm cần kiểm chứng tiếp là chọn mức tăng theo dữ liệu quan sát mà vẫn giữ được chất lượng trên miền khác. Ba đợt đã dùng 192 ảnh và 390 trường hợp, chưa bao phủ 600 ảnh LSUN. Không cộng chênh lệch giữa các đợt. Không dùng lại những ảnh đã mở như tập xác nhận mới và không tuyên bố SOTA.
