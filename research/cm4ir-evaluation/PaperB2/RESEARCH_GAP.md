# Điểm cần phản biện trước khi gửi bài

## Câu hỏi nên giữ

Khi bộ giải đọc lại cùng dữ liệu, nhiễu trong phép đo cuối tương tác ra sao với nhiễu đã được ghi vào trạng thái? Kiểm tra trực tiếp bằng cách thay đổi mối liên hệ đó trong khi cố định phân phối biên. Phép đổi phản hồi là đóng góp cần được đối chiếu kỹ nhất với công trình gần đây. Chưa khẳng định quyền ưu tiên.

| Điều đã có trong tài liệu | Điều cần phân biệt ở Paper B | Điểm phải kiểm tra thêm |
|---|---|---|
| CM4IR [1] có sẵn ước lượng nhiễu mang dấu. PnP-CM [2] có trạng thái đối ngẫu. | Dùng phương trình thật để dự đoán kết quả của một hoán đổi cụ thể, rồi thử sau bước giải mã. | Tìm các thí nghiệm thay từng thành phần trạng thái trong những bản mở rộng và phụ lục, kể cả nghiên cứu dùng thuật ngữ khác. |
| DDRM [11] và DDNM [12] đã dùng hệ tọa độ suy biến và không gian không. | Ở đây phép chiếu chỉ rõ thành phần cần đổi để đảo dấu mà vẫn bảo toàn năng lượng đường truyền. | Đánh giá biến thể có điều chuẩn, chiếu xấp xỉ và thay số bước. |
| Lý thuyết hiệp phương sai [8,9,13] và tạo cặp quan sát phụ [14] có tiền lệ. | Điểm phân biệt là đổi cách ghép hai đầu vào của cùng quy trình, chấm bốn ảnh bằng một mục tiêu cố định. | Không nhận đẳng thức khai triển bình phương, công thức Gaussian hoặc bootstrap là đóng góp mới. |
| FIRE [6], TriPS [7] và CARD [15] nghiên cứu nhiễu hiệu dụng, lịch và tương quan không gian. | Lần đọc cuối thay đổi tương quan theo lịch sử. Nhiễu từng lần chụp vẫn cùng luật. | So sánh với nghiên cứu tích lũy sai số, tái sử dụng phép đo, đo lặp và AMP có bộ nhớ. |

Số trong ngoặc vuông theo danh mục ở cuối phụ lục A. Danh mục LITERATURE_DATABASE.csv có 27 mục, 21 mục ở mức tóm tắt và 6 mục có đối chiếu thêm đoạn phương pháp. Bản thảo trích 15 nguồn. Chưa có sàng lọc toàn văn có hệ thống.

## Ưu tiên trước khi tuyên bố rộng

1. **Mới ở đâu?** Đọc toàn văn và phụ lục các bài gần nhất. Lập bảng so cùng bốn điều kiện gồm hai lịch sử, hai phép đo biên như nhau, đổi riêng phần phản hồi và phép thử đầu ra. Nếu công trình trước đã có bốn điều kiện, bỏ phát biểu mới tương ứng.
2. **Điều kiện nào làm cơ chế mất tác dụng?** Đặt trước một thử nghiệm ngoài miền mặt, cùng toán tử và cùng nhiễu trước khi thay thêm biến. Chọn dữ liệu có prior phù hợp. Tách riêng việc đổi lịch và checkpoint. Kiểm tra các ngưỡng thực tiễn có căn cứ, không chỉ xét dấu. Tính ngân sách theo đơn vị ảnh. Không mở thêm tập dự trữ chỉ để làm đẹp khoảng tin cậy.
3. **Tái lập từ bên ngoài.** Loại phụ thuộc đường dẫn máy, kiểm tra giấy phép, chốt danh sách tác giả và định dạng nơi nộp. Gói hiện tại đủ để kiểm toán số từ bản ghi. Một người không có bộ dữ liệu và mã lịch sử chưa tự chạy lại mạng được.
4. **Giữ ranh giới với Paper A.** Cặp phép đo thứ hai, ảnh sạch, độ lớn sai số thật và nhiều nhánh giải mã phục vụ nghiên cứu cơ chế. Chỉ đánh giá thuật toán mới khi tín hiệu từ một lần đo có khả năng chọn một quyết định cụ thể và lợi ích vẫn còn ở cùng chi phí. Chênh lệch dấu theo bộ giải không tự tạo quy tắc chọn hệ số cho từng ảnh.

Hướng tổng quan phân loại có thể dùng lại danh mục này. Để thành một bài riêng cần tiêu chuẩn tìm kiếm, chọn lọc, thẩm định và phân loại độc lập với giả thuyết của B.
