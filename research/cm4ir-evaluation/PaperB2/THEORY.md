# Cách đọc bốn mệnh đề

Chứng minh đầy đủ ở paper/theory.tex và paper/target.tex. Quy ước $\langle x,y\rangle=x^\top y/n$ để bình phương chuẩn chính là MSE. Mọi so sánh giữ cố định ảnh sạch, trọng số và ngẫu nhiên nội bộ.

## 1. Vì sao dùng bốn ô?

Đặt $u_{ij}=H(y_i)+Ky_j+c$. $H$ chứa mọi phép tính phi tuyến đã diễn ra, $K$ là ánh xạ tuyến tính chung cho phép đo cuối. Mỗi hiệu nửa bước $h=(H_a-H_b)/2$ và $b=K(y_a-y_b)/2$ có thể lớn. Nếu $h$ vuông góc $b$, việc đổi phép đo không thay đổi MSE trung bình ngay trước mạng. Hiệu của hai tổng bình phương là $4\langle h,b\rangle$. Từng năng lượng riêng lẻ đã bị khử. Hiệu có thể có hai dấu.

## 2. Vì sao chỉ đổi một phần phản hồi?

Với $P=A^\dagger A$ và chiếu chính xác hệ số một, phần lịch sử từ dự đoán trực tiếp là $(I-P)d$, vuông góc với $b$. Phần còn lại có thể tương tác là $\kappa P(d-v)$, ở đây $v,d$ là nửa hiệu đầu vào và đầu ra lần gọi thứ ba. Khi đổi hai thành phần phản hồi thuộc không gian hàng, nửa hiệu này đổi dấu. Tâm và năng lượng đường truyền vẫn giữ nguyên. Hệ quả đúng cho đầu vào. Sau bộ giải mã, thành phần phi tuyến và cách mạng trộn các hướng có thể phá vỡ kết luận.

Trong phép chèn xung đồng nhất, $r$ là độ dốc hữu hạn của mạng theo hướng xung. Ở phép chiếu đơn vị, hệ số đã chuẩn hóa của CM4IR bằng $\kappa(r-1)$. Với PnP-CM trong một dải trị riêng $0<m<1$, sau chuẩn hóa có $(1-m)(1-r)+mr$. Nếu $0<r<1$, hai biểu thức trái dấu. Nhiễu nhiều dải cần dùng tích vô hướng đầy đủ. Không thể áp kết luận cho mọi dải chỉ từ một độ dốc trung bình.

## 3. Tại sao kiểm tra tương quan bằng phép quay?

Thay nhiễu ở lần đọc cuối bằng $\rho e_i\pm\sqrt{1-\rho^2}e_j$. Trung bình theo cả hai dấu triệt tiêu tích chéo với $e_j$. Trung bình theo hai lịch sử triệt tiêu hai hệ số bậc hai còn lại. Do đó MSE đầu vào nằm trên đoạn nối hai đầu mút với từng cặp hữu hạn. Nhiễu Gaussian độc lập còn bảo đảm cùng phân phối biên. Điểm 0 ở đây lấy cả hai dấu nên không đồng nhất với ô chéo ban đầu. Ánh xạ phi tuyến cuối có thể phá luật nội suy.

## 4. Nếu không biết ảnh chuẩn thì suy ra được gì?

Với bốn đầu ra, hạng $O$ trong phương trình (2) lấy được từ chênh hai đường chéo bình phương. Hạng còn lại phụ thuộc vào hướng của sai số tâm so với tương tác $w'$. Cho bán kính RMS $r$ quanh ảnh trung bình, khoảng đúng là $O\pm 4r\|w'\|$. Nếu không chứa số 0 thì mọi ảnh trong cầu giữ nguyên dấu. Trong phụ lục, $r$ được lấy bằng khoảng cách thật đến ảnh sạch để kiểm tra giới hạn. Cả bốn đầu ra và bán kính thật đều vượt thông tin sẵn có của bộ giải thông thường. Đây là phân tích sau khi xem dữ liệu.
