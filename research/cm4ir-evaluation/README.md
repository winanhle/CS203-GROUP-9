# Đánh giá CM4IR và cơ chế phản hồi trong siêu phân giải ×4

[Report SC203 · 10 trang](FullSR/paper/SC203_Report.pdf) · [Bản nghiên cứu · 34 trang](FullSR/paper/Restoration_Study.pdf) · [Mã LaTeX](FullSR/paper) · [Bảng điểm](FullSR/tables/scores.csv) · [Kế hoạch đánh giá](FullSR/PLAN.md)

Nhóm khảo sát khi nào phản hồi từ phép đo giúp phục hồi ảnh, rồi dùng kết quả đó để thử thuật toán A1 với ngân sách bốn lần gọi mạng. Hai PDF là bản dành cho kho công khai. Biểu đồ và bảng số thay cho minh họa chứa ảnh gốc hoặc ảnh phục hồi. Bản dài là bản thảo nghiên cứu của nhóm. Kết quả dưới đây chỉ áp dụng cho giao thức siêu phân giải đã mô tả. Thí nghiệm về ngữ cảnh trong inpainting ở [kế hoạch nhóm](../../GROUP_PLAN.md) là câu hỏi riêng.

## Kết quả chính

So sánh A1 (`loop`) với CM4IR dùng lịch hiệu chỉnh thời gian theo phụ lục (`delta`). Hiệu số bằng A1 trừ CM4IR. PSNR và SSIM càng cao càng tốt, LPIPS càng thấp càng tốt.

| Tập LSUN | Cat + Bedroom | ΔPSNR, dB [KTC 95%] | ΔLPIPS [KTC 95%] | ΔSSIM | Cả PSNR và LPIPS tốt hơn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Toàn bộ | 300 + 300 | +0,07261 [0,05686, 0,08797] | −0,01229 [−0,01342, −0,01119] | +0,00540 | 397/600 |
| Loại các ảnh đã dùng | 220 + 214 | +0,06734 [0,04896, 0,08503] | −0,01227 [−0,01360, −0,01098] | +0,00549 | 287/434 |

Mỗi ảnh có hai mức nhiễu σ = 0,025 và 0,050. Trung bình chênh lệch trên hai mức trong từng ảnh, sau đó lấy trung bình với trọng số hai miền bằng nhau. Khoảng tin cậy dùng 20.000 lần lấy mẫu lại theo ảnh trong từng miền. Số ảnh thắng là số đếm trực tiếp. Hai tập trên chồng lấp.

**Giới hạn quan trọng.** Ở 214 ảnh Bedroom bổ sung với σ = 0,050, A1 giảm 0,05631 dB so với CM4IR. Sau khi áp dụng hiệu chỉnh cho cả hai phương pháp, mức chênh lệch ở ô này vẫn là −0,05042 dB. Bộ hiệu chỉnh dùng tham chiếu của 64 ảnh phục vụ khớp hệ số. Xem [các cặp so sánh](FullSR/tables/effects.json), [phân rã sai số](FullSR/tables/mechanism.json) và [kiểm tra độ nhạy](FullSR/tables/sensitivity.json).

### Cách đọc số lượng

- [Thiết kế](FullSR/design.json) ghi miền, chỉ số, mức nhiễu, seed, SHA-256 của tệp và vùng RGB đã cắt. Hai mức nhiễu được ghi dưới dạng 25 và 50 theo đơn vị 1/1000.
- 600 ảnh × 2 mức tạo 1.200 trường hợp. Nhóm dùng lại 320 trường hợp đã đo trên 160 ảnh và hoàn tất 880 trường hợp còn lại. Trong 880 trường hợp đó có 12 trường hợp của 6 ảnh Bedroom từng dùng để phát triển.
- Nhóm 434 ảnh bổ sung loại cả 160 ảnh trước và 6 ảnh phát triển. Cột `source` của nhóm này là `additional`. Trong 11.200 dòng điểm, 320 trường hợp có 2 phương pháp và 880 trường hợp có 12 phương pháp. Một dòng là điểm của một phương pháp trên một trường hợp.
- [Hai lượt tái lập Cat 300](history) dùng cấu hình `shell_default` và `table5`. Đây là bước tái lập trước nghiên cứu A1. Các số ở những giao thức khác nhau không dùng để tính chênh lệch chính.

## Kiểm tra trên CPU

Từ thư mục gốc của repo, dùng Python 3.12 và NumPy. Chỉ cần các tệp đã có trên GitHub để tính lại các so sánh chính.

```bash
cd research/cm4ir-evaluation
python -m pip install numpy
python -B FullSR/code/verify_results.py
```

Lệnh kiểm tra SHA-256, chỉ mục các bảng cũ, tính đầy đủ của từng cặp và từng phương pháp. Sau đó chương trình tính lại thống kê từ CSV và đối chiếu toàn bộ `effects.json`, gồm cả khoảng tin cậy, số lần thắng và các trường hợp cực trị. Kết thúc thành công sẽ in `All paired means, bootstrap intervals, win counts and tails agree.` Nếu đã chỉnh tài liệu hoặc tái tạo biểu đồ, có thể dùng `--skip-hashes` để chỉ kiểm tra phần số liệu. Lệnh này không chạy mạng.

## Tra cứu các giai đoạn

| Thư mục | Nội dung |
| --- | --- |
| [PaperB](PaperB/PROTOCOL.md) | Các phép can thiệp, dự báo và kết quả theo ảnh trong [analysis](PaperB/analysis). |
| [PaperB2](PaperB2/RESEARCH_STATE.md) | [Lý thuyết](PaperB2/THEORY.md), kiểm tra chéo, [nhật ký](PaperB2/EXPERIMENT_LEDGER.csv) và [các thử nghiệm chưa thành công](PaperB2/FAILURE_LOG.md). |
| [PaperA1](PaperA1/METHOD.md) | Thuật toán, [đính chính](PaperA1/CORRECTION.md), [đối chứng](PaperA1/followup) và [thử biên độ](PaperA1/amplitude). |
| [FullSR](FullSR) | Mã suy luận, [môi trường và mã băm checkpoint](FullSR/environment.json), hệ số hiệu chỉnh, [bảng số](FullSR/tables) và hai bản viết. |
| [history](history/experiments.csv) | 97 mục từ các sổ thí nghiệm cũ. Có mục ghi lại cùng một lần chạy. Xem [chỉ mục điểm](history/index.csv), [chỉ mục script](history/scripts.csv) và [ghi chú](history/notes). |

Ba bản lưu theo giai đoạn gồm [thí nghiệm phát triển](PaperB/manuscript/PaperB_Development.md), [Paper B về tái sử dụng phép đo](PaperB2/paper/PaperB.pdf) và [báo cáo A1 bằng tiếng Việt](PaperA1/report/PaperA1.pdf). Các mốc so sánh và tập ảnh ở từng giai đoạn khác nhau. Bảng [đối chứng trên 32 ảnh khuôn mặt](FullSR/tables/face_scores.csv) thuộc phân tích thăm dò riêng ở σ = 0,050, lượt đo đầu tiên.

### Mở bảng kết quả cũ

```bash
python -B history/unpack.py local/archive --scripts
```

Thư mục đích phải mới. Bỏ `--scripts` nếu chỉ cần bảng CSV. Lệnh xác minh mã băm và giải nén 58 bảng riêng biệt. Cột `duplicate_of` ánh xạ 7 bản trùng trong 65 mục về bản tương ứng sau khi lọc trường nhận diện. Tổng 135.312 dòng gồm nhiều giao thức, phép lặp và mức tổng hợp. Chỉ số `local_image` có nghĩa trong từng bảng. Không ghép ảnh giữa hai bảng cũ dựa trên cột đó.

242 script cũ được lưu dưới dạng văn bản nén, tách khỏi mã chạy chính. Lệnh trên không thực thi chúng. Một số script thu thập thí nghiệm và ghi chú cũ tham chiếu cấu trúc thư mục nội bộ, tệp tạm, trạng thái trước khi hoàn thành benchmark hoặc phiên bản trước đính chính. Dùng `FullSR/tables` và hai PDF ở đầu trang để trích kết quả hiện hành.

## Chạy lại với tài nguyên cục bộ

Môi trường GPU cần PyTorch hỗ trợ CUDA, torchvision, NumPy, Pillow, tqdm, LPIPS, VGG16 và phụ thuộc của [CM4IR](https://github.com/tirer-lab/CM4IR/tree/e5fe0a02ea63184a26ac34a1c504818d26b3c592), [PnP-CM](https://github.com/MerveGulle/PnP-CM/tree/c1bfb46e8f22442e871ab9e83310eb6d98fb6acb) và [DPIR](https://github.com/cszn/DPIR/tree/15bca3fcc1f3cc51a1f99ccf027691e278c19354). Cần có bản dữ liệu và trọng số hợp lệ tại máy. Đặt VGG16 ở `<vgg-home>/checkpoints/vgg16-397923af.pth`. Thay các đường dẫn mẫu bên dưới. Tệp CSV đích phải chưa tồn tại.

```bash
python -c "from pathlib import Path; Path('local').mkdir(exist_ok=True)"
python FullSR/code/benchmark.py --data /local/cat --domain cat --only 268 --sigma 25 --subset new --pnp-repo /local/PnP-CM --cm4ir-repo /local/CM4IR --dpir-repo /local/DPIR --cm-weights /local/cat-checkpoint.pt --dr-weights /local/drunet_color.pth --vgg-home /local/torch-hub --out local/spot.csv
```

Bỏ `--only 268 --sigma 25` để chạy cả hai mức cho miền đã chọn. Dùng `--subset full` cho cặp `delta`, `loop` trên 300 ảnh của miền. Dùng `--subset new` để thêm `loop_adapt` trên phần bổ sung. Đổi `--domain bed`, thư mục dữ liệu, checkpoint và tệp đích để chạy Bedroom. Trình chạy này kiểm tra mã băm ảnh và tái lập các phương pháp chính. Các nhánh đối chứng khác thuộc quy trình thu thập cũ.

## Dựng bản thảo

```bash
python -m pip install matplotlib
python -B FullSR/code/plots.py
cd FullSR/paper
tectonic SC203_Report.tex
tectonic Restoration_Study.tex
```

Các đồ thị lấy số trực tiếp từ kết quả đã lưu. Khi cần kiểm tra nguyên trạng, chạy trình kiểm tra trước khi dựng lại vì bản PDF có thể thay đổi theo phông chữ và phiên bản công cụ. Kho này không kèm ảnh dữ liệu, ảnh đầu ra, mô hình, tensor, cache hoặc bản sao repo bên thứ ba. Để tệp riêng ở ngoài repo hoặc trong thư mục `local/` được bỏ qua.
