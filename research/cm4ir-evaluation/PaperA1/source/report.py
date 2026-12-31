"""Render the Vietnamese research brief from frozen numerical tables."""
from read_test import *
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.utils import simpleSplit
import os
from datetime import date
import statistics as st
fonts=Path(os.environ.get('A1_FONTS',str(Path(os.environ.get('WINDIR','Windows'))/'Fonts')))
for key,name in [('r','segoeui'),('b','segoeuib'),('s','segoeuisl'),('i','segoeuii'),('t','timesi')]:
    pdfmetrics.registerFont(TTFont(key,str(fonts/(name+'.ttf'))))
W,H=A4
L=42;RR=W-L;U=RR-L
INK='#152C43';MUT='#496079';TEAL='#006A60';RED='#AC4729';BLUE='#235485'
LIGHT='#EDF6F4';GRAY='#F0F4F7';LINE='#D5E1E6';SAND='#FCF1E9'
RPT=ROOT/'report';RPT.mkdir(exist_ok=True)
def val(x,n=3,signed=False):
    return (f'{x:+.{n}f}' if signed else f'{x:.{n}f}').replace('.',',').replace('-','−')
def d(x,n=3):return val(x,n,True)
def ci(x,n=3):return '['+val(x[1],n)+' đến '+val(x[2],n)+']'
def fnt(f,z):c.setFont(f,z)
def width(x,f,z):return pdfmetrics.stringWidth(x,f,z)
def txt(x,y,t,z=10,f='r',col=INK,align='l',limit=None):
    t=str(t)
    if limit and width(t,f,z)>limit+.01:
        z2=z*limit/width(t,f,z)
        if z2<z*.82:print('check cell width',t,round(z2,1))
        z=z2
    pos=x-({'l':0,'c':.5,'r':1}[align])*width(t,f,z)
    assert pos>=L-4 and pos+width(t,f,z)<RR+4,(x,y,t)
    c.setFillColor(HexColor(col));fnt(f,z);c.drawString(pos,H-y,t)
def line(x,y,x1,y1,col=LINE,w=.6):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,H-y,x1,H-y1)
def box(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,stroke=0,fill=1)
def par(y,t,z=10.7,lead=15.5,x=L,w=U,f='r',col=INK,end=782):
    for a in simpleSplit(t,f,z,w):
        txt(x,y,a,z,f,col)
        y+=lead
    if y-lead>end:print('paragraph end',round(y-lead),end,t[:53])
    return y
def head(n,kicker,title,lead):
    txt(L,36,'SC203    /    NHÓM 9        •        PHỤC HỒI ẢNH',8.5,'b',TEAL)
    txt(RR,36,'A1     /     '+kicker.upper(),8.5,'b',MUT,'r')
    line(L,48,RR,48,TEAL,1)
    txt(L,86,title,21.4,'b',INK,limit=U)
    par(110,lead,11.1,16,col=MUT,end=145)
    line(L,796,RR,796)
    txt(L,813,'30.12.2026     /     BẢN LƯU THEO GIAI ĐOẠN',8.0,'b',MUT)
    txt(RR,813,f'{n:02d}    /    09',8.3,'b',INK,'r')
def h2(y,title):
    txt(L,y,title,12.2,'b',TEAL,limit=U)
def note(y,h,title,body,fill=LIGHT):
    box(L,y,U,h,fill)
    txt(L+12,y+19,title,10.7,'b',TEAL if fill==LIGHT else RED)
    par(y+36,body,10.2,14.4,L+12,U-24,end=y+h-7)
def table(y,cols,rows,w,high=(),rh=24,z=9.65):
    widths=np.array(w)/sum(w)*U
    x0=np.r_[L,L+np.cumsum(widths)]
    for j,row in enumerate([cols]+rows):
        yy=y+j*rh
        if not j:box(L,yy,U,rh,INK)
        elif j in high:box(L,yy,U,rh,LIGHT)
        elif j%2==0:box(L,yy,U,rh,GRAY)
        assert len(row)==len(w)
        for k,p in enumerate(row):
            align='l' if k==0 else 'r'
            x=(x0[k]+7 if k==0 else x0[k+1]-7)
            txt(x,yy+rh*.5+3.3,p,z if j else min(z,9),'b' if j==0 or j in high else 'r',
                '#ffffff' if j==0 else (TEAL if j in high else INK),align,limit=widths[k]-12)
    end=y+(len(rows)+1)*rh
    line(L,end,RR,end)
    return end
def eff(name,ref='native',s=0,t='macro'):return E[f'{s}_{t}_{name}-vs-{ref}']
def diff(name,k='psnr',ref='native',s=0,t='macro'):return eff(name,ref,s,t)['diff'][k]
def forest(y,items,k,span,mark,labels,col,z=9.25):
    x0=L+116; x1=RR-151
    a,b=span
    def X(x):return x0+(x-a)/(b-a)*(x1-x0)
    rh=24
    for j,item in enumerate(items):
        if j%2==0:box(L,y+rh*j,U,rh,GRAY)
    line(X(0),y,X(0),y+rh*len(items),MUT,.8)
    if mark!=0:
        c.setDash(2,2);line(X(mark),y,X(mark),y+rh*len(items),RED,1);c.setDash()
    for j,(label,v) in enumerate(items):
        cy=y+(j+.5)*rh
        txt(L+6,cy+3.5,label,z,'b',INK,limit=103)
        x,lo,hi=v
        assert a<lo<=x<=hi<b
        line(X(lo),cy,X(hi),cy,col,1.6)
        for p in [lo,hi]:line(X(p),cy-3,X(p),cy+3,col,1)
        c.setFillColor(HexColor(col));c.circle(X(x),H-cy,2.8,stroke=0,fill=1)
        n=4 if k=='lpips' else 3
        txt(RR-5,cy+3.5,d(x,n)+'   '+ci(v,n),z,'r',INK,'r',limit=143)
    for v in labels:
        txt(X(v),y+rh*len(items)+13,val(v,3 if k=='lpips' else 1),7.8,'r',MUT,'c')
def span(vals,zero,unit):
    import math
    a=math.floor(min([0,zero]+[v[1] for name,v in vals])/unit)*unit-unit*.42
    b=math.ceil(max([0,zero]+[v[2] for name,v in vals])/unit)*unit+unit*.42
    return (a,b),list(np.arange(a+.42*unit,b,unit*(2 if (b-a)>7*unit else 1)))
DOM={'bed':'Phòng ngủ','cat':'Mèo','face':'Khuôn mặt'}
def firstpage():
    e=B0['summary'];u=e['diff'];p=u['psnr'];v=u['lpips']
    head(1,'Kết quả chính','Phục hồi ảnh với bốn lần gọi mạng',
         'Thử nghiệm siêu phân giải bicubic ×4 từ một ảnh 64 × 64 có nhiễu. A1 dùng ba lượt mô hình nhất quán và một lượt DRUNet nhỏ. CM4IR dùng bốn lượt mô hình nhất quán.')
    for j,(label,k,n,col) in enumerate([('Chênh lệch PSNR',p,3,TEAL),('Chênh lệch LPIPS',v,4,BLUE)]):
        x=L+j*(U+12)/2
        box(x,151,(U-12)/2,82,LIGHT if j==0 else GRAY)
        txt(x+12,170,label+'  '+('↑' if j==0 else '↓'),10,'b',col)
        txt(x+12,200,d(k[0],n)+(' dB' if j==0 else ''),21,'b',INK)
        txt(x+12,220,'Khoảng tin cậy 95%   '+ci(k,n),9.1,'r',MUT)
    h2(260,'Đợt 1    /    64 ảnh, so với CM4IR mặc định')
    table(273,['Tập ảnh','Số ảnh','CM4IR','A1 · 3+1','ΔPSNR','ΔLPIPS','Thắng'],[
        [DOM[t] if t in DOM else 'Ba miền',str(q['images']),val(q['control']['psnr'],2),val(q['result']['psnr'],2),
         d(q['diff']['psnr'][0]),d(q['diff']['lpips'][0],4),f"{q['wins']}/{q['images']}"]
        for t in GROUPS+['macro'] for q in [eff('loop',t=t)]],[102,49,62,62,68,72,60],high=[4],rh=24)
    par(411,'Hai cột điểm tuyệt đối dùng dB. Thắng là số ảnh có PSNR trung bình cao hơn sau khi gộp lần lặp và hai mức nhiễu. Hàng cuối cho mỗi miền trọng số 1/3. LPIPS càng thấp càng tốt.',9.45,13.6,col=MUT,end=445)
    h2(464,'Mức tăng PSNR theo miền và độ nhiễu')
    it=[(DOM[t]+'  ·  '+val(s/1000,3),diff('loop',s=s,t=t)) for t in GROUPS for s in (25,50)]
    limits,labs=span(it,0,.2)
    forest(477,it,'psnr',limits,0,labs,TEAL)
    par(656,'Mỗi điểm là chênh lệch trung bình theo ảnh so với CM4IR mặc định. Thanh ngang biểu thị khoảng bootstrap 95% theo ảnh. Các so sánh từng miền mang tính mô tả.',9.45,13.5,col=MUT,end=687)
    ok=B0['joint']
    decisions=B0['rules']
    summary='Đạt cả ba điều kiện của phép kiểm tra chính' if ok else 'Chưa đạt đủ ba điều kiện của phép kiểm tra chính'
    missed=', '.join(n for k,n in [('practical','mức tăng thực tiễn'),('positive','cận dưới PSNR'),('lpips','cận trên LPIPS')] if not decisions[k])
    note(695,85,summary,'Quy tắc đặt trước yêu cầu PSNR tăng ít nhất 0,10 dB, cận dưới 95% lớn hơn 0 và cận trên của ΔLPIPS dưới +0,003. '+('Ở đợt 2, cả hai bên đều dùng DRUNet trên 64 ảnh LSUN khác. Xem trang 6 để tách tác dụng của cách cập nhật.' if ok else 'Điều kiện bị trượt gồm '+missed+'.'),LIGHT if ok else SAND)
    c.showPage()
def sixthpage():
    head(9,'Kiểm chứng','Phạm vi có thể kết luận',
        'Bản này là kết quả thử thuật toán cho Paper A. Các phép kiểm tra cơ chế và thí nghiệm hai phép đo của Paper B được giữ riêng.')
    h2(160,'Từ dữ liệu phát triển đến kiểm tra')
    par(182,'Nhóm dùng 3 ảnh khuôn mặt, 2 phòng ngủ và 1 ảnh Kodak để thử nhiều cấu hình ở hai mức nhiễu. 59 đầu ra mỗi điều kiện gồm cả đối chứng và biến thể dùng lại đầu ra đã tính. Chúng không phải 59 quan sát độc lập. Các ảnh này được loại khỏi tập đánh giá A1.',10.4,15,end=233)
    par(249,'Đợt 1 gồm 32 ảnh CelebA-HQ và 16 ảnh mỗi bộ LSUN. Đợt 2 và 3 mỗi đợt thêm 32 ảnh mỗi bộ LSUN. Tổng cộng 192 ảnh riêng biệt. LSUN từng phục vụ nghiên cứu cũ. Lọc ảnh bằng mã băm và đặc trưng thị giác vẫn có thể sót trùng người hoặc trùng dữ liệu tiền huấn luyện.',10.4,15,end=300)
    par(316,'Khóa kế hoạch trên máy trước khi mở ảnh. Phép đối chiếu một bộ giải cũ từng dừng vì thứ tự phép tính. Nhóm khôi phục thứ tự của mã cũ rồi cả 8 kiểm tra đều khớp. Không đổi mẫu hay ngưỡng. Đây là khóa nội bộ, chưa có đăng ký bên ngoài.',10.4,15,end=365)
    h2(385,'Đơn vị thống kê và giới hạn')
    par(407,'Đợt 1 có 134 trường hợp, gồm sáu lần lặp ở σ = 0,050. Hai đợt sau có 128 trường hợp mỗi đợt. Gộp lần lặp rồi gộp hai mức nhiễu trong ảnh. Bootstrap 20.000 lần theo ảnh trong từng miền, lấy phân vị 2,5% và 97,5%. Mỗi đợt có tiêu chí riêng, chốt trước khi mở mẫu tương ứng.',10.35,14.9,end=461)
    par(474,'Chỉ xét ảnh RGB 256 × 256, hạ mẫu bicubic ×4, nhiễu Gaussian trắng và biết trước σ. Kết quả chưa chứng minh ưu thế khi nhiễu chưa biết, với dữ liệu cảm biến thật, hoặc khi so cùng thời gian trên nhiều phần cứng. DRUNet đòi hỏi thêm trọng số. Hệ số phổ và phép chiếu đã có tiền lệ. Tính mới của tổ hợp cần được đối chiếu tiếp.',10.35,14.9,end=542)
    h2(570,'Nguồn và mã đối chiếu')
    links=[
        ('01','Garber & Tirer, CVPR 2025','CM4IR, thiết lập SR và lịch bốn lần gọi','https://openaccess.thecvf.com/content/CVPR2025/papers/Garber_Zero-Shot_Image_Restoration_Using_Few-Step_Guidance_of_Consistency_Models_and_CVPR_2025_paper.pdf'),
        ('02','Phụ lục CM4IR, Bảng 5','Tham số theo bộ ảnh và mức nhiễu','https://openaccess.thecvf.com/content/CVPR2025/supplemental/Garber_Zero-Shot_Image_Restoration_CVPR_2025_supplemental.pdf'),
        ('03','Kawar và cộng sự, DDRM','Kiểm soát nhiễu theo giá trị kỳ dị','https://arxiv.org/abs/2201.11793'),
        ('04','Wang, Yu & Zhang, DDNM+','Tách không gian hàng và hạt nhân của A','https://arxiv.org/abs/2212.00490'),
        ('05','Zhang và cộng sự, DPIR','Trọng số DRUNet và đối chứng DPIR','https://arxiv.org/abs/2008.13751'),
        ('06','Gülle và cộng sự, PnP-CM','Mã toán tử và prior khuôn mặt','https://github.com/MerveGulle/PnP-CM')]
    for j,(i,n,t,url) in enumerate(links):
        y=595+j*24
        txt(L,y,i,9.4,'b',TEAL);txt(L+28,y,n,9.65,'b',BLUE,limit=193);txt(L+230,y,t,9.65,'r',INK,limit=U-230)
        c.linkURL(url,(L,H-y-3,RR,H-y+11),relative=0,thickness=0)
        line(L,y+7,RR,y+7)
    par(752,'Nhấn từng dòng nguồn để mở bài hoặc kho mã. Bộ nén kèm theo chứa kế hoạch, mã, bản ghi, số liệu từng ảnh, hướng dẫn chạy và báo cáo có thể dựng lại.',9.55,13.4,col=MUT,end=783)
    c.showPage()

def render():
    global c,E,B0,E2,B2
    E=load(A/'effects.json')
    B0=load(A/'primary.json')
    E2=load(ROOT/'followup'/'effects.json')
    B2=load(ROOT/'followup'/'primary.json')
    c=canvas.Canvas(str(RPT/'PaperA1.pdf'),pagesize=A4,pageCompression=1,invariant=1)
    c.setTitle('A1 | Phục hồi ảnh với bốn lần gọi mạng')
    c.setAuthor('SC203, nhóm 9')
    for page in (firstpage,secondpage,thirdpage,fourthpage,fifthpage,matchedpage,detailpage,amplitudepage,sixthpage):page()
    c.save()
def secondpage():
    head(2,'Thiết kế','Giữ thông tin đo, tách đường phản hồi',
         'Paper B cho thấy thay quan hệ giữa phép đo và lịch sử có thể đảo dấu sai số. A1 chỉ nhận một ảnh quan sát. Nó tách phần dữ liệu xác định được khỏi phần phải suy ra từ mô hình.')
    h2(162,'1   Giữ phản hồi có dấu ở phần phép đo bỏ mất')
    par(184,'Viết A = U S Vᵀ theo SVD rút gọn. P = VVᵀ chiếu lên không gian hàng và Q = I − P. Trong phần Q, A1 giữ cách đưa nhiễu trở lại của CM4IR. Trong phần P, mỗi bước cập nhật dùng một tổ hợp của dự đoán trước và ảnh đo nâng ngược. Không chèn thêm nhiễu mô phỏng trực tiếp vào P.',end=242)
    box(L,248,U,72,LIGHT)
    txt(L+14,273,'m = S⁻¹Uᵀy         qᵢ = 2σ / sᵢ         gᵢ = min(1, t / qᵢ)',13.8,'b',TEAL)
    txt(L+14,304,'u = Qh + V [(I − G) Vᵀx + Gm]',17,'t',INK)
    par(342,'x là ảnh dự đoán trước, h là bước phản hồi có dấu chưa áp dụng phép đo, t là mức nhiễu mà mạng nhận và G có đường chéo gᵢ. Hệ số 2 đổi thang cường độ [0,1] sang [−1,1]. Lần gọi đầu của mỗi chuỗi dùng trực tiếp m cho phần đo và nhiễu chiếu lên Q cho phần còn lại.',end=402)
    h2(424,'2   Vì sao chọn giới hạn theo từng hướng?')
    par(446,'Trong các ma trận G thỏa ||G diag(q)||₂ ≤ t, chọn ma trận gần I nhất theo chuẩn Frobenius. Mỗi cột thứ i có độ dài tối đa t/qᵢ. Điểm gần vectơ đơn vị thứ i nhất trong quả cầu đó là gᵢ lần vectơ đơn vị. Ghép các cột cho ma trận chéo thỏa ràng buộc, nên đây là nghiệm tối ưu duy nhất.',end=515)
    table(522,['Độ nhiễu σ','Hướng bị giới hạn ở bước cuối','G nhỏ nhất','G lớn nhất','Tỉ lệ phương sai'],[[a,b,g,h,k] for a,b,g,h,k in [('0,025','56,8%','0,578','1,000','76,6%'),('0,050','100%','0,391','0,805','38,2%')]], [77,191,76,70,100],rh=22.5,z=9.1)
    par(609,'Tỉ lệ so với phép nâng ngược đầy đủ, chỉ tính nhiễu đi trực tiếp từ phép đo ở lần cuối. Lịch sử đã phụ thuộc vào y. Không thể suy ra tỉ lệ giảm sai số ảnh đầu ra từ cột này.',9.5,13.6,col=MUT,end=648)
    h2(667,'3   Thay lần gọi đầu bằng bước sửa ở độ phân giải thấp')
    par(690,'A1 · 3+1 dùng ba mốc cuối trong lịch bốn bước. DRUNet ước lượng ảnh đo đã khử nhiễu z từ y. Sau lần giải mã cuối, đầu ra là ảnh đã hiệu chỉnh theo công thức dưới đây. Hệ số 0,65 được chọn trên tập phát triển. Biến thể A1 · 4 CM giữ cả bốn mốc và bỏ bước sửa.',end=746)
    box(L,750,U,31,GRAY)
    txt(L+13,772,'x cuối = clip [ x + 0,65 A† (z − Ax) ]',13.6,'b',INK)
    c.showPage()
def thirdpage():
    head(3,'Đối chứng','Chênh lệch đến từ bước nào?',
         'Cùng một ảnh quan sát, cùng trường nhiễu ngẫu nhiên ở các mốc tương ứng. Các hàng dùng chung kết quả trung gian khi có thể. Không điều chỉnh tham số sau khi mở tập kiểm tra.')
    h2(158,'Độ chính xác và chi phí')
    cost=load(A/'timing.json')['median_component_sum_ms']
    names=[('native','CM4IR mặc định','4 CM'),('loop_raw','A1 trước khi sửa','3 CM'),('late','Bỏ phản hồi cuối *','4 CM'),('scalar','Một hệ số chung','4 CM'),('split','A1 · 4 CM','4 CM'),
           ('dp4','DPIR bốn bước','4 DR lớn'),('pre','Đo đã khử nhiễu','3 CM + 1 DR'),('loop','A1 · 3+1','3 CM + 1 DR'),('native_post','CM4IR + sửa cuối','4 CM + 1 DR'),('split_post','A1 · 4 CM + sửa cuối','4 CM + 1 DR')]
    rows=[]
    for k,n,seq in names:
        result=eff(k)['result']
        rows.append([n,seq,val(result['psnr'],3),val(result['ssim'],4),val(result['lpips'],4),
                     val(result['clean']*1e3,2),val(cost[k]['median'],0) if k in cost else '—'])
    table(170,['Thiết lập','Lượt gọi','PSNR ↑','SSIM ↑','LPIPS ↓','RMSE ↓','ms'],rows,
          [138,90,62,62,64,57,43],high=[5,8],rh=20.6,z=9.05)
    par(414,'* Chỉ bỏ phần phản hồi đo được ở σ = 0,025. Với σ = 0,050 dùng CM4IR mặc định. RMSE đối với phép đo sạch nhân 1.000. DR là DRUNet ở 64 × 64, DR lớn ở 256 × 256. Mọi hàng tính cùng trung bình ba miền, LPIPS dùng VGG.',9.35,13.6,col=MUT,end=456)
    h2(481,'Tác động khi thay một thành phần')
    tests=[('split','scalar','Từng hướng so với một hệ số'),('split','late','Cả chuỗi so với quy tắc cũ'),('loop','pre','Đo gốc so với đo đã khử nhiễu'),
           ('loop','loop_raw','Thêm bước sửa cuối cho 3 CM'),('loop','split','A1 · 3+1 so với A1 · 4 CM'),
           ('split_post','native_post','Giữ chung DR, đổi phần CM')]
    table(494,['So sánh theo cặp','ΔPSNR','Khoảng 95%','ΔLPIPS','ΔSSIM'],
        [[n,d(diff(k,ref=r)[0]),ci(diff(k,ref=r)),d(diff(k,'lpips',r)[0],4),d(diff(k,'ssim',r)[0],4)] for k,r,n in tests],
        [202,61,117,69,65],rh=21.3,z=9.4)
    tm=cost['loop']['median'];tb=cost['native']['median']
    pct=(tm/tb-1)*100
    note(666,108,'Thời gian chạy trên RTX 4050 Laptop',
         f'Trung vị A1 · 3+1 là {val(tm,0)} ms so với {val(tb,0)} ms của CM4IR, thay đổi {d(pct,1)}%. Số liệu cộng các đoạn đã đồng bộ GPU khi mô hình ở sẵn trong bộ nhớ. Không tính đọc ảnh, đổi trọng số hay chấm điểm. Dấu gạch ngang chỉ các hàng không báo thời gian toàn quy trình. Hai mạng có chi phí khác nhau dù số lượt gọi bằng nhau.')
    c.showPage()

def fourthpage():
    head(4,'Kết quả từng ảnh','So sánh bốn phương pháp trên cùng ảnh',
         'Ba trường hợp minh họa dùng lượt đo đầu tiên. Điểm được tính trên toàn ảnh 256 × 256. Cột cuối lấy PSNR của từng phương pháp trừ PSNR của CM4IR mặc định.')
    with (A/'observations.csv').open(encoding='utf8') as f:
        obs=list(csv.DictReader(f))
    for j,(dom,idx,sigma) in enumerate([('bed',35,50),('cat',73,50),('bed',13,50)]):
        rows={r['method']:r for r in obs if r['domain']==dom and int(r['image'])==idx and int(r['sigma'])==sigma and int(r['draw'])==0}
        y=155+189*j
        tag='Gần trung vị' if j<2 else 'Mức giảm lớn nhất trong đợt này'
        h2(y,f"{DOM[dom]} #{idx}    ·    σ = {val(sigma/1000,3)}    ·    {tag}")
        data=[]
        for k,name in [('native','CM4IR'),('loop','A1 · 3+1'),('split','A1 · 4 CM'),('dp4','DPIR-4')]:
            r=rows[k]
            data.append([name,val(float(r['psnr']),3),val(float(r['lpips']),4),val(float(r['ssim']),4),
                         d(float(r['psnr'])-float(rows['native']['psnr']),3)])
        table(y+16,['Phương pháp','PSNR (dB)','LPIPS','SSIM','ΔPSNR (dB)'],data,[135,89,83,87,102],high=(2,),rh=25)
    par(718,'Hai bảng đầu dùng ảnh gần trung vị ΔPSNR của A1 · 3+1 trong từng miền LSUN ở σ = 0,050. Bảng cuối dùng trường hợp có ΔPSNR thấp nhất trong hai miền và hai mức nhiễu của đợt 1. Nhóm chọn các ví dụ sau khi đánh giá để giải thích kết quả.',9.65,14,col=MUT,end=779)
    c.showPage()

def fifthpage():
    head(5,'Phân tích sai số','Lợi ích và giới hạn của bước sửa cuối',
        'Phân tích bổ sung sử dụng các số đã lưu. Ảnh sạch chỉ phục vụ đánh giá. Không có ảnh sạch, lần chụp thứ hai hay nhiễu thật đã biết trong đầu vào của bộ giải.')
    h2(158,'Sai số nằm ở đâu?')
    def data(t,s=0):
        q=eff('loop',s=s,t=t)
        return [DOM.get(t,'Trung bình') if not s else 'σ = '+val(s/1000,3)]+[d(q['diff'][k][0]*1e6,1) for k in ['row','null','mse']]+[d(q['diff']['clean'][0]*1e3,2)]
    table(172,['Miền ảnh','Phần đo được','Phần còn lại','Toàn ảnh','ΔRMSE sạch'],[data(t) for t in GROUPS]+[data('macro'),data('macro',25),data('macro',50)],[105,108,97,86,104],rh=21.3,z=9.7,high=[4])
    par(340,'A1 · 3+1 trừ CM4IR. Ba cột giữa là ΔMSE nhân một triệu. Cột cuối là ΔRMSE với phép đo sạch nhân 1.000. Khoảng 90% mức giảm MSE trung bình nằm ở phần đo được. Khi σ = 0,050, sai số phần còn lại tăng nhẹ và ΔLPIPS trung bình gần 0 (+0,00007).',9.65,14,col=MUT,end=382)
    h2(407,'Khi nào dịch chuyển ảnh về phía DRUNet có ích?')
    par(429,'Gọi e là sai số trước bước sửa, u = A†(z − Ax) và b là hệ số sửa. Trước khi cắt ngưỡng, thay đổi MSE là đa thức chính xác theo b. Tích chéo cho biết hướng sửa có thuận lợi hay không.',end=466)
    box(L,472,U,39,LIGHT)
    txt(L+14,498,'ΔMSE(b) = [2b (Pe)ᵀu + b² uᵀu] / n',16.1,'t',INK)
    par(532,'n là số phần tử ảnh. Vì u nằm trong không gian hàng, phần sai số ở Q không tác động trực tiếp. Cắt về miền hợp lệ không thể làm tăng khoảng cách đến ảnh sạch. Khi vế phải âm, bước sửa chắc chắn giảm MSE.',10.3,15,end=578)
    g=load(A/'diagnostics.json')
    rows=[[n,str(g[k]['safe_pairs'])+'/134',str(g[k]['better_pairs'])+'/134',val(g[k]['oracle_optimum']['0']['macro'],3)] for n,k in [('CM4IR + sửa cuối','native'),('A1 · 4 CM + sửa cuối','split')]]
    table(587,['Biến thể năm lượt','Cận âm','Giảm thực','b tối ưu trung bình'],rows,[168,89,93,146],rh=22,z=9.4)
    par(672,'Đây là hai đối chứng năm lượt gọi có lưu đầy đủ tích chéo. Hệ số tối ưu được lấy riêng từng ảnh trong [0,1] bằng ảnh chuẩn trước cắt ngưỡng. Con số đó không phải tham số có thể dùng khi triển khai. Các lượt đo lặp không độc lập.',9.45,13.6,col=MUT,end=716)
    low,high=g['loo_psnr_range']
    par(737,f"Khi bỏ từng ảnh, mức tăng PSNR chính dao động từ {val(low)} đến {val(high)} dB. Với sáu ảnh có thêm một lần đo ở nhiễu cao, chênh lệch tuyệt đối trung bình giữa hai mức tăng là {val(g['repeat_pair_mean_abs_change'])} dB.",10.25,14.6,end=778)
    c.showPage()

def ls(a='loop',b='plain3',s=0,t='macro'):
    return E2[f'{s}_{t}_{a}-vs-{b}']

def matchedpage():
    head(6,'Đợt 2    /    Cùng bộ trọng số','Khi cả hai bên đều dùng DRUNet',
        '32 phòng ngủ và 32 ảnh mèo khác đợt 1. Đối chứng dùng cách cập nhật gốc trên ba mốc cuối của CM4IR. Cả hai bên đều sửa đầu ra bằng cùng DRUNet và hệ số 0,65. Chỉ khác cách khởi tạo và cập nhật trong ba lượt CM.')
    e=ls()
    h2(168,'A1 · 3+1 trừ đối chứng cùng ba mốc và một lần khử nhiễu')
    rows=[]
    for n,t,s in [('Phòng ngủ','bed',0),('Mèo','cat',0),('Hai miền','macro',0),('σ = 0,025','macro',25),('σ = 0,050','macro',50)]:
        r=ls(s=s,t=t)
        p=r['diff']['psnr'];q=r['diff']['lpips']
        rows.append([n,d(p[0]),ci(p),d(q[0],4),ci(q,4),str(r['wins'])+'/'+str(r['images'])])
    table(180,['Nhóm','ΔPSNR','Khoảng 95%','ΔLPIPS','Khoảng 95%','Thắng'],rows,[85,61,106,62,141,55],high=[3],z=9.25,rh=22)
    par(330,'Hai dòng cuối tách theo độ nhiễu, mỗi dòng gồm lại cùng 64 ảnh. Thắng tính theo PSNR. Hàng hai miền là phép so sánh chính đã chốt riêng trước khi mở đợt 2.',9.55,13.6,col=MUT,end=363)
    ok=B2['joint']
    title='Đạt tiêu chí riêng của đợt 2' if ok else 'Chưa đạt đủ tiêu chí của đợt 2'
    fail=', '.join(n for k,n in [('practical','mức tăng PSNR'),('positive','cận dưới PSNR'),('lpips','cận trên LPIPS')] if not B2['rules'][k])
    note(374,81,title,'Cần tăng ít nhất 0,05 dB, cận dưới PSNR dương và cận trên ΔLPIPS dưới +0,003. '+(f"Cả PSNR và LPIPS đều tốt lên trên {e['both']}/64 ảnh. Đây là kiểm tra tác dụng của toàn bộ cách cập nhật khi cùng dùng mạng phụ." if ok else 'Điều kiện chưa đạt gồm '+fail+'. Các đối chứng bên dưới được giữ lại bất kể kết quả.'),LIGHT if ok else SAND)
    h2(485,'Đặt kết quả cạnh hai cấu hình CM4IR trên cùng 64 ảnh LSUN')
    cost=load(ROOT/'followup'/'timing.json')['ms']
    names=[('native','CM4IR mặc định'),('delta','CM4IR với δ ở Bảng 5'),('plain3','Cập nhật gốc · 3+1'),('loop','A1 · 3+1'),
           ('native_post','CM4IR + sửa cuối'),('delta_post','CM4IR với δ + sửa cuối')]
    rows=[]
    for k,n in names:
        r=e['result'] if k=='loop' else ls(b=k)['control']
        rows.append([n,'4+1' if k.endswith('_post') else ('3+1' if k in ['loop','plain3'] else '4+0'),
                    val(r['psnr'],3),val(r['lpips'],4),val(r['ssim'],4),val(cost[k][0],0)])
    table(498,['Phương pháp','CM + DR','PSNR ↑','LPIPS ↓','SSIM ↑','ms'],rows,[165,67,73,75,71,58],high=[4],rh=22,z=9.35)
    par(672,'δ là độ lệch thời gian theo phụ lục CM4IR, dùng kiểu chèn 0 trong mã phát hành. Hai hàng cuối có thêm một lần gọi mạng. Mỗi phương pháp dùng đúng ảnh và nhiễu của từng trường hợp. Không đối chiếu điểm tuyệt đối giữa hai đợt.',9.55,13.6,col=MUT,end=716)
    q=ls(b='delta')['diff']
    par(739,f"Với cùng bốn lần gọi, A1 · 3+1 so với CM4IR có δ đạt ΔPSNR {d(q['psnr'][0])} dB và ΔLPIPS {d(q['lpips'][0],4)}. Đây là đối chiếu bổ sung trên LSUN, chưa phải kết quả đủ 300 ảnh mỗi bộ.",10.35,14.6,end=779)
    c.showPage()

def detailpage():
    head(7,'Đợt 2    /    Kiểm tra cơ chế','Đổi riêng phản hồi ở lượt cuối',
        'Giữ hai lượt đầu, phép đo và bước sửa cuối. Thử cộng lại phần phản hồi đo được của CM4IR, rồi đảo dấu phần này. Hai phép can thiệp đều dùng ba lượt CM và một lượt DRUNet.')
    h2(158,'Tách phần phản hồi đo được khỏi phần còn lại')
    pairs=[('loop','feedback','A1 trừ bản cộng lại phản hồi'),('loop','flipped','A1 trừ bản đảo dấu'),('loop','common','A1 trừ bản một hệ số chung'),
           ('loop','loop_raw','A1 trừ đầu ra trước bước sửa')]
    def table2(y,pairs):
        out=[]
        for a,b,n in pairs:
            e=ls(a,b);p=e['diff']['psnr'];q=e['diff']['lpips']
            out.append([n,d(p[0],4),ci(p,4),d(q[0],4),str(e['both'])+'/64'])
        table(y,['So sánh theo cặp','ΔPSNR','Khoảng 95%','ΔLPIPS','Cả hai tốt'],out,[218,58,109,69,62],rh=22.5,z=9.3)
    table2(172,pairs)
    h=load(ROOT/'followup'/'timing.json')
    par(305,f"Cột cuối đếm ảnh vừa tăng PSNR vừa giảm LPIPS. Dòng cuối dùng đầu ra trước khi thêm DRUNet làm mốc. Áp dụng cận ở trang 5 trực tiếp trên nhánh 3+1, cận âm ở {h['safe']}/128 trường hợp. MSE thực giảm ở {h['better']}/128 trường hợp.",9.8,14.1,col=MUT,end=355)
    h2(376,'Có thể dùng lại chi tiết từ các dự đoán trước không?')
    par(397,'Thử giữ phần đo đã sửa và trộn phần Q của hai dự đoán cuối theo tỉ lệ 85% và 15%. So sánh trộn trực tiếp, chuẩn hóa năng lượng toàn ảnh và chuẩn hóa cục bộ theo cửa sổ 15 × 15. Sau nhân hệ số cục bộ, chiếu về Q lần nữa để giữ phần đo trước khi cắt ngưỡng.',10.4,14.8,end=454)
    table2(463,[('free','loop','Trộn trực tiếp trừ A1'),('norm','loop','Chuẩn hóa toàn ảnh trừ A1'),
       ('local','loop','Chuẩn hóa cục bộ trừ A1'),('texture','loop','Trộn cả ba lượt trừ A1'),
       ('accuracy','loop','Ngoại suy từ ba lượt trừ A1'),('q_more','loop','Tăng biên độ Q 15% trừ A1')])
    par(641,'Các kết quả trên mang tính mô tả. Hai cấu hình ba lượt dùng trọng số theo thứ tự cũ đến mới là (0,15 | 0,35 | 0,50) và (−0,05 | 0,30 | 0,75). Tất cả dùng lại đầu ra đã có. Chưa hiệu chỉnh cho nhiều so sánh.',9.55,13.8,col=MUT,end=683)
    q=ls('local','loop')['diff']
    note(704,77,'Phát hiện ngoài dự kiến',
        f"Bản chuẩn hóa cục bộ đạt ΔPSNR {d(q['psnr'][0])} dB và ΔLPIPS {d(q['lpips'][0],4)} so với A1 · 3+1. Tăng biên độ Q đơn giản lại tốt hơn cả hai điểm ở 45/64 ảnh. Trang 8 kiểm tra lại trên mẫu khác.")
    c.showPage()

def amplitudepage():
    folder=ROOT/'amplitude'
    E3=load(folder/'effects.json')
    B3=load(folder/'primary.json')
    cert=load(folder/'diagnostics.json')
    head(8,'Đợt 3    /    Kiểm tra lại','Tăng 15% biên độ có giúp ích?',
         'Giữ nguyên hệ số đã thử ở đợt 2. Dùng thêm 32 ảnh phòng ngủ và 32 ảnh mèo. Cộng 0,15 Qx ngay trước khi cắt ngưỡng. Áp dụng cùng cách tăng cho CM4IR có δ. Không gọi thêm mạng.')
    def q(pair,s=0,t='macro'):return E3[f'{s}_{t}_{pair}']
    h2(157,'Mức thay đổi trên 64 ảnh LSUN khác hai đợt trước')
    rows=[]
    for label,k in [('A1 tăng Q trừ A1','boost-vs-loop'),('CM4IR δ tăng Q trừ CM4IR δ','delta_boost-vs-delta'),
       ('Hai bản cùng tăng Q, A1 trừ CM4IR δ','boost-vs-delta_boost'),('A1 tăng Q trừ CM4IR δ','boost-vs-delta'),
       ('A1 trừ CM4IR δ','loop-vs-delta'),('Tăng Q sau cắt ngưỡng trừ A1','after-vs-loop')]:
        v=q(k)
        p=v['diff']['psnr']
        rows.append([label,d(p[0]),ci(p),d(v['diff']['lpips'][0],4),str(v['both'])+'/64'])
    table(171,['Cặp phương pháp','ΔPSNR','Khoảng 95%','ΔLPIPS','Cả hai tốt'],rows,
          [215,61,106,67,62],rh=22.5,z=9.15,high=[1])
    e=q('boost-vs-loop')
    z=e['diff']['lpips']
    ok=B3['joint']
    note(346,82,'Lặp lại được lợi ích trên cả hai chỉ số' if ok else 'Chưa lặp lại được đồng thời cả hai lợi ích',
         f"Tiêu chí cho dòng đầu là PSNR tăng ít nhất 0,01 dB, cận dưới dương và cận trên ΔLPIPS âm. Khoảng 95% của ΔLPIPS là {ci(z,4)}. Cột cuối đếm số ảnh vừa tăng PSNR vừa giảm LPIPS. Các hàng còn lại mang tính mô tả.",LIGHT if ok else SAND)
    h2(455,'Khi nào tăng biên độ đúng hướng?')
    par(476,'Gọi c là ảnh trước cắt ngưỡng, v = Qx và e = c − ảnh chuẩn. Tăng v theo hệ số a làm thay đổi sai số bình phương trung bình theo công thức dưới đây, với n là số phần tử ảnh.',10.4,14.6,end=508)
    box(L,510,U,39,GRAY)
    txt(L+12,536,'ΔMSE(a) = (2a eᵀv + a² vᵀv) / n',16,'t',INK)
    par(570,'Nếu c và x có cùng phần Q, trước khi cắt ngưỡng, tăng 15% có lợi khi tích vô hướng của chi tiết thật và v lớn hơn 1,075 lần năng lượng v. Để so với ảnh gốc đã cắt ngưỡng, cần trừ thêm lợi ích mà bước cắt ban đầu đã mang lại.',10.3,14.8,end=619)
    rows=[]
    for name,k in [('A1 · 3+1','loop'),('CM4IR có δ','delta')]:
        v=cert[k+'_macro']
        rows.append([name,str(v['pre_improved'])+'/128',str(v['certified'])+'/128',str(v['improved'])+'/128',val(v['median']['multiplier'],3)])
    table(628,['Mốc ban đầu','Trước cắt','Cận bảo đảm','Thực giảm','Hệ số trung vị'],rows,[141,84,98,83,105],rh=21.2,z=9.25)
    par(711,'Đếm số lần giảm MSE. Hệ số trung vị dùng ảnh chuẩn để giải thích sau thí nghiệm. Khi tăng Q, SSIM của A1 giảm 0,0012. So với CM4IR có δ cũng tăng Q, LPIPS của A1 tốt hơn 0,0140 nhưng khoảng 95% của ΔPSNR chứa 0. Chưa thể kết luận A1 thắng PSNR ở phép so sánh này.',9.65,13.9,col=MUT,end=780)
    c.showPage()

if __name__=='__main__':render()


