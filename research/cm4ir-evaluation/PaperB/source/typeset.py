"""Render a working PDF and editable Markdown from the same manuscript text."""
from pathlib import Path
import json,os,re,html
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
P=Path(__file__).resolve().parents[1]
OUT=P/'manuscript'
OUT.mkdir(exist_ok=True)
navy='#172e44'; ink='#1e2c37';teal='#006c68'; muted='#475e70';red='#a34220';grey='#d5dee3'
font=Path(os.environ.get('WINDIR',str(Path.home()/'Windows')))/'Fonts'
for n,k in [('Ser','times'),('Bold','timesbd'),('It','timesi'),('Sans','arial'),('Head','arialbd')]:
    pdfmetrics.registerFont(TTFont(n,str(font/(k+'.ttf'))))
pdfmetrics.registerFontFamily('Ser',normal='Ser',bold='Bold',italic='It',boldItalic='Bold')
W,H=A4;M=50;L=W-2*M
class Article:
    def __init__(self,name='PaperB_Development'):
        self.name=name
        self.doc=canvas.Canvas(str(OUT/(name+'.pdf')),pagesize=A4)
        self.doc.setAuthor('SC203 Group 9 | Working draft')
        self.doc.setTitle('When does measurement noise reach the final reconstruction?')
        self.i=0;self.md=[]
    def rule(self,x1,x2,y,col=grey,w=.5):
        self.doc.setStrokeColor(HexColor(col));self.doc.setLineWidth(w);self.doc.line(x1,y,x2,y)
    def at(self,x,y,s,face='Sans',size=9,col=ink,align='left'):
        assert all(ord(z) in pdfmetrics.getFont(face).face.charWidths for z in str(s)),(s,face)
        self.doc.setFont(face,size);self.doc.setFillColor(HexColor(col))
        getattr(self.doc,dict(left='drawString',right='drawRightString',center='drawCentredString')[align])(x,y,str(s))
    def end(self):
        print('page',self.i,'body bottom',round(self.y,2))
        self.rule(M,W-M,40)
        self.at(M,25,'SC203    /    GROUP 9                                      DEVELOPMENT STUDY     •     29 DEC 2026','Head',7.7,muted)
        self.at(W-M,25,'%02d'%self.i,'Head',9,teal,'right')
        self.doc.showPage()
    def page(self,running):
        if self.i:self.end()
        self.i+=1
        self.at(M,H-37,'PAPER B     /     IMAGE RESTORATION','Head',8.4,teal)
        self.at(W-M,H-37,running.upper(),'Head',8.4,muted,'right')
        self.rule(M,W-M,H-47,navy,1)
        self.y=H-64
    def p(self,s,face='Ser',size=11.6,leading=15.2,color=ink,gap=8,style='',inset=0):
        absent=[z for z in str(s) if ord(z) not in pdfmetrics.getFont(face).face.charWidths]
        if absent:print('missing glyph',face,absent)
        self.md.extend([style+s,''])
        code=html.escape(s,quote=False)
        code=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',code)
        v=Paragraph(code,ParagraphStyle('p',fontName=face,fontSize=size,leading=leading,textColor=HexColor(color),splitLongWords=False))
        _,h=v.wrap(L-2*inset,1000)
        self.y-=h
        v.drawOn(self.doc,M+inset,self.y)
        self.y-=gap
    def heading(self,s):self.p(s,'Bold',21.8,25,navy,11,'## ')
    def h(self,s):
        self.y-=4
        self.p(s,'Head',11.2,14,teal,4,'### ')
    def eq(self,s):
        self.p(s,'It',12.5,16,navy,8,'> ',13)
    def cap(self,s):
        self.p(s,'Sans',9,12,muted,10)
    def ref(self,n,s,url):
        self.md.extend([f'{n}. [{s}]({url})',''])
        t=Paragraph(f'[{n}]  {html.escape(s)}   <link href="{url}" color="{teal}">arXiv {url.split("/")[-1]}</link>',
                    ParagraphStyle('ref',fontName='Ser',fontSize=10.4,leading=12.7,textColor=HexColor(ink),leftIndent=17,firstLineIndent=-17))
        _,h=t.wrap(L,700);self.y-=h;t.drawOn(self.doc,M,self.y);self.y-=4
    def table(self,titles,rows,widths,tag=1,size=9.1,d=18):
        assert len(titles)==len(widths)
        lengths=[L*v/sum(widths) for v in widths]
        self.rule(M,W-M,self.y,navy,1)
        for i,row in enumerate([titles]+rows):
            assert len(row)==len(titles)
            self.md.append('| '+' | '.join(map(str,row))+' |')
            if i==0:self.md.append('| '+' | '.join(['---']*len(row))+' |')
            x=M
            for j,(s,w) in enumerate(zip(row,lengths)):
                face='Head' if not i else 'Sans'
                size1=size-.45 if not i else size
                if pdfmetrics.stringWidth(str(s),face,size1)>w-7:print('width warning',str(s),w,pdfmetrics.stringWidth(str(s),face,size1))
                self.at(x+4 if j<tag else x+w-4,self.y-d*.69,s,face,size1,navy if i==0 else ink,'left' if j<tag else 'right')
                x+=w
            self.y-=d;self.rule(M,W-M,self.y,navy if not i or i==len(rows) else grey,.55 if not i or i==len(rows) else .32)
        self.md.append('')
        self.y-=8
    def fig(self,name,alt):
        img=ImageReader(str(OUT/name))
        w,h=img.getSize();h*=L/w
        self.y-=h;self.doc.drawImage(img,M,self.y,width=L,height=h)
        self.y-=4; self.md.extend([f'![{alt}]({name})',''])
    def finish(self):
        self.end();self.doc.save()
        (OUT/(self.name+'.md')).write_text('\n'.join(self.md),encoding='utf8')

