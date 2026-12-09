from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR

ROOT=Path(__file__).parent
W,H=1600,900
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOLD='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
C={'ink':'172B46','muted':'65758A','blue':'2362D2','teal':'078A94','pale':'EDF3FC','mint':'EAF7F5','line':'DCE4EE','white':'FFFFFF'}
prs=Presentation(); prs.slide_width=Inches(16); prs.slide_height=Inches(9)
images=[]; notes=[]
def rgb(x): return RGBColor.from_string(C.get(x,x))
def start(n,title,sub=''):
 global sl,im,d
 sl=prs.slides.add_slide(prs.slide_layouts[6]); im=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(im)
 text(70,38,'ORBIT  /  GROUP MEETING',18,'muted')
 text(70,92,title,42,'ink',True)
 if sub:text(72,156,sub,23,'muted')
 line(70,827,1530,827,'line',1)
 text(70,845,'Whole-program joint optimization',16,'muted'); text(1405,843,f'{n:02d} / 07',18,'muted')
def rect(x,y,w,h,fill='pale',stroke=None,r=18):
 d.rounded_rectangle((x,y,x+w,y+h),radius=r,fill='#'+C.get(fill,fill),outline='#'+C.get(stroke,stroke) if stroke else None,width=2)
 sh=sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x/100),Inches(y/100),Inches(w/100),Inches(h/100)); sh.fill.solid();sh.fill.fore_color.rgb=rgb(fill)
 sh.line.fill.background() if not stroke else None
 if stroke:sh.line.color.rgb=rgb(stroke)
 sh.adjustments[0]=.12
 return sh
def text(x,y,s,size=26,color='ink',bold=False,w=1440,h=None):
 f=ImageFont.truetype(BOLD if bold else FONT,size)
 d.multiline_text((x,y),s,font=f,fill='#'+C.get(color,color),spacing=int(size*.35))
 w=min(w,W-x-35)
 box=sl.shapes.add_textbox(Inches(x/100),Inches(y/100),Inches(w/100),Inches((h or (s.count('\n')+1)*size*1.5+12)/100))
 tf=box.text_frame;tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False
 for i,ln in enumerate(s.split('\n')):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=ln;p.font.name='Noto Sans CJK SC';p.font.size=Pt(size*.72);p.font.bold=bold;p.font.color.rgb=rgb(color);p.space_after=Pt(size*.25)
 return box
def line(x1,y1,x2,y2,color='blue',width=3,arrow=False):
 d.line((x1,y1,x2,y2),fill='#'+C.get(color,color),width=width)
 sh=sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1/100),Inches(y1/100),Inches(x2/100),Inches(y2/100));sh.line.color.rgb=rgb(color);sh.line.width=Pt(width*.72)
 if arrow:
  import math
  a=math.atan2(y2-y1,x2-x1);L=14
  for off in (-.5,.5):line(x2,y2,x2-L*math.cos(a+off),y2-L*math.sin(a+off),color,width)
def node(x,y,label,w=180,h=80,fill='pale'):
 rect(x,y,w,h,fill);text(x+24,y+18,label,28,'ink',True,w=w-35)
def finish(note):
 sl.notes_slide.notes_text_frame.text=note
 notes.append(note);images.append(im); im.save(ROOT/f'slide-{len(images):02d}.png')

start(1,'ORBIT：程序结构与数据组织的联合优化')
text(74,245,'同一个 program，\n如何找到更好的整体执行方案？',54,'ink',True)
rect(74,455,1450,130,'pale')
text(110,482,'计算如何组织    ×    数据如何组织    ×    资源如何编排',36,'blue',True)
text(76,657,'面向异构层级数据流架构',30,'ink')
text(76,708,'Taskflow 作为共同表示 · Amoeba / NPU 作为目标后端',25,'muted')
text(1280,745,'2026.11.05',23,'muted')
finish('今天讨论 ORBIT 的下一步抽象：以整个 program 为对象，联合优化计算结构、数据组织和执行安排。NPU 是验证这些选择的一个后端，项目主线仍是完整程序的联合搜索。')

start(2,'扩展原 ORBIT 主干：把数据组织纳入搜索','从任务结构与资源编排，走向计算与数据的联合选择')
for x,title,body,col in [(75,'程序结构','tiling / K-tiling\nfusion / fission','pale'),(575,'资源与调度','shape / replica\ntemporal scheduling','pale'),(1075,'数据组织','layout / residency\nsharing / transfer','mint')]:
 rect(x,250,450,300,col);text(x+30,282,title,34,'teal' if col=='mint' else 'blue',True);text(x+30,370,body,27)
text(1220,210,'新增搜索维度',22,'teal',True)
line(300,550,300,620,'line');line(800,550,800,620,'line');line(1300,550,1300,620,'line');line(300,620,1300,620,'line')
rect(265,655,1070,95,'pale');text(312,679,'候选 = 程序图 + 资源配置 + 数据组织 + 调度',31,'blue',True)
finish('原有的 shape、temporal、replica、tiling、fusion 和 fission 都保留。新增数据组织选择，与这些维度一起搜索；例如更小的分块可能使更长的驻留成为可行方案。')

start(3,'共同表示：Task–Dependency–Data','计算图保持简洁，数据对象连接多个使用者')
node(160,300,'Task A');node(690,260,'Task B');node(690,450,'Task C')
line(340,340,610,340,arrow=True);line(610,340,610,300);line(610,300,690,300,arrow=True);line(610,340,610,490);line(610,490,690,490,arrow=True)
text(390,280,'Dependency',22,'blue')
rect(170,600,710,125,'mint');text(205,620,'Data X',28,'teal',True);text(205,665,'区域 / 版本 / layout / 副本 / 驻留',25)
line(500,365,500,600,'teal',2)
for y,title,body in [(260,'Task','计算 body 与结构变换'),(410,'Dependency','先后关系与数据交付需求'),(560,'Data','逻辑数据及其物理实现')]:
 text(1010,y,title,31,'blue' if title!='Data' else 'teal',True);text(1010,y+53,body,24)
finish('Task 表示计算，dependency 表示执行或数据交付需要满足的关系。Data 独立描述区域、版本、布局与物理副本，多条边可以共享同一个副本，避免重复计算容量和搬运。')

start(4,'同一程序，可以有不同的数据实现','A 产生 X，B 与 C 消费 X；任务关系不变，数据组织可以变化')
rect(75,235,700,450,'pale');rect(825,235,700,450,'mint')
text(110,265,'方案 A：共享一份',32,'blue',True);text(860,265,'方案 B：各有副本',32,'teal',True)
node(120,390,'X',110,75,'white');node(320,390,'共享 SRAM',220,75,'white');node(615,345,'B',90,70,'white');node(615,465,'C',90,70,'white')
line(230,427,320,427,arrow=True);line(540,427,580,427);line(580,427,580,380);line(580,380,615,380,arrow=True);line(580,427,580,500);line(580,500,615,500,arrow=True)
node(865,390,'X',95,75,'white');node(1050,345,'局部 X1 → B',390,70,'white');node(1050,465,'局部 X2 → C',390,70,'white')
line(960,427,1000,427,'teal');line(1000,427,1000,380,'teal');line(1000,380,1050,380,'teal',arrow=True);line(1000,427,1000,500,'teal');line(1000,500,1050,500,'teal',arrow=True)
text(110,585,'较少副本 · 共享访问资源',25);text(860,585,'局部访问 · 更多容量与分发',25)
text(165,735,'选择取决于：任务并行度、容量、通信争用与数据生命周期',29,'ink',True)
finish('共享副本和局部复制都可能合理：前者减少副本与重复搬运，后者可能改善局部访问和并行性。搜索必须结合任务结构、驻留周期和资源争用，判断完整程序更适合哪种实现。')

start(5,'分层架构与异构执行区域','资源模型描述机器；区域 mapping 决定在哪里执行')
rect(75,230,710,510,'pale');text(110,260,'架构资源',31,'blue',True)
node(265,335,'系统内存',260,75,'white');node(265,460,'共享 SRAM',260,75,'white');node(115,610,'Core + Local',290,75,'white');node(455,610,'Core + Local',290,75,'white')
line(395,410,395,460,arrow=True);text(425,418,'DMA',19,'muted');line(395,535,395,570);line(260,570,600,570);line(260,570,260,610,arrow=True);line(600,570,600,610,arrow=True)
text(875,260,'完整程序的区域划分',31,'teal',True)
node(880,345,'Host 区域',250,80,'mint');node(1230,345,'SDA 区域',270,80,'pale');line(1130,385,1230,385,arrow=True)
text(895,470,'一次区域调用 → 一次提交事件',26,'ink',True)
text(895,525,'多个输入边共享 launch 开销',25,'muted')
rect(880,610,620,100,'mint');text(910,638,'后端：Amoeba  /  NPU → AIR',29,'teal',True)
finish('架构包含计算、存储与通信资源，层级和连接关系分别描述。程序可以划为 host 和 SDA 区域；launch 绑定一次区域调用，而不是对每条输入边重复收费。')

start(6,'联合搜索：生成方案，再评价完整执行','局部成本来自后端；完整时间由资源约束下的调度决定')
for x,label in [(80,'选择候选'),(465,'联合变换'),(850,'物化与检查'),(1235,'完整图评价')]:node(x,260,label,285,85)
for x in [365,750,1135]:line(x,302,x+100,302,arrow=True)
line(1378,345,1378,400);line(1378,400,220,400);line(220,400,220,345,arrow=True)
text(610,415,'反馈评分，继续搜索',25,'blue')
for x,title,body,col in [(80,'计算模型','保留 CGRA ML\n数量、形状、任务特征','pale'),(575,'通信模型','副本、路径、传输\n容量与共享资源','mint'),(1070,'资源调度','依赖、争用与重叠\n区域提交与完成','pale')]:
 rect(x,515,450,190,col);text(x+28,538,title,29,'teal' if col=='mint' else 'blue',True);text(x+28,595,body,25)
text(285,752,'整体 latency ≠ 独立 node / edge latency 的简单相加',28,'ink',True)
finish('新增数据组织动作进入原来的联合搜索循环，不另起一个 NPU 搜索器。计算可以继续用现有 CGRA ML 模型，通信模型提供搬运成本，调度再结合依赖、资源争用与重叠预测完整时间。')

start(7,'已有基础与下一步研究问题','从可执行的共同表示，走向可解释的联合搜索收益')
rect(75,240,690,360,'pale');rect(815,240,710,360,'mint')
text(110,275,'已有基础',33,'blue',True);text(110,345,'公共副本与生命周期\n驻留 × 分块的联合搜索\n直接 AIR → NPU 执行闭环',28)
text(850,275,'下一步',33,'teal',True);text(850,345,'Profiling：时间到底花在哪里？\n补齐资源与通信成本\n联合搜索 vs. 分阶段优化',28)
rect(75,650,1450,115,'white','line')
text(110,674,'核心问题：结构与数据组织相互影响时，\n联合搜索能否找到阶段式优化错过的执行方案？',30,'ink',True)
finish('已有实现验证了公共副本、驻留搜索和 NPU 执行的可行性，但降低计划搬运量尚未形成显著延迟收益。下一步先 profiling，再用只搜结构、只搜数据、阶段式和联合搜索的比较，验证结构与数据耦合的价值。')

prs.save(ROOT/'ORBIT-group-meeting-2026-11-05.pptx')
images[0].save(ROOT/'ORBIT-group-meeting-2026-11-05.pdf',save_all=True,append_images=images[1:],resolution=100)
thumb=Image.new('RGB',(1200,4*350),'#e7ecf1')
for i,img in enumerate(images):
 p=img.resize((584,329));thumb.paste(p,(8+(i%2)*600,8+(i//2)*350))
thumb.save(ROOT/'overview.png')
(ROOT/'speaker-notes.md').write_text('# ORBIT 组会讲稿 · 2026-11-05\n\n'+'\n\n'.join(f'## {i+1}\n\n{n}' for i,n in enumerate(notes))+'\n',encoding='utf8')
(ROOT/'README.md').write_text('''# ORBIT group meeting — 2026-11-05

- `ORBIT-group-meeting-2026-11-05.pptx`: editable 16:9 slides, with speaker notes.
- `ORBIT-group-meeting-2026-11-05.pdf`: PDF made from the same-source PNG previews; not a PowerPoint/Office render.
- `overview.png`, `slide-01.png` … `slide-07.png`: preview images.
- `speaker-notes.md`: short Chinese speaking notes.
- `build_slides.py`: shared layout source (python-pptx and Pillow).

The deck distinguishes the proposed high-level framework from the v8 implementation baseline. Source context: repository `agents.md` (including v8 acceptance), and the user's latest Task–Dependency–Data proposal. No hardware experiments were performed for this deck.

Regenerate: install `python-pptx` and `Pillow`, then run `python build_slides.py`.
''',encoding='utf8')
print('created',len(prs.slides),'slides')
