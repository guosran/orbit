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
 text(70,92,title,38,'ink',True)
 if sub:text(72,156,sub,23,'muted')
 line(70,827,1530,827,'line',1)
 text(70,845,'Whole-program joint optimization',16,'muted'); text(1405,843,f'{n:02d} / 08',18,'muted')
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
 rect(x,y,w,h,fill);text(x+20,y+18,label,25,'ink',True,w=w-35)
def finish(note):
 sl.notes_slide.notes_text_frame.text=note
 notes.append(note);images.append(im); im.save(ROOT/f'slide-en-{len(images):02d}.png')

start(1,'ORBIT: Joint Optimization of Structure and Data')
text(74,245,'One program.\nMany ways to execute it.',54,'ink',True)
rect(74,455,1450,130,'pale')
text(110,482,'Program structure   ×   Data organization   ×   Resource mapping',32,'blue',True)
text(76,657,'Target: heterogeneous, hierarchical dataflow architectures',30,'ink')
text(76,708,'Taskflow as the common representation · Amoeba / NPU as backends',25,'muted')
text(1280,745,'2026.11.05',23,'muted')
finish('ORBIT optimizes an entire program rather than a single operator. The goal is to jointly choose computation structure, data organization, and resource mapping; NPU execution is one backend validation path.')

start(2,'Extend ORBIT: Make Data Organization Searchable','Joint decisions over program structure, resource allocation, and data organization')
for x,title,body,col in [(75,'Program structure','tiling / K-tiling\nfusion / fission','pale'),(575,'Resources & schedule','shape / replica\ntemporal scheduling','pale'),(1075,'Data organization','layout / residency\nsharing / transfer','mint')]:
 rect(x,250,450,300,col);text(x+30,282,title,30,'teal' if col=='mint' else 'blue',True);text(x+30,370,body,27)
text(1220,210,'New search dimension',22,'teal',True)
line(300,550,300,620,'line');line(800,550,800,620,'line');line(1300,550,1300,620,'line');line(300,620,1300,620,'line')
rect(265,655,1070,95,'pale');text(312,679,'Candidate = program graph + resources + data organization + schedule',25,'blue',True)
finish('The original shape, temporal scheduling, replica, tiling, fusion, and fission dimensions remain central. Data organization extends that search space: for example, smaller tiles may make longer residency feasible.')

start(3,'A Common Representation: Task–Dependency–Data','A compact task graph, with data objects shared across consumers')
node(160,300,'Task A');node(690,260,'Task B');node(690,450,'Task C')
line(340,340,610,340,arrow=True);line(610,340,610,300);line(610,300,690,300,arrow=True);line(610,340,610,490);line(610,490,690,490,arrow=True)
text(390,280,'Dependency',22,'blue')
rect(170,600,710,125,'mint');text(205,620,'Data X',28,'teal',True);text(205,665,'Region / version / layout / copies / residency',23)
line(500,365,500,600,'teal',2)
for y,title,body in [(260,'Task','Computation & transformations'),(410,'Dependency','Ordering & data delivery'),(560,'Data','Logical data & physical copies')]:
 text(1010,y,title,31,'blue' if title!='Data' else 'teal',True);text(1010,y+53,body,22)
finish('Tasks describe computation, dependencies describe ordering and delivery requirements, and data objects describe regions, versions, layouts, and copies. Multiple edges can share a copy, so storage and transfer creation are accounted for once.')

start(4,'Same Program, Different Data Realizations','A produces X; B and C consume X. Keep the task graph, change the data plan.')
rect(75,235,700,450,'pale');rect(825,235,700,450,'mint')
text(110,265,'Plan A: one shared copy',32,'blue',True);text(860,265,'Plan B: local copies',32,'teal',True)
node(120,390,'X',110,75,'white');node(320,390,'Shared SRAM',220,75,'white');node(615,345,'B',90,70,'white');node(615,465,'C',90,70,'white')
line(230,427,320,427,arrow=True);line(540,427,580,427);line(580,427,580,380);line(580,380,615,380,arrow=True);line(580,427,580,500);line(580,500,615,500,arrow=True)
node(865,390,'X',95,75,'white');node(1050,345,'Local X1 → B',390,70,'white');node(1050,465,'Local X2 → C',390,70,'white')
line(960,427,1000,427,'teal');line(1000,427,1000,380,'teal');line(1000,380,1050,380,'teal',arrow=True);line(1000,427,1000,500,'teal');line(1000,500,1050,500,'teal',arrow=True)
text(110,585,'Fewer copies · Shared access resources',23);text(860,585,'Local access · More storage and distribution',23)
text(165,735,'Trade-off: parallelism, capacity, contention, and data lifetime',29,'ink',True)
finish('Both a shared copy and separate local copies can be useful. The better plan depends on parallelism, storage capacity, contention, and how long each copy remains valid.')

start(5,'Hierarchical Resources, Heterogeneous Regions','The architecture describes resources; region mapping decides where to execute.')
rect(75,230,710,510,'pale');text(110,260,'Architecture',25,'blue',True)
node(265,335,'System memory',260,75,'white');node(265,460,'Shared SRAM',260,75,'white');node(115,610,'Core + Local',290,75,'white');node(455,610,'Core + Local',290,75,'white')
line(395,410,395,460,arrow=True);text(425,418,'DMA',19,'muted');line(395,535,395,570);line(260,570,600,570);line(260,570,260,610,arrow=True);line(600,570,600,610,arrow=True)
text(875,260,'Execution regions',31,'teal',True)
node(880,345,'Host region',250,80,'mint');node(1230,345,'SDA region',270,80,'pale');line(1130,385,1230,385,arrow=True)
text(895,470,'One region invocation → one submission',24,'ink',True)
text(895,525,'Input edges share the launch cost',25,'muted')
rect(880,610,620,100,'mint');text(910,638,'Backends: Amoeba | NPU via AIR',29,'teal',True)
finish('The architecture model captures compute, storage, communication, and sharing constraints. Host and accelerator regions provide execution boundaries; one invocation incurs a submission event shared by its input edges.')

start(6,'A Host Subgraph Within the Whole Program','Partition the graph into execution regions; model the costs at their boundaries.')
rect(75,230,1450,385,'white','line')
text(110,248,'One program graph',25,'muted',True)
rect(110,315,275,230,'pale');text(140,335,'SDA region',27,'blue',True)
rect(540,315,520,230,'mint');text(570,335,'Host subgraph',27,'teal',True)
rect(1215,315,275,230,'pale');text(1245,335,'SDA region',27,'blue',True)
node(160,415,'Task A',175,75,'white')
node(585,415,'Task B',175,75,'white');node(840,415,'Task C',175,75,'white')
node(1265,415,'Task D',175,75,'white')
line(335,452,585,452,arrow=True);line(760,452,840,452,'teal',arrow=True);line(1015,452,1265,452,arrow=True)
text(405,375,'Transfer',23,'blue',True)
text(1070,365,'Transfer',23,'blue',True);text(1070,400,'+ launch',23,'blue',True)
text(590,508,'Execute selected tasks on the CPU',23,'teal')
for x,title,body,col in [(90,'Placement','Choose which subgraph\nexecutes on the host','pale'),(585,'Boundary costs','Transfers follow data placement;\nlaunch belongs to SDA invocation','mint'),(1080,'Joint evaluation','CPU / SDA compute + transfers\n+ submission, with scheduling','pale')]:
 rect(x,650,430,130,col);text(x+20,661,title,25,'teal' if col=='mint' else 'blue',True);text(x+20,705,body,20)
finish('A selected subgraph of the whole program can execute on the host while the surrounding tasks execute on the SDA. Crossing a region boundary may require data transfer depending on storage placement; entering a submitted SDA region also incurs launch overhead. The CPU tasks have their own compute costs, and the scheduler combines these costs with communication and submission events to evaluate the complete program.')

start(7,'Joint Search, Whole-Program Evaluation','Backend costs feed a resource-constrained schedule to predict total latency.')
for x,label in [(80,'Select parent'),(465,'Joint actions'),(850,'Build & check'),(1235,'Evaluate')]:node(x,260,label,285,85)
for x in [365,750,1135]:line(x,302,x+100,302,arrow=True)
line(1378,345,1378,400);line(1378,400,220,400);line(220,400,220,345,arrow=True)
text(610,415,'Score, update, and repeat',25,'blue')
for x,title,body,col in [(80,'Compute model','Existing CGRA ML\nCount, shape, task features','pale'),(575,'Communication','Copies, paths, transfers\nCapacity and shared resources','mint'),(1070,'Scheduling','Dependencies and contention\nOverlap and region submission','pale')]:
 rect(x,515,450,190,col);text(x+28,538,title,29,'teal' if col=='mint' else 'blue',True);text(x+28,595,body,22)
text(285,752,'Total latency is not the sum of isolated node and edge costs.',28,'ink',True)
finish('Data actions enter the existing joint-search loop. Backend compute and communication estimates are combined by resource-constrained scheduling, rather than simply adding independent latencies.')

start(8,'Current Foundation and Research Direction','From executable plans to evidence for coupled optimization')
rect(75,240,690,360,'pale');rect(815,240,710,360,'mint')
text(110,275,'Current foundation',33,'blue',True);text(110,345,'Common copies and lifetimes\nResidency × tiling search\nDirect AIR → NPU execution',27)
text(850,275,'Next steps',33,'teal',True);text(850,345,'Profile where time is spent\nRefine resource and transfer costs\nJoint vs. staged optimization',28)
rect(75,650,1450,115,'white','line')
text(110,674,'Research question: when structure and data interact,\ncan joint search find plans that staged optimization misses?',30,'ink',True)
finish('Common copies, residency search, and direct AIR execution provide an executable foundation. Next we profile the bottlenecks and compare structural-only, data-only, staged, and joint search to test the value of coupling.')

prs.save(ROOT/'ORBIT-group-meeting-2026-11-05-en.pptx')
images[0].save(ROOT/'ORBIT-group-meeting-2026-11-05-en.pdf',save_all=True,append_images=images[1:],resolution=100)
thumb=Image.new('RGB',(1200,4*350),'#e7ecf1')
for i,img in enumerate(images):
 p=img.resize((584,329));thumb.paste(p,(8+(i%2)*600,8+(i//2)*350))
thumb.save(ROOT/'overview-en.png')
(ROOT/'speaker-notes-en.md').write_text('# ORBIT speaker notes · 2026-11-05\n\n'+'\n\n'.join(f'## {i+1}\n\n{n}' for i,n in enumerate(notes))+'\n',encoding='utf8')
(ROOT/'README-generated-en.md').write_text('''# ORBIT group meeting — 2026-11-05

- `ORBIT-group-meeting-2026-11-05-en.pptx`: editable 16:9 slides, with speaker notes.
- `ORBIT-group-meeting-2026-11-05-en.pdf`: PDF made from the same-source PNG previews; not a PowerPoint/Office render.
- `overview-en.png`, `slide-en-01.png` … `slide-en-08.png`: preview images.
- `speaker-notes-en.md`: short English speaking notes.
- `build_slides_en.py`: shared layout source (python-pptx and Pillow).

The deck distinguishes the proposed high-level framework from the v8 implementation baseline. Source context: repository `agents.md` (including v8 acceptance), and the user's latest Task–Dependency–Data proposal. No hardware experiments were performed for this deck.

Regenerate: install `python-pptx` and `Pillow`, then run `python build_slides_en.py`.
''',encoding='utf8')
print('created',len(prs.slides),'slides')
