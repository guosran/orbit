from pathlib import Path
p=Path(__file__).parent
s=(p/'build_slides.py').read_text()
repl={
'ORBIT：程序结构与数据组织的联合优化':'ORBIT: Joint Optimization of Structure and Data',
'同一个 program，\\n如何找到更好的整体执行方案？':'One program.\\nMany ways to execute it.',
'计算如何组织    ×    数据如何组织    ×    资源如何编排':'Program structure   ×   Data organization   ×   Resource mapping',
'面向异构层级数据流架构':'Target: heterogeneous, hierarchical dataflow architectures',
'Taskflow 作为共同表示 · Amoeba / NPU 作为目标后端':'Taskflow as the common representation · Amoeba / NPU as backends',
'扩展原 ORBIT 主干：把数据组织纳入搜索':'Extend ORBIT: Make Data Organization Searchable',
'从任务结构与资源编排，走向计算与数据的联合选择':'Joint decisions over program structure, resource allocation, and data organization',
'程序结构':'Program structure','资源与调度':'Resources & schedule','数据组织':'Data organization','新增搜索维度':'New search dimension',
'候选 = 程序图 + 资源配置 + 数据组织 + 调度':'Candidate = program graph + resources + data organization + schedule',
'共同表示：Task–Dependency–Data':'A Common Representation: Task–Dependency–Data',
'计算图保持简洁，数据对象连接多个使用者':'A compact task graph, with data objects shared across consumers',
'区域 / 版本 / layout / 副本 / 驻留':'Region / version / layout / copies / residency',
'计算 body 与结构变换':'Computation & transformations',
'先后关系与数据交付需求':'Ordering & data delivery',
'逻辑数据及其物理实现':'Logical data & physical copies',
'同一程序，可以有不同的数据实现':'Same Program, Different Data Realizations',
'A 产生 X，B 与 C 消费 X；任务关系不变，数据组织可以变化':'A produces X; B and C consume X. Keep the task graph, change the data plan.',
'方案 A：共享一份':'Plan A: one shared copy','方案 B：各有副本':'Plan B: local copies',
'共享 SRAM':'Shared SRAM','局部 X1 → B':'Local X1 → B','局部 X2 → C':'Local X2 → C',
'较少副本 · 共享访问资源':'Fewer copies · Shared access resources',
'局部访问 · 更多容量与分发':'Local access · More storage and distribution',
'选择取决于：任务并行度、容量、通信争用与数据生命周期':'Trade-off: parallelism, capacity, contention, and data lifetime',
'分层架构与异构执行区域':'Hierarchical Resources, Heterogeneous Regions',
'资源模型描述机器；区域 mapping 决定在哪里执行':'The architecture describes resources; region mapping decides where to execute.',
'架构资源':'Architecture','系统内存':'System memory',
'完整程序的区域划分':'Execution regions',
'Host 区域':'Host region','SDA 区域':'SDA region',
'一次区域调用 → 一次提交事件':'One region invocation → one submission',
'多个输入边共享 launch 开销':'Input edges share the launch cost',
'后端：Amoeba  /  NPU → AIR':'Backends: Amoeba / NPU → AIR',
'联合搜索：生成方案，再评价完整执行':'Joint Search, Whole-Program Evaluation',
'局部成本来自后端；完整时间由资源约束下的调度决定':'Backend costs feed a resource-constrained schedule to predict total latency.',
'选择候选':'Select parent','联合变换':'Joint actions','物化与检查':'Build & check','完整图评价':'Evaluate',
'反馈评分，继续搜索':'Score, update, and repeat',
'计算模型':'Compute model','保留 CGRA ML\\n数量、形状、任务特征':'Existing CGRA ML\\nCount, shape, task features',
'通信模型':'Communication','副本、路径、传输\\n容量与共享资源':'Copies, paths, transfers\\nCapacity and shared resources',
'资源调度':'Scheduling','依赖、争用与重叠\\n区域提交与完成':'Dependencies and contention\\nOverlap and region submission',
'整体 latency ≠ 独立 node / edge latency 的简单相加':'Total latency is not the sum of isolated node and edge costs.',
'已有基础与下一步研究问题':'Current Foundation and Research Direction',
'从可执行的共同表示，走向可解释的联合搜索收益':'From executable plans to evidence for coupled optimization',
'已有基础':'Current foundation','下一步':'Next steps',
'公共副本与生命周期\\n驻留 × 分块的联合搜索\\n直接 AIR → NPU 执行闭环':'Common copies and lifetimes\\nResidency × tiling search\\nDirect AIR → NPU execution',
'Profiling：时间到底花在哪里？\\n补齐资源与通信成本\\n联合搜索 vs. 分阶段优化':'Profile where time is spent\\nRefine resource and transfer costs\\nJoint vs. staged optimization',
'核心问题：结构与数据组织相互影响时，\\n联合搜索能否找到阶段式优化错过的执行方案？':'Research question: when structure and data interact,\\ncan joint search find plans that staged optimization misses?',
}
# Longer phrases must be replaced first.
for a,b in sorted(repl.items(),key=lambda kv:-len(kv[0])):s=s.replace(a,b)
notes=[
'ORBIT optimizes an entire program rather than a single operator. The goal is to jointly choose computation structure, data organization, and resource mapping; NPU execution is one backend validation path.',
'The original shape, temporal scheduling, replica, tiling, fusion, and fission dimensions remain central. Data organization extends that search space: for example, smaller tiles may make longer residency feasible.',
'Tasks describe computation, dependencies describe ordering and delivery requirements, and data objects describe regions, versions, layouts, and copies. Multiple edges can share a copy, so storage and transfer creation are accounted for once.',
'Both a shared copy and separate local copies can be useful. The better plan depends on parallelism, storage capacity, contention, and how long each copy remains valid.',
'The architecture model captures compute, storage, communication, and sharing constraints. Host and accelerator regions provide execution boundaries; one invocation incurs a submission event shared by its input edges.',
'Data actions enter the existing joint-search loop. Backend compute and communication estimates are combined by resource-constrained scheduling, rather than simply adding independent latencies.',
'Common copies, residency search, and direct AIR execution provide an executable foundation. Next we profile the bottlenecks and compare structural-only, data-only, staged, and joint search to test the value of coupling.'
]
import re
count=[0]
def change(m):
 n=notes[count[0]];count[0]+=1
 return 'finish('+repr(n)+')'
s=re.sub(r"finish\('[^\n]*'\)",change,s)
s=s.replace("ORBIT-group-meeting-2026-11-05.pptx","ORBIT-group-meeting-2026-11-05-en.pptx").replace("ORBIT-group-meeting-2026-11-05.pdf","ORBIT-group-meeting-2026-11-05-en.pdf").replace("f'slide-{len(images):02d}.png'","f'slide-en-{len(images):02d}.png'").replace("'overview.png'","'overview-en.png'").replace("'speaker-notes.md'","'speaker-notes-en.md'").replace("# ORBIT 组会讲稿 · 2026-11-05","# ORBIT speaker notes · 2026-11-05")
# Fit long English headings and labels while retaining the same layout.
s=s.replace("text(70,92,title,42","text(70,92,title,38")
s=s.replace("text(110,482,", "text(110,482,").replace(",36,'blue',True)",",32,'blue',True)")
s=s.replace("text(312,679,","text(312,679,").replace(",31,'blue',True)",",25,'blue',True)")
s=s.replace("text(1010,y+53,body,24)","text(1010,y+53,body,22)")
s=s.replace("text(895,470,", "text(895,470,").replace(",26,'ink',True)",",24,'ink',True)")
s=s.replace("text(110,345,", "text(110,345,").replace(",28)\ntext(850,275",",27)\ntext(850,275")
s=s.replace("text(850,345,", "text(850,345,")
s=s.replace("text(205,665,", "text(205,665,").replace("'Region / version / layout / copies / residency',25","'Region / version / layout / copies / residency',23")
s=s.replace("node(265,335,'System memory',260,75,'white')","node(265,335,'System memory',260,75,'white')")
# Shorten node labels to avoid crowding.
s=s.replace("'System memory'","'System memory'").replace("'Shared SRAM',220","'Shared SRAM',220")
s=s.replace("text(x+24,y+18,label,28","text(x+20,y+18,label,25")
s=s.replace("text(x+30,282,title,34","text(x+30,282,title,30")
s=s.replace("text(110,585,", "text(110,585,").replace("'Fewer copies · Shared access resources',25","'Fewer copies · Shared access resources',23").replace("'Local access · More storage and distribution',25","'Local access · More storage and distribution',23")
s=s.replace("text(x+28,595,body,25)","text(x+28,595,body,22)")
s=s.replace("(ROOT/'README.md').write_text", "(ROOT/'README-en.md').write_text")
(p/'build_slides_en.py').write_text(s)
