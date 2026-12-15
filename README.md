# drawing-views：二维机械工程图视图 BBox 提取（原型）

输入一张 PDF 工程图，输出绘图区内每个视图（主视图、俯视图、侧视图、剖视图、局部放大图、轴测图等）的 BBox。

**主框 `bbox_pt/bbox_px` = 视图几何 + 该视图自己的尺寸、尺寸线、尺寸界线、尺寸文字、引线和注释、形位公差框、基准符号、序号球、剖切符号，以及视图名称。** 框内不允许出现别的视图的任何元素，也不允许出现图框、标题栏、明细表、通用技术要求等杂线和文字。纯几何框作为次要字段 `geometry_bbox_pt/px` 保留。

当前只支持 PDF：
- **主路径：** CAD 导出的矢量 PDF。
- **兜底：** 扫描件/位图 PDF。

图片输入（png/jpg/tif/bmp）已支持，走新的位图引擎 `raster_v2`（见下文“位图图纸流程”）；DXF/DWG 入口已预留（`drawing_views/ingest/`），尚未实现。

## 安装与使用

```bash
cd /workspace/drawing-views
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python extract_views.py input.pdf --out result.json --viz overlay_dir/
```

常用参数：

| 参数 | 作用 |
|---|---|
| `--pages 1,3-5` | 指定页（从 1 开始） |
| `--dpi 150` | 叠加图渲染分辨率 |
| `--raster-dpi 200` | 扫描件分析分辨率 |
| `--force vector\|raster` | 强制走某条路径 |
| `--no-ocr` | 关闭 OCR（扫描件效果会变差） |
| `--debug` | 额外输出 `*_labels.png`，按类别给每条线上色 |
| `--vlm-url http://host:8000/v1 --vlm-mode ambiguous\|all` | 启用可选的 VLM 复核 |
| `--crops crops_dir/` | 为每个视图单独输出裁剪图，并给每页生成一张汇总图（contact sheet） |
| `--crops-dpi 250` | 裁剪图渲染分辨率 |
| `--crops-margin 6` | 裁剪图四周纯白边宽度（PDF 点） |

### 单视图裁剪（`--crops`）

```bash
python extract_views.py input.pdf --out result.json --crops crops/
```

每个视图输出两张图：

- `<文件名>_p<页>_V<编号>.png`：**原图裁剪**。严格按主框（`bbox_pt`，含该视图自己的尺寸标注）从渲染页面上裁下来，再在四周补一圈纯白边，图上不画任何东西。白边是纯白的，所以不会把相邻视图的内容带进来；主框里面有什么，这张图就显示什么。
- `<文件名>_p<页>_V<编号>_clean.png`：**干净版**。裁剪区域与上一张相同，但先直接修改 PDF 内容流再重新渲染：不属于该视图的线条改为不绘制（`n`），文字设为不可见（`3 Tr`），所以线宽、虚线、字体都和原图一致。只对矢量 PDF 生成。

另外每页生成一张 `<文件名>_p<页>_contact_sheet.png`：每行一个视图，左边是原图裁剪，右边是干净版，并标注 `V编号 视图名` 和冲突检查状态。

JSON 中新增 `pages[].crops`，记录汇总图路径、每个视图两张裁剪图的路径以及生成时的提示。

干净版的归属在主流程归属结果的基础上，只针对裁剪做了少量补充：把未归属的小符号（如序号圆）归给它接触的唯一视图；把连通的小符号组（基准符号、形位公差框等）统一成同一个归属；一条绘制路径同时含有多个视图的线段时，在每个相关视图的干净版中都保留。这些补充不改变输出的 BBox。

批量跑样例：`python run_samples.py runs`，结果写到 `runs/*.json` 和 `runs/viz/*.png`。

## 输出格式（result.json）

```json
{"input": "...", "n_pages": 1, "coordinate_system": "...",
 "pages": [{"page": 1, "method": "vector", "width_pt": w, "height_pt": h,
   "render_dpi": 150, "image_size_px": [W, H], "overlay": "viz/x_p1.png",
   "frame_bbox_pt": [...], "table_regions_pt": [[[x,y],...]],
   "views": [{"id": 1, "label": "SECTION A-A / SCALE 2:1",
     "bbox_pt": [x0,y0,x1,y1], "bbox_px": [...],
     "geometry_bbox_pt": [...], "geometry_bbox_px": [...],
     "hull_pt": [[x,y],...], "geometry_hull_pt": [[x,y],...],
     "label_bbox_pt": [...], "label_in_bbox": true,
     "texts": ["Ø25", "40"], "n_annotation_groups": 6,
     "conflicts": [{"type": "other_view_annotation", "other_view": 2, "desc": ".50", "bbox_pt": [...]}],
     "resolution_actions": [{"action": "reassigned dimension/annotation", "what": ".250 A", "from_view": 4, "to_view": 3}],
     "excluded_annotations": [{"desc": "...", "bbox_pt": [...]}],
     "flags": [...], "confidence": 0.9}],
   "dropped_candidates": [...], "relations": [...]}]}
```

字段说明：
- **坐标系：** 原点在页面左上角，y 向下。`*_pt` 是 PDF 点（1/72 英寸，已按页面旋转校正）；`*_px` 是按 `render_dpi` 渲染后的像素，与叠加图一致。
- **`bbox`（主框，默认输出）：** 视图几何 + 属于该视图的全部标注，并且不超出图框。
  - **包含：** 尺寸线、箭头、尺寸界线、尺寸文字、引线及其文字、形位公差框、基准符号、序号球及其引线、剖切符号、视图名称。
  - **视图名称：** 视为视图的一部分，默认包含。名称带来冲突时（例如伸进别的视图的框）会被舍弃，此时 `label_in_bbox=false`。
  - **剖切符号：** 剖切线、箭头和字母算作画出剖切线的那个视图的标注，因此该视图的框会比几何大。
  - **不含：** 图框、分区标记、标题栏、明细表、通用技术要求（NOTES）、其他视图的任何内容。
- **`geometry_bbox`：** 只框视图几何（轮廓线、隐藏线、剖面线、中心线，伸出部分最多 12pt）。
- **`hull_pt`：** 主框内容（几何和已归属标注）的凸包。矩形框无法分开时用它做精确分割。`geometry_hull_pt` 是纯几何的凸包。
- **`conflicts`：** 冲突检查结果。列出主框内的**外来元素**，空列表表示这个框是干净的。`type` 取值：
  - `other_view_geometry`：别的视图的线条
  - `other_view_annotation`：别的视图的尺寸或文字
  - `other_view_label`：别的视图的名称
  - `stray_annotation` / `stray_geometry` / `stray_text`：不属于任何视图的零散线条或文字
  - `frame_or_table`：图框、标题栏或表格
- **`resolution_actions`：** 自动解决冲突时做过的改动（改派标注归属，或舍弃弱关联的标注）。
- **`excluded_annotations`：** 属于该视图、但为了避免冲突被排除在主框之外的标注，即主框并不完整包含它。
- **`flags`：**
  - `conflict_*`：对应冲突类型
  - `main_bbox_unresolved_conflict`：仍有未解决冲突
  - `own_annotation_excluded`：有自己的标注被排除在主框外
  - `raster_estimate` / `no_line_weight_contrast`：扫描件估计
- **`dropped_candidates`：** 被剔除的候选框及原因，方便排查。

**使用建议：** `conflicts` 为空且没有 `own_annotation_excluded` 的视图，可以直接用主框。其余视图请使用 `hull_pt`，或自行用 `conflicts` 里的外来元素做二次处理。

## 架构

```
extract_views.py           CLI
drawing_views/
  ingest/                  输入层：统一转成 PageInput（矢量线段 + 文字 + 图片；或位图）
    pdf.py                 PyMuPDF：贝塞尔曲线离散化、处理页面旋转、判定矢量页还是扫描页
  vector_pipeline.py       矢量主流程（不依赖任何模型）
  raster_pipeline.py       扫描件兜底流程（OpenCV + RapidOCR/PaddleOCR 模型）
  layout.py                图框、表格单元格检测
  views.py / textutil.py   视图名匹配与输出记录、正交投影关系
  attribution.py           标注归属、主框构建、冲突检查与自动解决(矢量/扫描共用)
  vlm.py                   可选：开源 VLM 复核（仅做判断，不生成坐标）
  viz.py                   叠加图
```

### 矢量流程

1. **图框：** 取最长的水平/竖直线，每条边选最内侧的"强"线作为图框；分区刻度一并剔除。
2. **标题栏 / 明细表 / 修订表：** 找与图框相连的轴向线网，再做"封闭单元格填充"。浮动的形位公差框、基准框按"单元格拼满且含文字"识别。
3. **文字：** 落在文字框内的笔画（SHX 文字被炸成线的情况）一律剔除。
4. **箭头 → 尺寸线 / 引线：**
   - 识别填充的小三角，一个 path 里可以有多个；
   - 与箭头共线、端点落在箭头里的线是尺寸线或引线，并沿同线型的链继续传播；
   - 尺寸端点附近的垂直短线是尺寸界线；
   - 线宽守卫：比尺寸线粗的线不会被误删。
5. **粗细分离：** 以尺寸线线宽 × 1.15，或线宽比的最大断层（≥ 1.25 倍）为阈值，把线分成"核心"（轮廓）和"软"（细实线、虚线、中心线、剖面线）。
6. **聚类：** 核心线用并查集按距离连通，再合并包含、重叠或很近的簇，然后去掉过小、退化、像文字的簇。
7. **软线归属：** 软线至少一半长度落在视图内才归入该视图；伸出部分截到 4–12pt；剖切线在视图边界处截断。
8. **嵌入的位图（渲染图、轴测图）：** 直接作为视图。
9. **后处理：** 匹配视图名（SECTION A-A、DETAIL B、TOP VIEW、SCALE 2:1……），按整页"名称在上方或下方"的惯例归属；然后交给标注归属与冲突检查（见下）生成主框。

### 标注归属与冲突检查（`attribution.py`，矢量与扫描件共用）

1. **元素：** 不属于任何视图几何的内容被切成"簇"：
   - **尺寸簇：** 箭头、尺寸线和引线连通而成。连通只认 T 形或 L 形端点接触，不认两线交叉（引线穿过尺寸线不会把两个尺寸连在一起）。
   - **延伸线：** 每条尺寸界线单独成簇。
   - **散落几何：** 小块的圈、字母框（序号球、剖切字母）并入与其相连的尺寸簇。
   - **文字：** 尺寸文字挂到最近的尺寸簇上。
   - **文字单独成簇：** 其余零散文字。
   - **视图名称：** 单独成簇，归属由名称匹配规则决定。
2. **归属（每个簇对每个视图打分）：**
   - 簇的采样点（沿线段每 4pt 一个点）到该视图几何的最小距离，距离越小分越高。
   - 投影对齐：簇在 x 或 y 方向上落在视图范围内的比例，比例越高分越高。
   - 簇完全落在视图几何框内时直接归该视图。
   - 尺寸簇继承与它相连的尺寸界线或几何的归属，这样尺寸文字和尺寸线即使离视图很远，也能归到尺寸界线指向的视图。
   - 无归属的簇从最近的簇继承归属，例如被方框框住的基本尺寸。
3. **主框 = 几何框 ∪ 已归属簇的外框（∪ 视图名称），并裁剪到图框内。**
4. **冲突检查：** 逐个视图检查主框内是否有外来元素：
   - 其他视图的几何线段（长度 > 0.5pt）
   - 其他视图的标注簇
   - 未归属的零散簇
   - 图框和表格线段（长度 > 1.5pt）
   - 表格内的文字
5. **自动解决（贪心局部搜索，目标是总冲突数最少）：**
   - 改派：把外来标注改派给另一个候选视图。
   - 舍弃：舍弃弱关联的标注或视图名称。
   - 强关联的标注（尺寸界线贴着该视图几何）只有在能减少"硬冲突"（别的视图的几何、图框和表格）时才会被舍弃，并记入 `excluded_annotations`。
   - 解决不了的冲突保留在 `conflicts` 里，并给出 `hull_pt`。

### 扫描件流程

1. 渲染与二值化：200dpi，Otsu 加自适应阈值。
2. 纠斜。
3. 剔除图框和与图框相连的表格。
4. OCR 文字掩膜。
5. 剔除箭头和细长直线。
6. 粗细分离：只在粗细线有明显双峰时才做。
7. 膨胀聚类，过滤小块、文字块和稀疏块。

扫描件没有可靠的线宽和对象信息，结果只作为估计，置信度为 0.45–0.6。

### 位图图纸流程（`raster_v2.py`，图片输入）

```bash
DV_OCR_CACHE=.ocr_cache python extract_views.py samples/real/gear_shaft.jpg \
    --out runs_real/gear_shaft.json --viz runs_real/viz --debug --crops runs_real/crops
```

- DPI：读文件里的 dpi 标签；没有就按 ISO A0–A4 幅面依次试 300/200/400/600/150/240 dpi；都不符合时用 300。
- 不依赖线宽：线宽只用来区分尺寸线（细线）。
- 步骤：二值化和纠偏；内图框；去掉图框带和分区刻度；中文 OCR 正向和旋转 90° 各跑一遍（RapidOCR / PP-OCR）；OCR 框收紧到墨迹范围。
- 排除：贴图框的表格（标题栏、参数表）、涂黑块、技术要求、"其余"注记。
- 尺寸标注：识别箭头；识别尺寸线和尺寸界线（界线从自由端截到第一个交点为止）；被 OCR 框切掉的字形碎片（括号、上下偏差）并回文字。
- 聚类：点划中心线先不参与聚类，聚类后再分回所属视图；GD&T 框不当作视图。
- 归属：`attribute_raster(..., never_truncate=True)`：
  - 本视图的强归属标注即使会造成重叠也放回主框。重叠写在 `conflicts`，放回的标注列在 `kept_overlapping_annotations`，并打标记 `own_annotation_kept_overlap_use_mask`。不放回时的框给在 `bbox_strict_pt`。
  - 叠放的标签（罗马数字 + 横线 + "放大"）整体作为标签，数字由竖笔画计数得出。
  - 向视/剖切指示（箭头 + 单个字母）：OCR 漏掉的字母与同页视图标签里的字母做模板匹配。这个指示如果会让主框带进外来元素，就放到 `detached_indicators` 里单独列出，不撑大主框。
- 干净裁剪：按像素归属图生成，只保留归该视图的像素。小数点这类小墨点归到最近的已归属墨迹。
- 视图名称含 修形 / 修缘 / 示意 的，`kind="auxiliary_sketch"`，并打 `auxiliary_sketch` 标记。
- `DV_OCR_CACHE=<目录>`：缓存 OCR 结果，开发调试用。

### 可选 VLM 复核（开源，≤30B）

```bash
vllm serve Qwen/Qwen3-VL-30B-A3B-Instruct --max-model-len 16384
python extract_views.py in.pdf --out r.json --viz viz/ --vlm-url http://localhost:8000/v1 --vlm-mode ambiguous
```

VLM 看的是带编号框的叠加图，只回答几个判断问题："是不是视图""是否完整""是否混入其他视图""要不要和某个框合并"。程序据此删除或合并框，不让模型输出坐标，因为几何精度始终来自矢量或像素。

- 网络不通时只记录错误，不影响结果。
- 也可以换成 Qwen2.5-VL-7B/32B、InternVL3 等其他 OpenAI 兼容服务。

## 已知局限

- **矩形框在密集布局下无法做到零冲突：** 相邻视图的尺寸互相穿插（例如侧视图的尺寸摆到轴测图旁边）、局部放大图与主视图重叠、轴测图的序号球伸进别的视图时，主框一定会和别的视图相交。
  - 这类情况会进入 `conflicts`，并带有 `main_bbox_unresolved_conflict`，同时给出 `hull_pt`。
  - 要真正做到"完美剥离"，建议下游用"该视图的线段/像素集合"，而不是矩形框。
- **剖切符号、基准符号会撑大主框：** 它们被当作所在视图的标注，主框因此比几何大很多。需要纯几何时请用 `geometry_bbox`。
- **舍弃标注是一种取舍：** 为了避免与别的视图的几何或图框冲突，个别标注会被排除在主框外，并记录在 `excluded_annotations`。
- **归属启发式可能出错：** 尺寸与视图的归属依赖尺寸界线是否被识别为标注。尺寸界线与轮廓线粗细相同时，会被当作视图几何，主框和几何框都会偏大。
- **依赖制图规范：** 轮廓线要比尺寸线粗，尺寸线要带箭头。线宽全部相同的 PDF 会退化。
- **扫描件效果明显较差：**
  - 主框归属只是估计；
  - 没检出的标题栏文字可能被当成视图标注；
  - 相邻视图可能粘连，并出现误报小框。
- **未实现：** DXF/DWG 输入。中文 GB 图纸已用一张真实位图验证（`samples/real/gear_shaft.jpg`，见 `NOTES_gear_shaft.md`）。
- **许可证：** PyMuPDF 是 AGPL 许可证，商用时需要注意，可以换成 pdfplumber/pypdfium2。

## 文字识别（`drawing_views/text/`，不使用大模型）

识别视图内文字（尺寸、公差、粗糙度、形位公差框、螺纹/倒角、视图名、序号球）和非绘图区文字（技术要求、标题栏、明细栏、变更栏、齿轮参数表、登记栏），结果写入 `result["text_recognition"]`。

- **矢量 PDF：** 直接读 PDF 文字层（准确率即 100%）；文字被打散成线条（SHX/轮廓字）的部分，自动回退到 OCR。
- **位图 / 扫描件：** RapidOCR（PP-OCRv4/v5 轻量模型，ONNX，CPU）+ 传统 CV：
  - 预处理：低分辨率自动放大、Hough 纠偏、Sauvola/Otsu 二值化、去表格线、去噪点、按投影切行；
  - 表格结构：形态学提取横竖线 → 封闭单元格 → 行列/合并单元格；按关键词判定标题栏/明细栏/变更栏/参数表/登记栏；
  - 识别：多模型 × 多预处理变体集成投票，低置信度短串再升级到 server 模型；竖排文字旋转识别；
  - 纠错：领域词库（材料牌号、标准号、标题栏字段、技术要求常用语、齿轮参数符号）唯一最近匹配纠错；数值列字母/数字混淆修正；Ø、±、°、R、M、nX 孔标注等尺寸规则；
  - 形位公差：框格检测 + 符号几何规则分类（圆、直线、平行、垂直、同轴、圆柱度、跳动等）+ 公差值/基准 OCR。
- **用法：** `python extract_views.py 图纸.pdf --text`（`--text-fast` 单模型更快，`--text-no-lexicon` 关闭词库）；网页端默认启用（上传参数 `text=false` 跳过）。
- **网页：** 新增 4 个步骤（`14_text_preprocess`、`15_text_regions`、`16_text_ocr`、`17_text_structure`），每步有中间图和统计；`text/p<页>_text_regions.png` 是区域总览图，`text/text_result.json` 是完整结果；页面底部「文字识别」面板按区域显示字段/表格/条目。
- **输出结构（每页）：** `title_block.fields`（字段 → value/bbox/conf）、`revision_table` / `bom`（header + rows）、`parameter_tables`、`registration`、`technical_requirements`（title + 编号条目）、`views[]`（每个视图的 annotations：type=dimension/thread/chamfer/roughness/label/...，gdt_frames：符号/公差/基准）、`notes`、`tables`（原始网格）、`lines`（全部文字行：text/conf/bbox_pt/候选）、`lexicon_corrections`（每次纠错的前后值，可审计）、`regions`（网页面板用）。
- **评测：** `python eval_text.py gear|vector|shx ...`，结果在 `text_eval_runs/`，报告见 `TEXT_ACCURACY.md`。用户词库可放在 `drawing_views/text/lexicon_user.txt`（每行一个词）。

## 样例结果（`results/`，汇总见 `results/summary.txt`）

公开样例共 68 个矢量视图，其中 8 个主框仍有未解决冲突，集中在 speccapture、uncc、ufl 和 elbow 第 7 页。
29 个扫描件视图里，8 个有未解决冲突。

- **好的例子：** `l-bracket-drawing_p1.png`、`berkeley_problem1_p1.png`、`task-drawing-elbow-engine_p1.png`
- **失败/受限的例子：** `speccapture_bracket_p1.png`（密集布局）、`uncc_bracket_p1.png`（局部放大图与轴测图重叠）、`scan_speccapture_p1.png`（扫描件）、`scan_berkeley_p1.png`
- 叠加图图例：实线框是主框，虚线框是几何框，红色小框是冲突元素，标题上的 `!` 表示有未解决冲突。

## 网页服务（上传图纸、可视化解析过程）

```bash
cd /workspace/drawing-views
.venv/bin/pip install fastapi uvicorn python-multipart   # 首次需要（requirements.txt 已包含）
.venv/bin/uvicorn web.server:app --host 0.0.0.0 --port 8000
```

浏览器打开 `http://<服务器地址>:8000/`。页面支持拖拽或选择文件上传 PDF / JPG / PNG，上传后自动在后台解析：

- 左侧「历史任务」列出所有任务，点击可重新查看。
- 「步骤」时间线实时显示解析进度；点击某一步可查看该步骤的中间图像、参数、统计、备注和保存目录。
- 解析完成后显示最终叠加图：鼠标悬停或点击某个视图框，会高亮该视图；下方每个视图给出原图裁剪、干净版、名称、置信度、冲突和标记。
- 「下载 JSON」下载 `result.json`。
- 页面底部是「文字识别」面板，按区域显示标题栏字段、明细栏/变更栏/参数表行、技术要求条目和各视图标注，并附区域总览图。

环境变量：`DV_JOBS_DIR`（任务目录，默认 `jobs/`），`DV_WORKERS`（同时解析的任务数，默认 1）。

后台运行 / 停止：

```bash
nohup .venv/bin/uvicorn web.server:app --host 0.0.0.0 --port 8000 > web/server.log 2>&1 &
pkill -f "uvicorn web.server:app"
```

接口：

| 接口 | 说明 |
|---|---|
| `POST /api/jobs` | 上传文件（multipart 字段 `file`），返回 `job_id`，后台开始解析 |
| `GET /api/jobs` | 历史任务列表 |
| `GET /api/jobs/{job_id}` | 任务状态、进度、步骤列表（含每步的详情） |
| `GET /api/jobs/{job_id}/steps` | 步骤时间线 `steps/steps.json` |
| `GET /api/jobs/{job_id}/result` / `GET /api/jobs/{job_id}/download` | 结果 JSON（后者作为附件下载） |
| `GET /api/jobs/{job_id}/files/{path}` | 任务目录内的图片 / 文件 |

### 任务目录结构

```
jobs/<job_id>/
  job.json                 任务清单：文件名、状态、时间、耗时、步骤摘要、结果摘要
  input/<原文件名>          上传的原始文件
  steps/
    steps.json             步骤时间线索引（每完成一步就重写，网页据此显示进度）
    01_ingest/             输入与渲染：step.json + page.png
    02_classify/           矢量 / 位图判定
    03_binarize/           二值化与纠偏（仅位图 / 扫描页）
    0N_frame/              图框去除
    0N_tables/             标题栏与表格检测
    0N_text/               文字 / OCR 掩膜
    0N_annotations/        尺寸线 / 引线识别
    0N_widths/             粗细线分离（矢量 / 扫描页）
    0N_cluster/            几何聚类
    0N_geometry_views/     视图几何框
    0N_attribution/        标注归属
    0N_conflicts/          冲突检查与解决
    0N_final_bboxes/       最终视图框
    0N_crops/              单视图裁剪（汇总图 + 每个视图的原图裁剪和干净版）
  result.json              最终结果（图片路径相对任务目录）
  viz/                     最终叠加图
  crops/                   单视图裁剪
  text/                    文字识别阶段的输出（接入后才有，含 text_result.json）
```

多页 PDF 的步骤目录带页码后缀，如 `14_ingest_p2/`。每个 `step.json` 记录：`index`、`key`、`title`、`description`、`page`、`status`、`start`、`end`（均为东京时间）、`duration_s`（记录该步骤快照所用时间）、`stage_seconds`（该阶段本身的耗时，部分步骤为空）、`params`、`stats`、`images`（文件名、相对路径、说明）、`files`、`notes`、`error`。

### 步骤记录器（开发者）

`drawing_views/step_log.py` 提供可选的步骤记录器。不启用时流水线行为与原来完全一致（CLI 默认不记录）：

```python
from drawing_views import step_log
from drawing_views.pipeline import process
rec = step_log.StepRecorder("jobs/demo")
res = process("input.pdf", recorder=rec)          # 或 with step_log.use_recorder(rec): process(...)
```

流水线内部通过 `step_log.enabled()` 和 `step_log.snapshot(key, fn)` 记录；快照中的异常只写入备注，不会影响结果。

### 文字识别阶段接入约定

流水线在视图拆分、叠加图和裁剪全部完成后，自动查找 `drawing_views.text.run_text_stage`（或 `drawing_views.text.stage.run_text_stage`）；也可以用 `drawing_views.pipeline.register_text_stage(fn)` 注册。函数签名：

```python
def run_text_stage(ctx) -> dict | None:
    # ctx.input_path  输入文件
    # ctx.result      视图拆分结果（dict，可读取各页 views / frame_bbox_pt / table_regions_pt）
    # ctx.pages       已加载的 PageInput 列表
    # ctx.cfg         Config
    # ctx.job_dir     任务目录 jobs/<job_id>（CLI 未指定时为 None）
    # ctx.out_dir     建议输出目录 <job_dir>/text/（已创建；无任务目录时为 None）
    # ctx.recorder    当前 StepRecorder（可能为 None）
    # 记录步骤（编号接着前面的步骤继续）：
    from drawing_views import step_log
    with step_log.step("text_regions", title="文字区域定位") as st:
        st.stats(...)
        st.image("regions", img_bgr, caption="...")
```

返回的 dict 写入 `result["text_recognition"]`，网页任务还会另存为 `text/text_result.json`。模块不存在时不做任何事；抛出异常时只记录 `{"error": ...}`，不影响视图结果。网页「文字识别」面板默认识别 `{"pages": [{"page": 0, "regions": [{"type": "title_block|bom|revision|tech_requirements|...", "bbox_pt": [...], "lines": [...], "fields": {...}, "rows": [...], "text": "..."}]}], "artifacts": ["text/xxx.png"]}`，其他结构按 JSON 显示。上传参数 `text=false` 可跳过该阶段。
