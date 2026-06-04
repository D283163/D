# OmniEngineer Copilot

面向 **AI 大模型多模态工程师** 的综合项目脚手架。

本项目目标是把以下能力融合到一个系统里：

- OpenCV 图像/视频预处理
- YOLO 目标检测
- Grounding DINO 开放词表检测
- SAM 图像分割
- CLIP / 多模态 Embedding
- 文档 RAG
- 多模态 RAG
- VLM 图像理解
- Agent 工具调用
- 代码仓库检索与 Patch 生成

> 当前版本是学习和工程化脚手架：轻量模块可直接运行，重模型模块采用可替换接口。你可以逐步把 YOLO、SAM、Grounding DINO、Qwen-VL、InternVL、Qdrant 等真实模型接入。

---

## 一、项目定位

**OmniEngineer Copilot = 多模态工程知识库 + 视觉分析 + 代码 Agent**

用户可以上传：

- PDF / Word / PPT / TXT
- 图片
- 视频
- Excel / CSV
- 代码仓库
- 日志文件
- 报错截图

系统可以完成：

- 文档问答
- 图文混合检索
- 图片目标检测
- 图片分割
- 报错截图分析
- 代码检索
- Agent 多步工具调用
- 生成修复建议或 Patch

---

## 二、目录结构

```text
omni-engineer-copilot/
├── backend/
│   ├── app.py
│   ├── api/
│   ├── parsers/
│   ├── vision/
│   ├── embeddings/
│   ├── retrieval/
│   ├── rag/
│   ├── agents/
│   ├── models/
│   ├── storage/
│   └── utils/
├── frontend/
├── datasets/
├── scripts/
├── docs/
├── tests/
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 三、快速启动后端

建议使用 Python 3.10+。

```bash
cd omni-engineer-copilot
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000
```

访问：

```text
http://localhost:8000/docs
```

---

## 四、最小可跑功能

当前脚手架已提供：

1. 文件上传接口
2. TXT / Markdown 简易解析
3. 文本 chunk 切分
4. 简易内存向量库
5. 简易 RAG 问答流程
6. 图片 OpenCV 预处理接口
7. YOLO / SAM / Grounding DINO 接口占位
8. Agent 工具调用框架
9. 代码文件搜索占位
10. 前端页面骨架

---

## 五、建议学习迭代路线

### V1：文档 RAG

目标：

- 上传 TXT / Markdown / PDF
- 文本切分
- Embedding
- 检索
- 回答

对应模块：

```text
backend/parsers/
backend/embeddings/
backend/retrieval/
backend/rag/
```

### V2：OpenCV 图片处理

目标：

- 图片读取
- resize
- crop
- 灰度化
- OCR 预处理
- 视频抽帧

对应模块：

```text
backend/vision/opencv_utils.py
backend/vision/video_processor.py
```

### V3：YOLO 检测

目标：

- 图片检测
- 视频检测
- bbox 可视化
- 自定义数据训练

对应模块：

```text
backend/vision/yolo_detector.py
scripts/train_yolo.py
```

### V4：CLIP 图文检索

目标：

- 图片向量入库
- 文本搜图
- 图搜文
- 多模态检索

对应模块：

```text
backend/embeddings/image_embedding.py
backend/embeddings/multimodal_embedding.py
backend/retrieval/image_retriever.py
```

### V5：多模态 RAG

目标：

- PDF 文本 + 图片 + 表格 + 页面截图联合检索
- VLM 综合回答
- 引用溯源

对应模块：

```text
backend/rag/multimodal_rag.py
backend/rag/context_builder.py
backend/models/vlm_client.py
```

### V6：Grounding DINO + SAM

目标：

- 用户用自然语言指定目标
- 开放词表检测
- mask 分割

对应模块：

```text
backend/vision/grounding_dino_detector.py
backend/vision/sam_segmenter.py
```

### V7：多模态 Agent

目标：

- Agent 自动选择工具
- 报错截图分析
- 搜索代码
- 生成 Patch

对应模块：

```text
backend/agents/
```

---

## 六、推荐技术栈

后端：

```text
Python
FastAPI
LangGraph / LangChain
LlamaIndex
Qdrant / Milvus
PostgreSQL
Redis
Celery
Docker
```

视觉：

```text
OpenCV
YOLO
Grounding DINO
SAM / SAM2
PaddleOCR
CLIP / SigLIP
```

大模型：

```text
Qwen-VL
InternVL
LLaVA
GPT-4o Vision
Qwen / DeepSeek / GLM
```

前端：

```text
Next.js / Vue
图片标注显示
PDF 预览
代码 diff 展示
聊天界面
```

---

## 七、简历写法

可以写：

> 设计并实现 OmniEngineer Copilot 多模态工程助手，支持 PDF、图片、视频、表格、代码仓库的统一解析、索引与问答。系统集成 OpenCV、YOLO、Grounding DINO、SAM、CLIP、VLM 与多模态 RAG，构建文本、图像、表格、代码多路召回与融合推理流程，并通过 Agent 工具调用实现报错截图分析、代码定位、文件读取和 Patch 生成。

---

## 八、注意

这个项目是学习型骨架，不是完整生产系统。你需要逐步替换：

- Mock LLM → 真实 LLM
- Mock VLM → 真实 VLM
- InMemory VectorStore → Qdrant / Milvus
- YOLO stub → Ultralytics YOLO
- SAM stub → segment-anything / SAM2
- GroundingDINO stub → 官方模型


---

## 九、真实模型接入版

本压缩包已经补充了真实模型适配器：

- `backend/vision/yolo_detector.py`：Ultralytics YOLO
- `backend/vision/grounding_dino_detector.py`：Transformers Grounding DINO
- `backend/vision/sam_segmenter.py`：Segment Anything
- `backend/vision/ocr_engine.py`：PaddleOCR
- `backend/embeddings/image_embedding.py`：CLIP 图文向量
- `backend/storage/vector_store.py`：Qdrant / Memory 双后端
- `backend/models/vlm_client.py`：OpenAI-compatible / Qwen 本地 VLM

详细步骤见：

```text
docs/占位补全操作手册.md
docs/真实模型接入架构.md
```
