# API 说明

启动：

```bash
uvicorn backend.app:app --reload --port 8000
```

## 上传文件

```http
POST /api/upload/
```

字段：

- file: 上传文件

## RAG 问答

```http
POST /api/rag/ask
```

Body:

```json
{
  "question": "这个文档讲了什么？",
  "top_k": 5
}
```

## 图片信息

```http
POST /api/vision/image-info
```

## YOLO 检测

```http
POST /api/vision/detect-yolo
```

## Grounding DINO 检测

```http
POST /api/vision/grounding-detect
```

字段：

- file
- prompt

## SAM 分割

```http
POST /api/vision/segment
```

字段：

- file
- prompt

## Agent 运行

```http
POST /api/agent/run
```

Body:

```json
{
  "task": "这个报错是什么原因？帮我生成修改方案",
  "repo_path": "datasets/sample_code_repo"
}
```
