import React, { useState } from "react";
import axios from "axios";

const API_BASE = "http://localhost:8000";

export default function Home() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [file, setFile] = useState<File | null>(null);

  async function uploadFile() {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    const res = await axios.post(`${API_BASE}/api/upload/`, form);
    setAnswer(JSON.stringify(res.data, null, 2));
  }

  async function askRag() {
    const res = await axios.post(`${API_BASE}/api/rag/ask`, {
      question,
      top_k: 5,
    });
    setAnswer(JSON.stringify(res.data, null, 2));
  }

  return (
    <main style={{ maxWidth: 960, margin: "40px auto", fontFamily: "Arial" }}>
      <h1>OmniEngineer Copilot</h1>
      <p>多模态 RAG + 视觉分析 + Agent 工具调用系统</p>

      <section style={{ marginTop: 24 }}>
        <h2>上传文件</h2>
        <input type="file" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        <button onClick={uploadFile} style={{ marginLeft: 8 }}>上传并入库</button>
      </section>

      <section style={{ marginTop: 24 }}>
        <h2>RAG 问答</h2>
        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          rows={4}
          style={{ width: "100%" }}
          placeholder="请输入问题，例如：这个文档主要讲了什么？"
        />
        <button onClick={askRag} style={{ marginTop: 8 }}>提问</button>
      </section>

      <section style={{ marginTop: 24 }}>
        <h2>结果</h2>
        <pre style={{ background: "#f5f5f5", padding: 16, whiteSpace: "pre-wrap" }}>
          {answer}
        </pre>
      </section>
    </main>
  );
}
