from __future__ import annotations#注解灵活

import base64# Base64 编码
from pathlib import Path
import requests

from backend.utils.config import (
    VLM_PROVIDER,
    QWEN_VL_MODEL,
    OPENAI_COMPATIBLE_BASE_URL,
    OPENAI_API_KEY,
    OPENAI_VISION_MODEL,
    get_device,
)

#self关键字代表整个类的对象的属性和方法，是全局

# VLMClient = 看图 AI（能看懂图片 + 回答问题，视觉语言模型）
# 这个类的使命：给它一张图 + 一个问题，它帮你分析图片内容（比如：图里有什么？这张图讲了什么？两张图有什么区别？）


class VLMClient:
    """Vision-language model adapter.

    Provider:
    - mock: 默认占位
    - openai_compatible: 使用 OpenAI-compatible chat completions API
    - qwen_local: 本地 transformers Qwen2.5-VL/Qwen3-VL
    """

    def __init__(self, provider: str | None = None):
        self.provider = provider or VLM_PROVIDER# 1. 确定使用哪种模式（在线/本地/ mock）
        self.device = get_device() # 2. 自动检测硬件：用 GPU 还是 CPU（全项目通用函数）
        self.model = None# 3. 本地模型占位（懒加载：用到的时候才加载，节省内存）
        self.processor = None# 4. 图片/文本处理器占位（千问VL模型专用，配套使用）

    def analyze_image(self, image_path: str, question: str = "请描述这张图片") -> dict:

        # 1. 如果配置用【在线大模型API】，调用在线推理方法
        if self.provider == "openai_compatible":
            return self._analyze_openai_compatible(image_path, question)

        # 2. 如果配置用【本地千问VL模型】，调用本地推理方法
        if self.provider == "qwen_local":
            return self._analyze_qwen_local(image_path, question)

        return {
            "backend": "mock-vlm",
            "image": image_path,
            "question": question,
            "answer": "当前是 VLM 占位回答。设置 VLM_PROVIDER=openai_compatible 或 qwen_local 可启用真实模型。",
        }


    def compare_images(self, image_a: str, image_b: str, question: str) -> dict:
        # 简化版：真实项目可把两张图一起传入多模态模型
        ans_a = self.analyze_image(image_a, "请描述第一张图")
        ans_b = self.analyze_image(image_b, "请描述第二张图")
        return {
            "backend": self.provider,# 用的什么模型（本地/在线）
            "image_a": image_a,
            "image_b": image_b,
            "question": question,
            "answer": f"图A：{ans_a.get('answer')}\n图B：{ans_b.get('answer')}\n请接入多图 VLM 后做严格对比。",#得到两种方式的字典里的answer答案
        }



#deepseek  v1模型能看图识图 在线模型
    def _analyze_openai_compatible(self, image_path: str, question: str) -> dict:
        # 1. 安全校验：如果没配置 接口地址/密钥，直接返回错误
        if not OPENAI_COMPATIBLE_BASE_URL or not OPENAI_API_KEY:
            return {
                "backend": "openai_compatible",
                "error": "OPENAI_COMPATIBLE_BASE_URL or OPENAI_API_KEY not set",
            }

        # 2. 🔥 核心唯一新知识点：图片转 Base64 编码
        b64 = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")

        # 3. 获取图片后缀（.jpg/.png），处理成服务器能识别的格式
        suffix = Path(image_path).suffix.lower().lstrip(".") or "png"
        mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix

        # 4. 拼接API地址 → 和 LLM 调用完全一样！
        url = OPENAI_COMPATIBLE_BASE_URL.rstrip("/") + "/chat/completions"

        # 5. 请求头（密钥鉴权）→ 和 LLM 调用完全一样！
        headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}

        # 6. 请求参数 → 99% 和 LLM 一样，仅多了图片内容
        payload = {
            "model": OPENAI_VISION_MODEL,# 看图模型名称
            "messages": [{
                "role": "user",
                # 重点：content 从纯文本，变成了【文本 + 图片】的组合
                "content": [
                    # 第一部分：你问AI的问题（文字）
                    {"type": "text", "text": question},
                    # 第二部分：传给AI的图片（固定格式：data:image/格式;base64,编码文本）
                    {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{b64}"}},
                ],
            }],
        }

        # 发送POST请求
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        # 报错直接抛出异常
        resp.raise_for_status()
        # 解析JSON结果，转成字典 底层调用loads()方法
        data = resp.json()
        # 提取AI回答
        answer = data["choices"][0]["message"]["content"]
        return {
            "backend": "openai_compatible",
            "model": OPENAI_VISION_MODEL,
            "image": image_path,
            "question": question,
            "answer": answer,
        }
    # # 1. 人类输入（和本地完全一样）
    # 图片路径 + 问题
    #
    # # 2. 图片转Base64（本地做的格式转换，在线换一种方式）
    # b64 = base64.b64encode(...)
    #
    # # 3. 构造云端能看懂的请求格式（替代 processor 模板）
    # payload = 构造OpenAI格式的消息
    #
    # # 4. 发给云端API（云端执行：模型推理+解码，你本地不用管）
    # resp = requests.post(...)
    #
    # # 5. 云端直接返回文字（跳过了generate+decode，云端帮你做完了）
    # answer = 接口返回的文本
    #
    # # 6. 输出结果（和本地完全一样）
    # return 回答











    """我给你逐个拆开讲，你装的这 4 个工具 分别是干嘛的，全部对应你写的 Qwen 本地模型代码，一个一个对应上，你马上就懂！
你安装的 4 个工具（纯白话版）
1. transformers → 🧠 核心大管家（最重要）
这是 HuggingFace 官方核心库，你代码里的：
python
运行
AutoProcessor
AutoModelForImageTextToText
全靠它才能运行！
它的工作：
加载模型
加载翻译官（processor）
统一管理所有 AI 大模型
没有它，你连模型都加载不出来。
2. accelerate → ⚡ GPU 加速器 / 显存管家
专门负责：
让模型在 显卡（GPU） 上跑
自动分配显存
防止显存爆炸
让模型跑得更快
对应你代码里的：
python
运行
device_map="auto"
没有它，模型要么跑不动，要么直接崩溃。
3. qwen-vl-utils → 🖼️ Qwen 视觉模型专属小助手
这是 阿里官方给 Qwen-VL 专门写的工具！
负责：
处理图片
处理对话格式
让文字 + 图片能正确输入千问模型
通用库没有，必须装，不然图片传不进去。
4. sentence-transformers → 📝 文本向量化工具（项目通用）
不是 Qwen 模型直接用，但你整个项目需要：
把文字变成向量
用于检索、知识库、匹配功能
属于项目配套工具。
最终总结（超级清晰）
👉 运行本地 Qwen 看图模型必须的 3 个工具
transformers → 加载模型
accelerate → 让模型在 GPU 跑
qwen-vl-utils → 处理图片 + 文字
👉 第 4 个是项目通用工具
sentence-transformers → 文本向量
最关键的一句话
这些工具都很小（几百 MB），不是模型本身。
工具装好 → 运行代码 → 自动下载 6GB 的 Qwen 模型本体（AI 大脑）
你现在工具已经配齐了！
再运行你的代码，就能 自动下载并使用本地 Qwen 模型 啦 ✅"""
    #安装Qwen模型依赖 python -m pip install transformers accelerate sentence-transformers qwen-vl-utils -i https://pypi.tuna.tsinghua.edu.cn/simple --timeout 60
    # 这两行代码会自动下载+缓存模型
    # processor = AutoProcessor.from_pretrained(QWEN_VL_MODEL, trust_remote_code=True)
    # model = AutoModelForImageTextToText.from_pretrained(
    #     QWEN_VL_MODEL,
    #     torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    #     device_map="auto",
    #     trust_remote_code=True
    # )

    # 🔥 核心作用：懒加载「本地千问VL看图模型」
    # 只有第一次调用看图时才加载，平时不占内存（和YOLO懒加载完全一致）
    def _load_qwen(self):
        # 1. 如果模型已经加载过了，直接跳过，不重复加载（节省性能）
        if self.model is not None:
            return

        # 2. 延迟导入库：不用本地模型时，不安装这些包也不会报错
        import torch#张量计算库
        from transformers import AutoProcessor, AutoModelForImageTextToText#Hugging Face的工程框架

        self.torch = torch#构造函数时变量初始化    torch这个变量是这个对象的属性

        #from_pretrained = 从「预训练好的成品模型」加载    # 加载现成训练好的 YOLO 模型model = YOLO("yolo11n.pt")这行代码 完全等价于 from_pretrained！
        self.processor = AutoProcessor.from_pretrained(QWEN_VL_MODEL, trust_remote_code=True)#AutoProcessor = 数据翻译官：把人类能看懂的「图片 + 文字」，翻译成 AI 能看懂的「数字矩阵」


        #AutoModelForImageTextToText = AI大脑：接收翻译好的数字，进行思考，然后输出人类能看懂的「文字回答」
        self.model = AutoModelForImageTextToText.from_pretrained(
            QWEN_VL_MODEL,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,# 模型放哪里运行
            trust_remote_code=True,
        )

        # 如果是CPU运行，手动把模型放到CPU上
        if self.device != "cuda":
            self.model.to(self.device)

        self.model.eval()#模型推理模式回答
        # train() 训练状态：用来 "学习知识"
        # eval() 准备推理状态，打开推理开关：用来 "干活输出结果"   关闭训练的随机层（Dropout等)
        # predict() / generate()：执行推理
# 当你执行model = YOLO("yolo11n.pt")时，YOLO库在加载完权重后，会自动执行：python运行self.model.eval()
# 并且在每次调用model.predict()时，还会用 @ smart_inference_mode()装饰器，自动切换到推理模式并关闭梯度计算。
# 因为 Hugging Face Transformers 库不会帮你做这件事！Transformers 库加载完模型后，默认是train()训练模式，必须你手动调用eval()切换到推理模式。




# """一、CUDA：AI 模型的 "超级加速器"
# 1. 最直白的定义
# CUDA 是 NVIDIA 显卡专属的 "并行计算平台"，简单说就是：
# 它是一座桥梁，让原本只能用来打游戏、画图的 NVIDIA 显卡，能用来跑 AI 模型，并且速度比 CPU 快 10-100 倍
# 2. 为什么 AI 离不开 CUDA？
# AI 模型的核心是矩阵乘法（比如千问 VL 看图时，要对图片的几百万个像素同时做计算），而 CPU 和 GPU 的设计完全不同：
# CPU：像 4-8 个博士，擅长处理复杂逻辑、串行任务，但人少，干不了大量重复活
# GPU：像 1000-10000 个小学生，每个人只会做简单计算，但人多，能同时干几万件事
# CUDA 就是让这一万个小学生能同时、有序地干活的指挥系统，专门用来加速 AI 这种 "大量重复计算" 的任务。
# 3. 对应你代码里的场景
# 你代码里的 get_device() 函数，第一优先级就是检测 CUDA：
# python运行
# if torch.cuda.is_available():
#     return "cuda"  # 有 NVIDIA 显卡，优先用 CUDA 加速
# 有 NVIDIA 显卡 → 用 CUDA，千问 VL 3B 模型推理一张图只要 0.5-1 秒
# 没有 NVIDIA 显卡 → 用 CPU，推理一张图要 10-30 秒，甚至更慢

# 二、两个 Auto 模式：完全不同的两个东西！
# 你代码里有两个 auto，作用天差地别，很多人都会搞混：
# 表格
# Auto 模式	出现位置	核心作用
# DEVICE="auto"	config.py 配置文件	自动选最快的硬件设备（显卡 / CPU）
# device_map="auto"	加载模型时的参数	自动把大模型拆分到不同硬件上
# 1. 第一个 Auto：DEVICE="auto"（硬件自动选择）
# 作用
# 自动检测你的电脑有什么硬件，优先用最快的那个，不用你手动写死用 CPU 还是 GPU。
# 检测顺序（你的代码里就是这么写的）
# plaintext
# 1. 有没有 NVIDIA 显卡？→ 有就用 cuda（最快）
# 2. 有没有苹果 M 系列芯片？→ 有就用 mps（次快）
# 3. 都没有 → 用 cpu（最慢，但保证能跑）
# 通俗比喻
# 就像你出门：
# 有车（CUDA）就开车
# 没车有电动车（MPS）就骑电动车
# 都没有就走路（CPU）
# 对应你代码里的配置
# python
# 运行
# # config.py 里的默认配置
# DEVICE = os.getenv("DEVICE", "auto")
# 你不用改任何代码，程序会自动适配你的电脑
# 如果你想强制用 CPU，只要把 .env 文件里的 DEVICE=cpu 就行

# 2. 第二个 Auto：device_map="auto"（模型自动分配）
# 作用
# 解决 "大模型太大，一张显卡放不下" 的问题，自动把模型的不同层，分配到不同的硬件上。
# 它具体做什么？
# 当你加载一个大模型（比如千问 VL 7B、Llama 3 8B）时：
# 先检测你的显卡有多少显存
# 把模型的前几层放到显卡上，直到显卡显存满了
# 剩下的层放到 CPU 内存里
# 如果 CPU 内存也满了，就放到硬盘的虚拟内存里（速度会变慢，但至少能跑）"""














    # 作用：用本地运行的千问VL模型分析图片，返回统一格式的结果
    def _analyze_qwen_local(self, image_path: str, question: str) -> dict:
        # 1. 容错加载：没装库/显存不够都不崩溃，还告诉你怎么修
        try:
            from PIL import Image# 延迟导入PIL，没装也不影响其他功能
            #PIL = Python Imaging Library（Python图像处理库），现在大家用的都是它的升级版Pillow（因为原版PIL已经停止更新了)

###############################################################################################################################

            # PIL（Pillow）    通用图像处理工具      简单易用、快速上手       打开图片传给Hugging Face模型（千问VL、CLIP）、简单格式转换
            # OpenCV          专业计算机视觉库       高性能、实时处理       视频处理、摄像头实时推理、复杂图像算法（边缘检测、轮廓提取）

###############################################################################################################################



            self._load_qwen()# 调用之前讲的懒加载方法，加载模型和处理器             self调用属性方法  属性，方法是全局的
        except Exception as e:
            return {
                "backend": "qwen_local",
                "error": f"Qwen local VLM unavailable: {e}",
                "how_to_fix": "安装 transformers>=4.57.0 accelerate qwen-vl-utils，并准备足够显存。",
            }

        # 2. 图片预处理：打开图片并转成模型接受的格式
        #convert()是格式转换器
        image = Image.open(image_path).convert("RGB")#以RGB形式打开图像

        # 3. 构造对话格式：和在线版OpenAI兼容格式几乎一模一样
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }]



        """先把你的问题 "润色" 成千问听得懂的话
        再把话和图片一起，翻译成 AI 能看懂的数字矩阵"""
        # 第一步：把人类的对话格式，转换成千问模型专属的"指令格式"
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        # 第二步：把"格式化后的文本+图片"一起，转换成AI能懂的数字张量(pt二进制pytorch格式文件)，搬到GPU/CPU上
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)






#model.eval()：关闭训练时的随机层（Dropout、BatchNorm），保证结果稳定
#torch.no_grad()：完全关闭梯度计算，告诉 PyTorch"我现在不需要训练，不用记录任何计算过程"
        with self.torch.no_grad():
            #generate()推理  执行时去掉跟踪路径
            generated_ids = self.model.generate(**inputs, max_new_tokens=512)





        #翻译batch_decode()   之前是把人类的文字转成 AI 能懂的数字，现在是把 AI 输出的数字，转成人类能懂的中文。
        output_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,#跳过特殊标记
            clean_up_tokenization_spaces=False,#不清理多余空格
        )[0]
        # 人类输入：图片 + "这张图里有什么？"text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        # ↓
        # Processor：转成数字张量inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.device)
        # inputs
        # ↓
        # model.generate()：生成回答的数字序列generated_ids = self.model.generate(**inputs, max_new_tokens=512)
        # generated_ids
        # ↓
        # Processor.batch_decode()：把数字转成中文   output_text = self.processor.batch_decode    用的self.processor = AutoProcessor.from_pretrained(QWEN_VL_MODEL, trust_remote_code=True)
        # output_text
        # ↓
        # 人类输出："这是一只白色的英国短毛猫，正趴在灰色的沙发上睡觉。"

        return {
            "backend": "qwen_local",
            "model": QWEN_VL_MODEL,
            "image": image_path,
            "question": question,
            "answer": output_text,
        }
