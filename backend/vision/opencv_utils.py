from pathlib import Path
import cv2#opencv库，专门处理图片
#图像预处理


#查看图片基本信息
def image_info(path: str | Path) -> dict:
    path = Path(path)#转成路径对象

    img = cv2.imread(str(path))#读取图片  将对象转为字符串类型
    """v2.imread() 读取的图片，本质根本不是 “图片文件”，而是一个 NumPy 三维数组："""


    if img is None:
        return {"path": str(path), "error": "cannot read image"}

    h, w = img.shape[:2]#获取图片的高和宽   左闭右开区间
    #灰度图只有高度和宽度
    #彩色图有高度，宽度，通道数（颜色通道）
    # img.shape[0] → 高度
    # img.shape[1] → 宽度
    # img.shape[2] → 通道数（只有彩色图才有！）

    return {
        "path": str(path),
        "width": w,
        "height": h,
        "channels": img.shape[2] if len(img.shape) == 3 else 1,#如果是高宽通道数都有，返回通道数；如果没有就返回1
    }


#等比例缩放图片
def resize_image(path: str | Path, width: int = 512) -> Path:#传入路径和宽度
    path = Path(path)#转为路径对象

    #imread是读取图片
    img = cv2.imread(str(path))#读取图片
    if img is None:
        raise ValueError(f"cannot read image: {path}")

    h, w = img.shape[:2]
    ratio = width / w#缩放系数

    #resize是改变图片大小
    target = cv2.resize(img, (width, int(h * ratio)))#等比例缩放，宽度不变

    #stem根茎
    #with_name是更改文件名
    out = path.with_name(path.stem + f"_resize_{width}" + path.suffix)#更改文件名

    #imwrite是保存
    cv2.imwrite(str(out), target)#将缩放后的图片，保存到新路径
    return out


#裁剪函数专门配合 YOLO 检测 + OCR 识别使用。    根据坐标，截取图片的指定区域（抠图），自动生成新图片，不破坏原图，是项目里 OCR 识别、目标提取的核心工具。
# OCR = 光学字符识别：把图片里的文字 → 变成可复制的文本。
def crop_image(path: str | Path, x1: int, y1: int, x2: int, y2: int) -> Path:
    path = Path(path)
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read image: {path}")


    #OpenCV图片裁剪必须先写Y（上下），再写X（左右）
    # 因为OpenCV 图片的结构：img.shape = (高度, 宽度, 通道)所以裁剪也必须遵循：先高 (Y)、后宽 (X)
    crop = img[y1:y2, x1:x2]#图片[ 上下范围 , 左右范围 ]


    out = path.with_name(path.stem + "_crop" + path.suffix)
    cv2.imwrite(str(out), crop)
    return out


#OCR预处理函数     把杂乱的图片 → 加工成【文字超清晰、无干扰】的黑白图，专门给 OCR 文字识别铺路，识别准确率直接翻倍
def preprocess_for_ocr(path: str | Path) -> Path:
    path = Path(path)
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read image: {path}")

    """所有图片都是由无数个小像素点组成的，每个像素有一个数字（0~255）：
    0 = 纯黑
    255 = 纯白
    中间数字 = 灰色（数字越小越黑）
    图像处理的本质：遍历所有像素，修改它们的数字！
    三步底层实现
    逐句拆解
    第一步：彩色图 → 灰度图 cv2.COLOR_BGR2GRAY
    底层原理：把3个颜色数字，合并成1个亮度数字
    彩色图的每个像素，有3个数字（OpenCV是 BGR顺序）：(蓝色值, 绿色值, 红色值)，比如(100, 150, 200)
    计算机用加权平均公式（贴合人眼视觉），把 3个数合成1个：灰度值 = 0.114×蓝 + 0.587×绿 + 0.299×红最终每个像素只剩1个数字（0
    ~255），图片变成黑白灰。
    目的  扔掉无用的颜色，只保留亮度信息，为后面二值化铺路。
    第二步：去噪点
    cv2.medianBlur(gray, 3)中值滤波
    底层原理：用「中间值」抹平孤立噪点这是OCR专用去噪，不模糊文字，只删脏点！计算机在图片上滑3×3的小窗口（覆盖9个像素）；
    把这9个像素的数字从小到大排序；取最中间的那个数字，替换窗口中心的像素；遍历完所有像素，噪点就没了。
    目的  删除扫描件 / 截图的小黑点、小白点，不破坏文字边缘。
    第三步：自适应二值化（最重要！）cv2.adaptiveThreshold
    底层原理：分区域算阈值，像素只留0或255
    
    普通二值化：全图用一个标准 → 阴影区域全黑，失效
    自适应二值化：每个小区域自己定标准，这是它的核心！
    
    分区域：用31×31的小窗口，遍历图片每一块；算本地阈值：用高斯算法，计算这个小区域的平均亮度；微调阈值：平均亮度 - 11（代码里的参数）；
    二值化判决：
    像素数字 ＞ 本地阈值 → 改成
    255（纯白）
    像素数字 ＜ 本地阈值 → 改成
    0（纯黑）"""
    # 第一步：彩色图 → 灰度图（去掉颜色，只留黑白灰）COLOR_BGR2GRAY是灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 第二步：灰度图去噪点（去掉图片上的小黑点、脏迹）
    # 对灰度图执行「中值滤波」滤波核大小 → 固定为奇数
    denoise = cv2.medianBlur(gray, 3)

    # 第三步：自适应二值化 → 生成【纯黑文字+纯白背景】的高清图   二值化 = 把图片变成「只有纯黑 + 纯白」两种颜色，
    # 二值化判决：
    # 像素数字 ＞ 本地阈值 → 改成255（纯白）
    # 像素数字 ＜ 本地阈值 → 改成0（纯黑）
    binary = cv2.adaptiveThreshold(
        denoise,# 输入：去噪后的灰度图
        255,# 白色的像素值
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,  # 自适应阈值算法（高斯加权），求小区域的平均亮度  本地阈值
        cv2.THRESH_BINARY,  # 模式：# 暗=黑，亮=白
        31,# 计算阈值的区域大小（固定参数）
        11,# 阈值微调参数（固定参数）   平均亮度 - 11
    )

    out = path.with_name(path.stem + "_ocr_preprocess.png")
    cv2.imwrite(str(out), binary)
    return out

#补充OCR
"""OCR：光学字符识别

简单说：图片里的文字 → 变成可复制的文本字符串。
照片、扫描件里的字是像素画面，不能复制、不能检索；
OCR 算法扫描图像，把画面上的汉字 / 字母提取成文字。"""












"""
# 这个函数到底是干嘛的？
**就是给图片「画框+写字」，让你能看懂AI识别出了什么东西！**

拿到 YOLO 算出的数字，直接翻译成你能看懂的图：
按数字画绿色方框
框上写物体名字
标置信度分数
---

# 举个最直观的例子
你给AI一张**有人有车的照片**，AI识别完了，只会输出一堆数字（坐标），你根本看不懂。

运行这个函数后：
1. **给人画一个绿色方框**圈出来
2. 方框上面写：`人:0.98`（98%确定是人）
3. **给车画一个绿色方框**圈出来
4. 方框上面写：`车:0.95`

最后生成一张**画好框的新图片**，你一眼就知道AI找到了啥。

---

# 核心两行代码翻译（纯大白话）
```python
# 画绿色的框
cv2.rectangle(图片, 左上角坐标, 右下角坐标, 绿色, 框的粗细)

# 在框上面写字（比如：人:0.98）
cv2.putText(图片, 内容, 位置, 绿色)
```

---

# 终极总结
**draw_boxes = AI的翻译官**
把AI识别出的**数字坐标**，变成你**能看懂的带框图片**！

"""

#我给你逐行超通俗、零基础吃透这个 draw_boxes 函数，它就是给图片画检测框、标名字、写分数的可视化工具，专门配合 YOLO 检测用
# 定义函数：输入图片路径 + 检测框列表，返回画好框的新图片路径
def draw_boxes(path: str | Path, boxes: list[dict]) -> Path:
    path = Path(path)
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read image: {path}")

#遍历每一个检测到的物体（一张图可能有多个物体）    boxes 是 YOLO 识别出来的所有物体列表，里面每一个 b 都是一个物体（比如一个人、一行文字、一个杯子）
    for b in boxes:

        # 取出物体的坐标：左上x1,y1 → 右下x2,y2
        x1, y1, x2, y2 = [int(v) for v in b.get("bbox", [0, 0, 0, 0])]#boxes 是 YOLO 识别出来的所有物体列表，里面每一个 b 都是一个物体（比如一个人、一行文字、一个杯子）

        # 取出物体的名字（比如：人、车、文字）,没有名字就默认叫 object
        label = b.get("label", "object")

        # 取出置信度（AI有多确定这是这个物体，0~1）
        score = b.get("confidence", 0)

        # img=在这张图上画 | (x1,y1)=左上角 | (x2,y2)=右下角 | (0,255,0)=绿色 | 2=线条粗细
        #画矩形框   rectangle 矩形
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        #写文字！（物体名字 + 分数）
        cv2.putText(
            img,# 在这张图上写
            f"{label}:{score:.2f}",# 文字内容：比如 人:0.98
            (x1, max(0, y1 - 5)), # 文字位置：框的上方，不超出图片顶部
            cv2.FONT_HERSHEY_SIMPLEX,# 系统自带字体
            0.6,# 文字大小
            (0, 255, 0),# 文字颜色：绿色
            2,# 文字粗细
        )

    # 用一个真实例子演示（秒懂！）
    # 假设YOLO识别出1个人，输出的物体信息是：
    # python运行
    # b = {
    #     "bbox": [50.2, 60.5, 200.8, 300.1],  # 坐标（小数）
    #     "label": "人",
    #     "confidence": 0.98
    # }
    # 代码执行过程：
    # x1, y1, x2, y2 → 转成整数：50, 60, 200, 300
    # label → 人
    # score → 0.98
    # 画框：在(50, 60)
    # 到(200, 300)
    # 画绿色粗框
    # 写字：框上方写
    # 人: 0.98

    out = path.with_name(path.stem + "_boxes.png")
    cv2.imwrite(str(out), img)
    return out
