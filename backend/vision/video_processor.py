from pathlib import Path
import cv2

#视频按时间抽取帧（截图）   从视频文件中，每隔 N 秒提取一张图片帧，保存到文件夹里，最后返回所有图片的路径列表。

def extract_frames(video_path: str | Path,  # 视频路径（可以是字符串/Path对象）
                   every_seconds: float = 1.0,# 每隔多少秒抽一帧，默认1秒
                   output_dir: str | Path | None = None# 保存图片的文件夹，不填则自动生成
                   ) -> list[str]:# 返回值：所有保存的图片路径列表

    # 1. 统一把视频路径转成Path对象（跨系统兼容，Windows/Mac/Linux都能用）
    video_path = Path(video_path)

    # 2. 设置输出文件夹：没指定的话，就用【视频名】作为文件夹名
    # 例：video.mp4 → 自动创建 video 文件夹
    output_dir = Path(output_dir) if output_dir else video_path.with_suffix("")#with_suffix（）改后缀

    # 3. 创建文件夹（parents=True：递归创建；exist_ok=True：已存在不报错）
    output_dir.mkdir(parents=True, exist_ok=True)


    """实例化一个对象视频读取的对象"""
    # 4. 用OpenCV的VideoCapture类造 ，实例化一个专属的视频读取对象 cap
    cap = cv2.VideoCapture(str(video_path))

    # 5. 如果视频打不开，直接抛错误
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")

    # 6. 获取视频的FPS（每秒有多少帧画面），获取失败默认25帧
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    # 7. 计算抽帧间隔：每隔多少帧保存一张
    # 公式：帧数 = FPS × 秒数，最小为1（防止0）
    interval = max(1, int(fps * every_seconds))
    frame_id = 0# 当前帧的编号（从0开始计数）
    saved = []# 保存所有图片的路径


    # 8. 循环读取视频的每一帧
    while True:
        # 读取一帧：ok=是否读取成功，frame=帧图片（就是你之前的img_bgr）
        ok, frame = cap.read()
        if not ok:# 读不到帧了（视频结束），退出循环
            break

        # 9. 关键：当前帧编号 能被 间隔 整除 → 保存这一帧     每 25 帧（1 秒）保存 1 张，完美实现定时抽帧！
        if frame_id % interval == 0:#% → 取模运算符（求余数）
            # 生成保存路径：文件夹/frame_000001.jpg （6位数字补零）
            out = output_dir / f"frame_{frame_id:06d}.jpg"

            # 保存图片（和你之前保存掩码的逻辑一模一样）
            cv2.imwrite(str(out), frame)

            # 把路径加入列表
            saved.append(str(out))

        frame_id += 1# 帧编号+1，读取下一帧

    # 10. 释放视频资源（必须写，否则占用文件）
    cap.release()
    return saved
