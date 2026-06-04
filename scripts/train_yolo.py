"""YOLO training template.

Install:
    pip install ultralytics

Dataset format:
    data.yaml
    images/train
    images/val
    labels/train
    labels/val

Run:
    python scripts/train_yolo.py
"""


def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Please install ultralytics first: pip install ultralytics")
        return

    model = YOLO("yolo11n.pt")
    model.train(
        data="datasets/yolo_dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        project="runs/yolo",
        name="omni_yolo",
    )


if __name__ == "__main__":
    main()
