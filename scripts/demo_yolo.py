from backend.vision.yolo_detector import YOLODetector


def main():
    image = "datasets/sample_images/demo.jpg"
    detector = YOLODetector()
    print(detector.detect(image))


if __name__ == "__main__":
    main()
