from backend.vision.grounding_dino_detector import GroundingDINODetector
from backend.vision.sam_segmenter import SAMSegmenter


def main():
    image = "datasets/sample_images/demo.jpg"
    prompt = "object"
    gdino = GroundingDINODetector()
    sam = SAMSegmenter()
    boxes = gdino.detect(image, prompt).get("boxes", [])
    print("boxes:", boxes)
    print(sam.segment(image, boxes))


if __name__ == "__main__":
    main()
