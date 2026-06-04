from fastapi import APIRouter, UploadFile, File, Form

from backend.utils.file_utils import save_upload_file
from backend.vision.opencv_utils import image_info, preprocess_for_ocr
from backend.vision.yolo_detector import YOLODetector
from backend.vision.grounding_dino_detector import GroundingDINODetector
from backend.vision.sam_segmenter import SAMSegmenter
from backend.vision.ocr_engine import OCREngine
from backend.models.vlm_client import VLMClient

router = APIRouter()

yolo = YOLODetector()
grounding = GroundingDINODetector()
sam = SAMSegmenter()
ocr = OCREngine()
vlm = VLMClient()


@router.post("/image-info")
def get_image_info(file: UploadFile = File(...)):
    path = save_upload_file(file)
    return image_info(path)


@router.post("/ocr-preprocess")
def ocr_preprocess(file: UploadFile = File(...)):
    path = save_upload_file(file)
    out = preprocess_for_ocr(path)
    return {"input": str(path), "output": str(out)}


@router.post("/ocr")
def run_ocr(file: UploadFile = File(...)):
    path = save_upload_file(file)
    return ocr.read_text(path)


@router.post("/detect-yolo")
def detect_yolo(file: UploadFile = File(...)):
    path = save_upload_file(file)
    return yolo.detect(path)


@router.post("/grounding-detect")
def grounding_detect(file: UploadFile = File(...), prompt: str = Form(...)):
    path = save_upload_file(file)
    return grounding.detect(path, prompt)


@router.post("/segment")
def segment_with_prompt(file: UploadFile = File(...), prompt: str = Form("target object")):
    path = save_upload_file(file)
    boxes = grounding.detect(path, prompt).get("boxes", [])
    result = sam.segment(path, boxes=boxes)
    return {"prompt": prompt, "grounding_boxes": boxes, "sam_result": result}


@router.post("/analyze-image")
def analyze_image(file: UploadFile = File(...), question: str = Form("请描述这张图片")):
    path = save_upload_file(file)
    return vlm.analyze_image(str(path), question)
