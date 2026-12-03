"""其他非标准接口（从 x86 版 yuntu-docimaxocr 迁移，推理走 NPU）。

- POST /yuntu/tools/cls/print_or_hand  判断文本框是手写体还是印刷体
- POST /yuntu/tools/cls/rotate         大角度方向分类（0/90/180/270）
- POST /ocr/sc                         场景/证据检出

返回格式与原 x86 服务保持一致：code 为字符串 "000000"，
probability 为置信度 * 1000 的整数。
"""

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING, Optional

from fastapi import APIRouter, File, Form, UploadFile

from ascend_ocr.image_utils import load_image

if TYPE_CHECKING:
    from ascend_ocr import AscendOCR

logger = logging.getLogger("api.other")

router = APIRouter(tags=["other"])

# Will be set by app.py lifespan
engine: Optional["AscendOCR"] = None


@router.post("/yuntu/tools/cls/print_or_hand")
async def cls_print_or_hand(file: UploadFile = File(...)):
    """判断一个文本框是手写体还是印刷体。"""
    file_id = str(uuid.uuid4())
    return_value = {
        "code": "000000",
        "data": {"sid": 0, "fileId": file_id, "contents": []},
    }
    try:
        classifier = engine.print_or_hand_classifier if engine else None
        if classifier is None:
            logger.error("print_or_hand 模型未配置")
            return return_value
        img = load_image(await file.read())
        for class_name, prob in classifier.classify(img):
            return_value["data"]["contents"].append({
                "className": class_name,
                "probability": int(prob * 1000),
            })
    except Exception:
        logger.exception("手写印刷判断失败")
    return return_value


@router.post("/yuntu/tools/cls/rotate")
async def cls_rotate(file: UploadFile = File(...)):
    """大角度方向分类，返回需要旋转的角度（0/90/180/270）。"""
    rotate = 0
    try:
        classifier = engine.classifier if engine else None
        if classifier is None:
            logger.error("大角度分类模型未配置")
            return rotate
        img = load_image(await file.read())
        angle, confidence = classifier.classify(img)
        # 置信度不足时不相信分类结果，按 0 度处理
        if confidence >= engine.config.rotate.rotate_min_confidence:
            rotate = angle
        logger.info("大角度分类: angle=%d, confidence=%.3f, rotate=%d", angle, confidence, rotate)
    except Exception:
        logger.exception("大角度分类调用失败")
    return rotate


@router.post("/ocr/sc")
async def ocr_sc(
    fileId: str = Form(...),
    file: UploadFile = File(...),
    returnSealText: bool = Form(False),
    ocrType: str = Form("ziyan"),
    debug: bool = Form(False),
):
    """场景/证据检出。returnSealText/ocrType/debug 仅为兼容原接口签名，暂不生效。"""
    return_value = {
        "code": "000000",
        "data": {"fileId": fileId, "contents": []},
    }
    try:
        detector = engine.scene_detector if engine else None
        if detector is None:
            logger.error("sc 检出模型未配置")
            return return_value
        img = load_image(await file.read())
        for det in detector.detect(img):
            return_value["data"]["contents"].append({
                "boundingBox": list(det.bbox),
                "className": det.class_name,
                "probability": int(det.score * 1000),
                "text": "",
            })
    except Exception:
        logger.exception("证据检出预测失败")
    return return_value


@router.post("/ocr/seal")
async def ocr_seal(file: UploadFile = File(...), debug: bool = Form(False)):
    """印章识别：sc 定位印章 -> seal_det 检测弯曲文字 -> rec 识别。

    返回结构与 x86 服务一致：contents[0] 为印章列表，每项含
    className=seal、probability、boundingBox 和 text 列表。
    """
    file_id = str(uuid.uuid4())
    return_value = {
        "code": "000000",
        "message": "处理成功",
        "data": {"fileId": file_id, "contents": []},
    }
    try:
        recognizer = engine.seal_recognizer if engine else None
        if recognizer is None:
            logger.error("印章识别模型未配置（需要 seal_det_model 和 sc_model）")
            return return_value
        img = load_image(await file.read())
        seals = []
        for seal in recognizer.recognize(img):
            seals.append({
                "className": "seal",
                "probability": int(seal.score * 1000),
                "boundingBox": [int(v) for v in seal.bbox],
                "text": [
                    {"text": text, "probability": int(score * 1000)}
                    for text, score in seal.texts
                ],
            })
        return_value["data"]["contents"].append(seals)
    except Exception:
        logger.exception("印章识别失败")
    return return_value
