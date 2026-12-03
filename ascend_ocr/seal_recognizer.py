"""印章识别流水线：目标检测定位印章 -> seal_det 检测弯曲文字 -> rec 识别。

对应 x86 服务 /api/seal（paddleocr.SealRecognition）的 Ascend 实现：
- 印章区域由目标检测模型的 zhang-* 类检测（替代原 PP-DocLayout 版面检测）
- 印章内弯曲文字由 PP-OCRv4_server_seal_det（DB, poly 框）检测
- 文字识别复用通用 rec 模型（PP-OCRv6 字典兼容）
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from .config import SealConfig
from .object_detector import ObjectDetector
from .seal_rectifier import poly_rect_crop
from .text_detector import TextDetector
from .text_recognizer import TextRecognizer

logger = logging.getLogger(__name__)


@dataclass
class SealResult:
    """单个印章的检测与识别结果。"""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) 原图坐标
    score: float                     # 检测置信度
    texts: List[Tuple[str, float]] = field(default_factory=list)  # (文字, 置信度)

    def __repr__(self) -> str:
        return f"SealResult(bbox={self.bbox}, score={self.score:.3f}, texts={self.texts})"


class SealRecognizer:
    """印章识别：复用 ObjectDetector 与 TextRecognizer，内部持有 seal_det 检测器。"""

    def __init__(
        self,
        object_detector: ObjectDetector,
        text_recognizer: TextRecognizer,
        seal_det_model_path: str,
        cfg: Optional[SealConfig] = None,
        device_id: int = 0,
        decrypt_callback: Optional[Callable[[str], bytes]] = None,
    ):
        self.cfg = cfg or SealConfig()
        self._detector = object_detector
        self._rec = text_recognizer
        self._det = TextDetector(
            seal_det_model_path,
            cfg=self.cfg.det,
            device_id=device_id,
            decrypt_callback=decrypt_callback,
        )

    def recognize(self, img: np.ndarray) -> List[SealResult]:
        """
        检测图中所有印章并识别其文字。

        Args:
            img: BGR 图像。

        Returns:
            SealResult 列表，按检测置信度降序。
        """
        t0 = time.perf_counter()
        detections = [
            d for d in self._detector.detect(img)
            if d.class_name.startswith(self.cfg.seal_class_prefix)
        ]
        logger.info("印章检测: %d 个 (前缀 %s)", len(detections), self.cfg.seal_class_prefix)

        img_h, img_w = img.shape[:2]
        results = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            mx = int((x2 - x1) * self.cfg.crop_margin)
            my = int((y2 - y1) * self.cfg.crop_margin)
            cx1 = max(0, x1 - mx)
            cy1 = max(0, y1 - my)
            cx2 = min(img_w, x2 + mx)
            cy2 = min(img_h, y2 + my)
            crop = img[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue

            boxes = self._det.detect(crop)
            texts: List[Tuple[str, float]] = []
            if boxes:
                # 弯曲文字条带矫正（对齐 x86 paddlex 流水线）
                images = [poly_rect_crop(crop, box) for box in boxes]
                rec_results = self._rec.recognize_batch(images)
                texts = [(text, score) for text, score in rec_results if text]

            results.append(SealResult(bbox=det.bbox, score=det.score, texts=texts))
            logger.info(
                "  印章 %s bbox=%s score=%.3f, 文字 %d 段",
                det.class_name, det.bbox, det.score, len(texts),
            )

        logger.info("印章识别完成: %d 个, 总耗时 %.1fms",
                    len(results), (time.perf_counter() - t0) * 1000)
        return results

    def release(self) -> None:
        self._det.release()
