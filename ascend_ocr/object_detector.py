"""目标检测（YOLO det OM 模型，19 类）。

预处理与 ultralytics 检测推理对齐：letterbox（保持宽高比缩放到
input_size 内，灰边 114 居中填充）、BGR -> RGB、/255。
后处理：输出 [1, 4+nc, 8400]，cxcywh 解码 -> 置信度过滤 -> 按类别
NMS -> 坐标映射回原图。
"""

import logging
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from .config import ObjectDetConfig
from .model import AscendModel

logger = logging.getLogger(__name__)


@dataclass
class ObjectDetection:
    """单个检测目标。"""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) 原图坐标
    class_name: str
    score: float


class ObjectDetector:
    """Wraps the object detection OM model."""

    def __init__(
        self,
        model_path: str,
        cfg: Optional[ObjectDetConfig] = None,
        device_id: int = 0,
        decrypt_callback: Optional[Callable[[str], bytes]] = None,
    ):
        self.cfg = cfg or ObjectDetConfig()
        self.model = AscendModel(
            model_path, device_id=device_id, decrypt_callback=decrypt_callback
        )

    def _preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
        """
        Letterbox 预处理。

        Returns:
            (tensor, ratio, pad_w, pad_h)，tensor 为 (1, 3, size, size) float32。
        """
        size = self.cfg.input_size
        h, w = img.shape[:2]
        ratio = min(size / h, size / w)
        new_w = int(round(w * ratio))
        new_h = int(round(h * ratio))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_w = (size - new_w) / 2
        pad_h = (size - new_h) / 2
        top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
        left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right,
            cv2.BORDER_CONSTANT, value=(114, 114, 114),
        )

        rgb = padded[..., ::-1].astype(np.float32) / 255.0
        tensor = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[np.newaxis, ...])
        return tensor, ratio, left, top

    def _postprocess(
        self,
        output: np.ndarray,
        src_h: int,
        src_w: int,
        ratio: float,
        pad_w: float,
        pad_h: float,
    ) -> List[ObjectDetection]:
        """[1, 4+nc, N] -> 置信度过滤 -> 按类 NMS -> 映射回原图坐标。"""
        if output.ndim == 3:
            output = output[0]
        output = output.T  # [N, 4+nc]

        boxes_cxcywh = output[:, :4]
        class_scores = output[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(output)), class_ids]

        mask = scores > self.cfg.score_threshold
        boxes_cxcywh = boxes_cxcywh[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]
        if len(scores) == 0:
            return []

        # cxcywh -> xywh（NMS 输入格式）
        x1 = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] / 2
        y1 = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] / 2
        boxes_xywh = np.stack(
            [x1, y1, boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]], axis=1
        )

        # 按类别分别 NMS（与 ultralytics 行为一致）
        keep: List[int] = []
        for cid in np.unique(class_ids):
            idxs = np.where(class_ids == cid)[0]
            nms_idx = cv2.dnn.NMSBoxes(
                boxes_xywh[idxs].tolist(),
                scores[idxs].tolist(),
                self.cfg.score_threshold,
                self.cfg.nms_threshold,
            )
            if len(nms_idx) > 0:
                keep.extend(idxs[np.asarray(nms_idx).flatten()].tolist())

        # 按置信度降序、限制数量（ultralytics 输出按分数降序）
        keep.sort(key=lambda i: float(scores[i]), reverse=True)
        keep = keep[: self.cfg.max_detections]

        results = []
        for i in keep:
            bx1 = (float(boxes_xywh[i, 0]) - pad_w) / ratio
            by1 = (float(boxes_xywh[i, 1]) - pad_h) / ratio
            bx2 = (float(boxes_xywh[i, 0] + boxes_xywh[i, 2]) - pad_w) / ratio
            by2 = (float(boxes_xywh[i, 1] + boxes_xywh[i, 3]) - pad_h) / ratio

            x1_out = max(0, min(src_w, int(round(bx1))))
            y1_out = max(0, min(src_h, int(round(by1))))
            x2_out = max(0, min(src_w, int(round(bx2))))
            y2_out = max(0, min(src_h, int(round(by2))))
            if x2_out <= x1_out or y2_out <= y1_out:
                continue

            cid = int(class_ids[i])
            results.append(ObjectDetection(
                bbox=(x1_out, y1_out, x2_out, y2_out),
                class_name=self.cfg.class_names[cid] if cid < len(self.cfg.class_names) else str(cid),
                score=float(scores[i]),
            ))
        return results

    def detect(self, img: np.ndarray) -> List[ObjectDetection]:
        """
        检测图像中的目标。

        Args:
            img: BGR 图像。

        Returns:
            ObjectDetection 列表，按置信度降序。
        """
        src_h, src_w = img.shape[:2]
        tensor, ratio, pad_w, pad_h = self._preprocess(img)
        outputs = self.model.infer([tensor])
        detections = self._postprocess(outputs[0], src_h, src_w, ratio, pad_w, pad_h)
        logger.info("目标检测: %d 个目标", len(detections))
        return detections

    def release(self) -> None:
        self.model.release()
