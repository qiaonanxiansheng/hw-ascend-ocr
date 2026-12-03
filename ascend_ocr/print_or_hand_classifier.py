"""印刷体/手写体分类（PaddleClas 2 类 OM 模型）。

预处理与原 x86 项目 servicess/print_or_hand_paddle_service.py 对齐：
BGR -> RGB、直接 resize 到 80x160（bilinear）、/255、ImageNet mean/std 归一化。
模型输出为 logits（未过 softmax），后处理做温度缩放 softmax
（temperature 与原服务一致，仅影响置信度数值分布，不影响 top1 类别）。

类别索引 0=print、1=hand，对外映射为 horizontal-print / horizontal-hand，
保持原接口 4 类命名的兼容（客户端按名称是否含 "hand" 判断）。
"""

import logging
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from .config import PrintOrHandConfig
from .model import AscendModel

logger = logging.getLogger(__name__)


class PrintOrHandClassifier:
    """Wraps the print/handwriting classification OM model."""

    def __init__(
        self,
        model_path: str,
        cfg: Optional[PrintOrHandConfig] = None,
        device_id: int = 0,
        decrypt_callback: Optional[Callable[[str], bytes]] = None,
    ):
        self.cfg = cfg or PrintOrHandConfig()
        self.model = AscendModel(
            model_path, device_id=device_id, decrypt_callback=decrypt_callback
        )

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """BGR 图像 -> (1, 3, H, W) float32 张量。"""
        target_h, target_w = self.cfg.input_shape
        resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        rgb = resized[..., ::-1].astype(np.float32) / 255.0
        rgb -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
        rgb /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
        return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[np.newaxis, ...])

    def classify(self, img: np.ndarray) -> List[Tuple[str, float]]:
        """
        对图像做印刷体/手写体分类。

        Args:
            img: BGR 图像。

        Returns:
            [(class_name, probability), ...] 全部类别按置信度降序。
        """
        tensor = self._preprocess(img)
        logits = self.model.infer([tensor])[0]
        if logits.ndim == 2:
            logits = logits[0]
        # 温度缩放 softmax（与原服务一致）
        exp_scores = np.exp(
            (logits - np.max(logits)) / self.cfg.temperature
        )
        probs = exp_scores / np.sum(exp_scores)
        order = np.argsort(probs)[::-1]
        return [
            (self.cfg.class_names[i] if i < len(self.cfg.class_names) else str(i),
             float(probs[i]))
            for i in order
        ]

    def release(self) -> None:
        self.model.release()
