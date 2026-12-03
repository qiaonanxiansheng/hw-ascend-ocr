"""
High-level OCR engine that orchestrates classification, detection and recognition.

Architecture:
    - _ocr_core(img): 纯检测+裁剪+识别，不含角度分类（内部方法，零额外开销）
    - ocr(image, use_rotate): 全文 OCR，可选大角度分类
    - layout_ocr(image, use_rotate): 版面分析 + OCR + 文本聚类
"""

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .angle_classifier import AngleClassifier
from .config import OCRConfig
from .exceptions import AscendOCRError
from .image_utils import draw_boxes, load_image
from .layout_analyzer import LayoutAnalyzer, LayoutRegion
from .print_or_hand_classifier import PrintOrHandClassifier
from .object_detector import ObjectDetector
from .seal_recognizer import SealRecognizer, SealResult
from .table_recognizer import (
    TableRecognizer,
    TableStructure,
    TableCell,
    DetectedBox,
    assign_cells_to_tables,
    assign_text_to_cells,
    find_cols,
    find_rows,
    generate_html,
)
from .text_detector import TextDetector
from .text_recognizer import TextRecognizer

logger = logging.getLogger(__name__)


# 不需要 OCR 的版面元素类型
_SKIP_OCR_CLASSES = frozenset({
    "image", "seal", "chart", "table", "watermark",
    "header_image", "footer_image",
})


def _rotate_pts_back(pts: np.ndarray, angle: int, orig_h: int, orig_w: int) -> np.ndarray:
    """
    将旋转坐标映射回原图坐标系（就地修改）。

    Args:
        pts: shape (N, 2) 的坐标数组，直接修改
        angle: 旋转角度
        orig_h, orig_w: 原图尺寸
    """
    if angle == 90:
        x, y = pts[:, 0].copy(), pts[:, 1].copy()
        pts[:, 0] = orig_w - 1 - y
        pts[:, 1] = x
    elif angle == 180:
        pts[:, 0] = orig_w - 1 - pts[:, 0]
        pts[:, 1] = orig_h - 1 - pts[:, 1]
    elif angle == 270:
        x, y = pts[:, 0].copy(), pts[:, 1].copy()
        pts[:, 0] = y
        pts[:, 1] = orig_h - 1 - x


@dataclass
class OCRResult:
    """Result of OCR for a single text box."""

    box: np.ndarray
    text: str
    score: float

    def __repr__(self) -> str:
        return f"OCRResult(text={self.text!r}, score={self.score:.3f})"


def _sort_results(results: List[OCRResult]) -> None:
    """按阅读顺序排序：先按 y（行），同行按 x（列）。原地排序。"""
    if not results:
        return
    boxes = [r.box.reshape(-1, 2) for r in results]
    # 用全局中位行高作为统一的「行」分组粒度。
    # 之前用每个框自身高度做除数，框高差异大时会把靠下的行错误排到上面。
    heights = [max(float(b[:, 1].max() - b[:, 1].min()), 1.0) for b in boxes]
    median_h = float(np.median(heights)) if heights else 1.0
    keys = []
    for i, b in enumerate(boxes):
        cy = float(b[:, 1].mean())  # 框中心 y
        cx = float(b[:, 0].mean())  # 框中心 x
        row = round(cy / max(median_h * 0.5, 1.0))
        keys.append((row, cx, i))  # i 作为 tiebreaker，避免比较 OCRResult
    keys.sort()
    results[:] = [results[k[2]] for k in keys]


def _box_overlap_ratio(
    bx1: float, by1: float, bx2: float, by2: float,
    rx1: int, ry1: int, rx2: int, ry2: int,
) -> float:
    """计算 bbox 交集占 bbox 面积的比例（纯标量运算，无 numpy 开销）。"""
    box_area = max(bx2 - bx1, 0) * max(by2 - by1, 0)
    if box_area <= 0:
        return 0.0
    ix1 = max(bx1, rx1)
    iy1 = max(by1, ry1)
    ix2 = min(bx2, rx2)
    iy2 = min(by2, ry2)
    inter = max(ix2 - ix1, 0) * max(iy2 - iy1, 0)
    return inter / box_area


def _cluster_text_to_regions(
    results: List[OCRResult],
    regions: List[LayoutRegion],
) -> Dict[int, List[OCRResult]]:
    """
    将 OCR 文本行聚类到对应的版面区域。

    对每个文本行，计算其与所有版面区域的交集占比，分配到占比最高的区域。
    占比低于 min_overlap 的文本行不分配。

    Args:
        results: OCR 识别结果列表
        regions: 版面区域列表

    Returns:
        {region_index: [OCRResult, ...]} 映射
    """
    min_overlap = 0.3
    clusters: Dict[int, List[OCRResult]] = {}

    # 预过滤：只保留需要聚类的文本类区域
    text_regions = [
        (ri, region.bbox)
        for ri, region in enumerate(regions)
        if region.class_name not in _SKIP_OCR_CLASSES
    ]

    # 预计算每个文本行的 AABB（避免在内层循环中重复 reshape+min/max）
    result_aabbs = []
    for r in results:
        pts = r.box.reshape(-1, 2)
        result_aabbs.append((pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()))

    for r, (bx1, by1, bx2, by2) in zip(results, result_aabbs):
        best_idx = -1
        best_overlap = 0.0
        for ri, (rx1, ry1, rx2, ry2) in text_regions:
            overlap = _box_overlap_ratio(bx1, by1, bx2, by2, rx1, ry1, rx2, ry2)
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = ri
        if best_idx >= 0 and best_overlap >= min_overlap:
            clusters.setdefault(best_idx, []).append(r)

    return clusters


class AscendOCR:
    """
    End-to-end OCR engine for Ascend NPU.

    Usage::

        engine = AscendOCR(
            det_model="models/det.om",
            rec_model="models/rec.om",
            rotate_model="models/rotate.om",
            rec_char_dict="configs/ppocr_keys_v1.txt",
        )
        result = engine.ocr("./image.png")
        for item in result:
            print(item.box, item.text, item.score)
    """

    def __init__(self, config: Optional[OCRConfig] = None, **overrides):
        """
        Args:
            config: ``OCRConfig`` instance. If omitted, a default config is used.
            **overrides: Keyword shortcuts for common config fields, e.g.
                ``det_model=..., rec_model=..., rotate_model=..., device_id=...``.
        """
        if config is None:
            config = OCRConfig()

        # Apply simple keyword overrides.
        for key, value in overrides.items():
            if hasattr(config, key):
                setattr(config, key, value)
            else:
                raise AscendOCRError(f"Unknown OCRConfig field: {key}")

        self.config = config
        self._validate_config()

        # Build sub-modules lazily so missing optional models don't crash init.
        self._detector: Optional[TextDetector] = None
        self._recognizer: Optional[TextRecognizer] = None
        self._classifier: Optional[AngleClassifier] = None
        self._layout_analyzer: Optional[LayoutAnalyzer] = None
        self._table_recognizer: Optional[TableRecognizer] = None
        self._print_or_hand_classifier: Optional[PrintOrHandClassifier] = None
        self._object_detector: Optional[ObjectDetector] = None
        self._seal_recognizer: Optional[SealRecognizer] = None

    def _validate_config(self) -> None:
        if self.config.det_model is None:
            raise AscendOCRError("det_model is required")
        if self.config.rec_model is None:
            raise AscendOCRError("rec_model is required")
        if self.config.use_rotate and self.config.rotate_model is None:
            logger.warning(
                "use_rotate=True but rotate_model is not provided; disabling rotation"
            )
            self.config.use_rotate = False

    @property
    def detector(self) -> TextDetector:
        if self._detector is None:
            self._detector = TextDetector(
                self.config.det_model,
                cfg=self.config.det,
                device_id=self.config.device_id,
                decrypt_callback=self.config.decrypt_callback,
            )
        return self._detector

    @property
    def recognizer(self) -> TextRecognizer:
        if self._recognizer is None:
            self._recognizer = TextRecognizer(
                self.config.rec_model,
                char_dict_path=self.config.rec_char_dict,
                cfg=self.config.rec,
                device_id=self.config.device_id,
                decrypt_callback=self.config.decrypt_callback,
            )
        return self._recognizer

    @property
    def classifier(self) -> Optional[AngleClassifier]:
        if self._classifier is None and self.config.use_rotate:
            self._classifier = AngleClassifier(
                self.config.rotate_model,
                cfg=self.config.rotate,
                device_id=self.config.device_id,
                decrypt_callback=self.config.decrypt_callback,
            )
        return self._classifier

    @property
    def layout_analyzer(self) -> Optional[LayoutAnalyzer]:
        if self._layout_analyzer is None and self.config.layout_model:
            self._layout_analyzer = LayoutAnalyzer(
                self.config.layout_model,
                device_id=self.config.device_id,
                decrypt_callback=self.config.decrypt_callback,
            )
        return self._layout_analyzer

    @property
    def table_recognizer(self) -> Optional[TableRecognizer]:
        if self._table_recognizer is None and self.config.table_model:
            self._table_recognizer = TableRecognizer(
                self.config.table_model,
                cfg=self.config.table,
                device_id=self.config.device_id,
                decrypt_callback=self.config.decrypt_callback,
            )
        return self._table_recognizer

    @property
    def print_or_hand_classifier(self) -> Optional[PrintOrHandClassifier]:
        if self._print_or_hand_classifier is None and self.config.print_or_hand_model:
            self._print_or_hand_classifier = PrintOrHandClassifier(
                self.config.print_or_hand_model,
                cfg=self.config.print_or_hand,
                device_id=self.config.device_id,
                decrypt_callback=self.config.decrypt_callback,
            )
        return self._print_or_hand_classifier

    @property
    def object_detector(self) -> Optional[ObjectDetector]:
        if self._object_detector is None and self.config.object_det_model:
            self._object_detector = ObjectDetector(
                self.config.object_det_model,
                cfg=self.config.object_det,
                device_id=self.config.device_id,
                decrypt_callback=self.config.decrypt_callback,
            )
        return self._object_detector

    @property
    def seal_recognizer(self) -> Optional[SealRecognizer]:
        if (self._seal_recognizer is None
                and self.config.seal_det_model
                and self.config.object_det_model):
            self._seal_recognizer = SealRecognizer(
                object_detector=self.object_detector,
                text_recognizer=self.recognizer,
                seal_det_model_path=self.config.seal_det_model,
                cfg=self.config.seal,
                device_id=self.config.device_id,
                decrypt_callback=self.config.decrypt_callback,
            )
        return self._seal_recognizer

    # ------------------------------------------------------------------
    # 核心 OCR 管线（不含角度分类，零额外开销）
    # ------------------------------------------------------------------

    def _ocr_core(self, img: np.ndarray) -> Tuple[List[OCRResult], float]:
        """
        纯 OCR 管线：检测 → 裁剪 → 识别。

        不含角度分类、不含模型加载检查、不含原图坐标映射。
        用于 layout_ocr 中对每个区域的 OCR，避免重复走角度分类。

        Args:
            img: 已经转正的 BGR 图像

        Returns:
            (results, t_rec_ms) 其中 results 已按阅读顺序排序
        """
        t_det_start = time.perf_counter()

        # 小图优化：高度 < 30 像素的单行文本图（如条形码下方编号、小字段截图），
        # 检测模型几乎不可能检出有效框，直接跳过检测，把整图当一行送识别。
        h, w = img.shape[:2]
        if h < 30:
            t_rec_start = time.perf_counter()
            rec_results = self.recognizer.recognize_batch([img])
            t_rec = time.perf_counter() - t_rec_start
            text, score = rec_results[0]
            box = np.array(
                [[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32
            )
            logger.debug("[小图模式] 高度 %d < 30, 跳过检测直接识别", h)
            return [OCRResult(box=box, text=text, score=score)], t_rec * 1000

        # 1. 文字检测
        boxes = self.detector.detect(img)
        if not boxes:
            return [], 0.0

        # 2. 裁剪文本行
        crops = self.detector.crop_text_lines(img, boxes)
        images = [crop for crop, _ in crops]
        boxes = [box for _, box in crops]

        t_det = time.perf_counter() - t_det_start

        # 3. 文字识别
        t0 = time.perf_counter()
        rec_results = self.recognizer.recognize_batch(images)
        t_rec = time.perf_counter() - t0

        # 4. 组装结果并排序（过滤识别为空的噪点框）
        results = [
            OCRResult(box=box, text=text, score=score)
            for box, (text, score) in zip(boxes, rec_results)
            if text
        ]
        _sort_results(results)

        return results, t_rec * 1000

    # ------------------------------------------------------------------
    # 全文 OCR
    # ------------------------------------------------------------------

    def ocr(
        self,
        image: Union[str, bytes, np.ndarray],
        use_rotate: Optional[bool] = None,
        return_visualization: bool = False,
    ):
        """
        Run the full OCR pipeline on an image.

        Args:
            image: Local path, HTTP(S) URL, raw bytes, or numpy array.
            use_rotate: 是否进行大角度分类并转正。None 时使用 config 默认值。
            return_visualization: If True, also return an annotated image.

        Returns:
            If ``return_visualization`` is False: ``(list_of_OCRResult, angle)``.
            If True: ``(list_of_OCRResult, angle, visualization_image)``.
        """
        if use_rotate is None:
            use_rotate = self.config.use_rotate

        orig_img = load_image(image)
        orig_h, orig_w = orig_img.shape[:2]
        logger.info("OCR 开始, 输入图片: %s", orig_img.shape)

        # 预加载模型（懒加载），不计入 OCR 耗时
        _ = self.detector
        _ = self.recognizer
        if use_rotate:
            _ = self.classifier

        t_total = time.perf_counter()

        # 1. 大角度分类和转正
        angle = 0
        img = orig_img
        if use_rotate:
            rotator = self.classifier
            if rotator is not None:
                t0 = time.perf_counter()
                img, angle, rotate_conf = rotator.rotate_to_upright(img)
                t_rotate = time.perf_counter() - t0
                logger.info("[角度分类] 角度: %d°, 置信度: %.3f, 耗时: %.1fms", angle, rotate_conf, t_rotate * 1000)
            else:
                logger.debug("[角度分类] 分类器未加载，跳过")
        else:
            logger.debug("[角度分类] 已禁用，跳过")

        # 2. 核心 OCR（检测 + 识别）
        t0 = time.perf_counter()
        results, t_rec_ms = self._ocr_core(img)
        t_core = time.perf_counter() - t0

        if not results:
            logger.info("[文字检测] 未检测到文字, 耗时: %.1fms", t_core * 1000)
            if return_visualization:
                return [], angle, orig_img
            return [], angle

        logger.info("[文字检测] 检测到 %d 个文字区域", len(results))

        # 3. 将检测框坐标映射回原图坐标系
        if angle != 0:
            for r in results:
                _rotate_pts_back(r.box, angle, orig_h, orig_w)

        logger.info("[文字识别] 识别 %d 行, 识别耗时: %.1fms", len(results), t_rec_ms)
        for idx, r in enumerate(results, 1):
            logger.debug("  %2d. 置信度: %.3f, 文字: %s", idx, r.score, r.text)
        t_total = time.perf_counter() - t_total
        logger.info("OCR 完成, 共 %d 行文字, 总耗时: %.1fms", len(results), t_total * 1000)

        if return_visualization:
            vis = draw_boxes(
                orig_img,
                [r.box for r in results],
                texts=[r.text for r in results],
            )
            return results, angle, vis
        return results, angle

    def ocr_text_only(
        self,
        image: Union[str, bytes, np.ndarray],
        use_rotate: Optional[bool] = None,
    ) -> List[str]:
        """Convenience method returning only the recognized text strings."""
        results, _angle = self.ocr(image, use_rotate=use_rotate)
        return [r.text for r in results]

    # ------------------------------------------------------------------
    # 印章识别（目标检测定位 + seal_det 弯曲文字检测 + rec 识别）
    # ------------------------------------------------------------------

    def seal_ocr(
        self,
        image: Union[str, bytes, np.ndarray],
    ) -> List[SealResult]:
        """
        检测图中所有印章并识别印章上的文字。

        Args:
            image: Local path, HTTP(S) URL, raw bytes, or numpy array.

        Returns:
            SealResult 列表，每项含印章 bbox、检测置信度和文字段列表。
        """
        recognizer = self.seal_recognizer
        if recognizer is None:
            raise AscendOCRError(
                "seal_det_model 或 object_det_model 未配置，无法进行印章识别"
            )
        img = load_image(image)
        return recognizer.recognize(img)

    # ------------------------------------------------------------------
    # 版面分析 + OCR + 文本聚类
    # ------------------------------------------------------------------

    def layout_ocr(
        self,
        image: Union[str, bytes, np.ndarray],
        use_rotate: Optional[bool] = None,
        score_threshold: float = 0.5,
    ) -> Tuple[
        List[LayoutRegion],
        List[Tuple[LayoutRegion, List[OCRResult]]],
        Dict[int, List[OCRResult]],
        int,
    ]:
        """
        版面分析 + 全图 OCR + 文本聚类 + 表格结构识别。

        流程：
        1. 大角度分类 → 转正整图（一次性）
        2. 版面分析（在转正后的图上）
        3. 全图文字检测 + 识别（一次性，不按区域裁剪）
        4. 文本聚类：将文本行分配到对应的版面元素
        5. 表格区域：裁剪 → 表格模型检测单元格 → 分配文字 → 行列聚类 → 生成 HTML
        6. 坐标映射回原图

        Args:
            image: Local path, HTTP(S) URL, raw bytes, or numpy array.
            use_rotate: 是否进行大角度分类并转正。None 时使用 config 默认值。
            score_threshold: Minimum confidence for layout regions.

        Returns:
            (regions, region_ocr_results, clusters, angle) where:
            - regions: 所有检测到的 LayoutRegion 列表。
            - region_ocr_results: [(LayoutRegion, [OCRResult, ...]), ...] 需要 OCR 的区域。
            - clusters: {region_index: [OCRResult, ...]} 文本聚类结果。
            - angle: 检测到的旋转角度。
        """
        if self.layout_analyzer is None:
            raise AscendOCRError("layout_model is not configured")

        if use_rotate is None:
            use_rotate = self.config.use_rotate

        orig_img = load_image(image)
        orig_h, orig_w = orig_img.shape[:2]
        logger.info("Layout OCR 开始, 输入图片: %s", orig_img.shape)

        # 预加载所有模型
        _ = self.detector
        _ = self.recognizer
        if use_rotate:
            _ = self.classifier
        _ = self.layout_analyzer

        t_total = time.perf_counter()

        # 1. 大角度分类 → 转正整图（只做一次）
        angle = 0
        img = orig_img
        if use_rotate:
            rotator = self.classifier
            if rotator is not None:
                t0 = time.perf_counter()
                img, angle, rotate_conf = rotator.rotate_to_upright(img)
                t_rotate = time.perf_counter() - t0
                logger.info("[角度分类] 角度: %d°, 置信度: %.3f, 耗时: %.1fms", angle, rotate_conf, t_rotate * 1000)
            else:
                logger.debug("[角度分类] 分类器未加载，跳过")
        else:
            logger.debug("[角度分类] 已禁用，跳过")

        # 2. 版面分析（在转正后的图上）
        t0 = time.perf_counter()
        regions = self.layout_analyzer.analyze(img, score_threshold=score_threshold)
        t_layout = time.perf_counter() - t0
        logger.info("[版面分析] 检测到 %d 个区域, 耗时: %.1fms", len(regions), t_layout * 1000)

        # 3. 全图文字检测 + 识别（一次性）
        t0 = time.perf_counter()
        all_results, t_rec_ms = self._ocr_core(img)
        t_ocr = time.perf_counter() - t0
        logger.info("[全图OCR] 检测到 %d 行文字, 耗时: %.1fms", len(all_results), t_ocr * 1000)

        # 4. 文本聚类：将文本行分配到版面区域（在转正坐标系中进行）
        #    表格区域的文本行也会被聚类到这里，后面会被表格结构替代
        clusters = _cluster_text_to_regions(all_results, regions)

        # 5. 表格区域：裁剪 → 表格模型 → 单元格检测 → 文字分配 → 行列聚类 → HTML
        table_indices = [ri for ri, r in enumerate(regions) if r.class_name == "table"]
        if table_indices and self.table_recognizer is not None:
            _ = self.table_recognizer
            cell_overlap = self.config.table.text_cell_overlap
            img_h, img_w = img.shape[:2]

            for ri in table_indices:
                region = regions[ri]
                rx1, ry1, rx2, ry2 = region.bbox

                # 裁剪表格区域
                cx1 = max(0, rx1)
                cy1 = max(0, ry1)
                cx2 = min(img_w, rx2)
                cy2 = min(img_h, ry2)
                crop = img[cy1:cy2, cx1:cx2]
                if crop.size == 0:
                    continue

                t_table_start = time.perf_counter()

                # 表格模型检测（只取单元格，忽略表格区域检测）
                cells, _ = self.table_recognizer.detect(crop)

                if cells:
                    # 将单元格坐标从裁剪空间映射到全图空间
                    for cell in cells:
                        bx1, by1, bx2, by2 = cell.bbox
                        cell.bbox = (bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1)

                    # 筛选落在表格区域内的 OCR 文本行
                    table_results = [
                        r for r in all_results
                        if _box_overlap_ratio(
                            *self._result_aabb(r), rx1, ry1, rx2, ry2,
                        ) > 0.3
                    ]

                    # 将文字分配到单元格
                    outside = assign_text_to_cells(
                        cells, table_results, overlap_threshold=cell_overlap,
                    )

                    # 行列聚类
                    min_h = min(c.height for c in cells)
                    min_w = min(c.width for c in cells)
                    rows = find_rows(cells, min_h * 0.5)
                    cols = find_cols(cells, min_w * 0.5)

                    # 按阅读顺序排序
                    cells.sort(key=lambda c: (c.rowstart, c.colstart))

                    # 生成 HTML
                    table_bbox = (
                        min(c.bbox[0] for c in cells),
                        min(c.bbox[1] for c in cells),
                        max(c.bbox[2] for c in cells),
                        max(c.bbox[3] for c in cells),
                    )
                    table = TableStructure(
                        bbox=table_bbox,
                        rows=len(rows),
                        cols=len(cols),
                        cells=cells,
                    )
                    region.html = generate_html(table)

                    # 将表格内已分配的文本行从 clusters 中移除
                    assigned_ids = set()
                    for cell in cells:
                        for line in cell.lines:
                            assigned_ids.add(id(line))
                    if ri in clusters:
                        clusters[ri] = [
                            r for r in clusters[ri] if id(r) not in assigned_ids
                        ]

                    t_table = time.perf_counter() - t_table_start
                    logger.info(
                        "[表格识别] region=%d, cells=%d, %dx%d, 耗时=%.1fms",
                        ri + 1, len(cells), len(rows), len(cols), t_table * 1000,
                    )
                else:
                    logger.info("[表格识别] region=%d, 未检测到单元格", ri + 1)

        elif table_indices:
            logger.warning("[表格识别] 检测到 %d 个表格区域，但表格模型未配置", len(table_indices))

        # 6. 构建 region_ocr_results
        region_ocr_results: List[Tuple[LayoutRegion, List[OCRResult]]] = []
        for ri, region in enumerate(regions):
            region_lines = clusters.get(ri, [])
            if region_lines:
                region_ocr_results.append((region, region_lines))

        # 7. 将所有坐标映射回原图坐标系
        if angle != 0:
            for r in all_results:
                _rotate_pts_back(r.box, angle, orig_h, orig_w)

            for region in regions:
                x1, y1, x2, y2 = region.bbox
                pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                _rotate_pts_back(pts, angle, orig_h, orig_w)
                region.bbox = (
                    int(pts[:, 0].min()),
                    int(pts[:, 1].min()),
                    int(pts[:, 0].max()),
                    int(pts[:, 1].max()),
                )

        t_total_elapsed = time.perf_counter() - t_total
        total_lines = sum(len(r) for _, r in region_ocr_results)
        logger.info(
            "Layout OCR 完成: %d regions, %d lines, %d clustered, 总耗时: %.1fms",
            len(regions), total_lines, sum(len(v) for v in clusters.values()), t_total_elapsed * 1000,
        )

        return regions, region_ocr_results, clusters, angle

    @staticmethod
    def _result_aabb(r: "OCRResult") -> Tuple[float, float, float, float]:
        """Get axis-aligned bounding box of an OCRResult (x1, y1, x2, y2)."""
        pts = r.box.reshape(-1, 2)
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))

    # ------------------------------------------------------------------
    # 表格识别 + OCR + 结构分析
    # ------------------------------------------------------------------

    def table_ocr(
        self,
        image: Union[str, bytes, np.ndarray],
        use_rotate: Optional[bool] = None,
    ) -> Tuple[List[TableStructure], List["OCRResult"], int]:
        """
        Table structure recognition + OCR.

        Pipeline (no layout model needed):
        1. Large-angle classification → rotate image
        2. Table model → detect table regions + cells
        3. Whole-image OCR → all text lines
        4. Assign cells to table regions
        5. For each table: assign text → row/col clustering → HTML

        Args:
            image: Local path, HTTP(S) URL, raw bytes, or numpy array.
            use_rotate: Whether to classify and rotate. None uses config default.

        Returns:
            (tables, outside_text, angle) where:
            - tables: List of TableStructure objects with cells, HTML.
            - outside_text: OCR results not assigned to any cell.
            - angle: Detected rotation angle.
        """
        if self.table_recognizer is None:
            raise AscendOCRError("table_model is not configured")

        if use_rotate is None:
            use_rotate = self.config.use_rotate

        orig_img = load_image(image)
        orig_h, orig_w = orig_img.shape[:2]
        logger.info("Table OCR 开始, 输入图片: %s", orig_img.shape)

        # Pre-load models
        _ = self.detector
        _ = self.recognizer
        _ = self.table_recognizer
        if use_rotate:
            _ = self.classifier

        t_total = time.perf_counter()

        # 1. Large-angle classification → rotate
        angle = 0
        img = orig_img
        if use_rotate:
            rotator = self.classifier
            if rotator is not None:
                t0 = time.perf_counter()
                img, angle, rotate_conf = rotator.rotate_to_upright(img)
                t_rotate = time.perf_counter() - t0
                logger.info("[角度分类] 角度: %d°, 置信度: %.3f, 耗时: %.1fms", angle, rotate_conf, t_rotate * 1000)

        # 2. Table model → detect table regions + cells
        t0 = time.perf_counter()
        cells, table_boxes = self.table_recognizer.detect(img)
        t_table = time.perf_counter() - t0
        logger.info("[表格检测] %d 个单元格, %d 个表格区域, 耗时: %.1fms",
                    len(cells), len(table_boxes), t_table * 1000)

        # 3. Whole-image OCR
        t0 = time.perf_counter()
        all_results, t_rec_ms = self._ocr_core(img)
        t_ocr = time.perf_counter() - t0
        logger.info("[全图OCR] 检测到 %d 行文字, 耗时: %.1fms", len(all_results), t_ocr * 1000)

        # 4. Assign cells to table regions
        table_cell_map = assign_cells_to_tables(cells, table_boxes)
        logger.info("单元格分配到 %d 个表格", len(table_cell_map))

        # 5. For each table: assign text → row/col clustering → HTML
        tables: List[TableStructure] = []
        cell_overlap_threshold = self.config.table.text_cell_overlap

        for ti in sorted(table_cell_map.keys()):
            table_cells = table_cell_map[ti]
            if not table_cells:
                continue

            logger.info("[表格 %d] %d 个单元格", ti + 1, len(table_cells))

            # Compute adaptive thresholds
            min_height = min(c.height for c in table_cells)
            min_width = min(c.width for c in table_cells)
            height_threshold = min_height * 0.5
            width_threshold = min_width * 0.5

            # Assign OCR text to cells (only unassigned lines)
            outside_text = assign_text_to_cells(
                table_cells, all_results, overlap_threshold=cell_overlap_threshold,
            )

            # Row/column clustering
            rows = find_rows(table_cells, height_threshold)
            cols = find_cols(table_cells, width_threshold)
            logger.info("[表格 %d] %d 行 x %d 列", ti + 1, len(rows), len(cols))

            # Compute table bounding box
            x1 = min(c.bbox[0] for c in table_cells)
            y1 = min(c.bbox[1] for c in table_cells)
            x2 = max(c.bbox[2] for c in table_cells)
            y2 = max(c.bbox[3] for c in table_cells)

            # Sort cells by reading order for HTML
            table_cells.sort(key=lambda c: (c.rowstart, c.colstart))

            table = TableStructure(
                bbox=(x1, y1, x2, y2),
                rows=len(rows),
                cols=len(cols),
                cells=table_cells,
            )
            table.html = generate_html(table)
            tables.append(table)

        # Collect all unassigned text as outside_text
        assigned_ids = set()
        for table in tables:
            for cell in table.cells:
                for line in cell.lines:
                    assigned_ids.add(id(line))
        outside_text = [r for r in all_results if id(r) not in assigned_ids]

        # Map coordinates back to original image if rotated
        if angle != 0:
            for r in all_results:
                _rotate_pts_back(r.box, angle, orig_h, orig_w)
            for table in tables:
                x1, y1, x2, y2 = table.bbox
                pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
                _rotate_pts_back(pts, angle, orig_h, orig_w)
                table.bbox = (
                    int(pts[:, 0].min()), int(pts[:, 1].min()),
                    int(pts[:, 0].max()), int(pts[:, 1].max()),
                )
                for cell in table.cells:
                    cx1, cy1, cx2, cy2 = cell.bbox
                    pts = np.array([[cx1, cy1], [cx2, cy1], [cx2, cy2], [cx1, cy2]], dtype=np.float32)
                    _rotate_pts_back(pts, angle, orig_h, orig_w)
                    cell.bbox = (
                        int(pts[:, 0].min()), int(pts[:, 1].min()),
                        int(pts[:, 0].max()), int(pts[:, 1].max()),
                    )

        t_total_elapsed = time.perf_counter() - t_total
        total_cells = sum(len(t.cells) for t in tables)
        logger.info(
            "Table OCR 完成: %d tables, %d cells, outside=%d lines, 总耗时: %.1fms",
            len(tables), total_cells, len(outside_text), t_total_elapsed * 1000,
        )

        return tables, outside_text, angle

    # ------------------------------------------------------------------
    # 资源管理
    # ------------------------------------------------------------------

    def release(self) -> None:
        """Release all underlying Ascend models."""
        if self._detector is not None:
            self._detector.release()
            self._detector = None
        if self._recognizer is not None:
            self._recognizer.release()
            self._recognizer = None
        if self._classifier is not None:
            self._classifier.release()
            self._classifier = None
        if self._layout_analyzer is not None:
            self._layout_analyzer.release()
            self._layout_analyzer = None
        if self._table_recognizer is not None:
            self._table_recognizer.release()
            self._table_recognizer = None
        if self._print_or_hand_classifier is not None:
            self._print_or_hand_classifier.release()
            self._print_or_hand_classifier = None
        if self._object_detector is not None:
            self._object_detector.release()
            self._object_detector = None
        if self._seal_recognizer is not None:
            self._seal_recognizer.release()
            self._seal_recognizer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
