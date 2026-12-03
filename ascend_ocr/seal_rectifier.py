"""弯曲文本矫正：把弧形文字多边形展开为水平文本条带。

移植自 paddlex (crop_image_regions.get_poly_rect_crop + seal_det_warp)，
仅保留其使用的 homography 模式路径，纯 CPU OpenCV 实现，无额外依赖：

- 接近直线的多边形（与 minAreaRect 的 IoU >= 0.7）直接用旋转矩形透视裁剪；
- 真正弯曲的多边形采样出上/下两条弧线边，分段单应变换后水平拼接，
  将弧形文字展开为直条带，供普通水平文字识别模型读取。
"""

import copy
import logging
from typing import List, Tuple

import cv2
import numpy as np
from numpy.linalg import norm

logger = logging.getLogger(__name__)

# IoU 阈值：低于此值认为文字弯曲，需要弧线展开
_STRAIGHT_IOU_THRESH = 0.7
# 头/尾边判定的方向阈值（paddle 经验超参）
_ORIENTATION_THR = 2.0
# AutoRectifier 触发矫正的最少点数
_MIN_RECTIFY_POINTS = 10


# ---------------------------------------------------------------------------
# 点采样与边重排（移植自 CropByPolys）
# ---------------------------------------------------------------------------

def _sample_points_uniform(line: np.ndarray, n: int) -> np.ndarray:
    """沿折线均匀重采样 n 个点（sample_points_on_bbox_bp）。"""
    length_list = [norm(line[i + 1] - line[i]) for i in range(len(line) - 1)]
    total_length = sum(length_list)
    length_cumsum = np.cumsum([0.0] + length_list)
    delta_length = total_length / (float(n) + 1e-8)
    current_edge_ind = 0
    resampled = [line[0]]
    for i in range(1, n):
        current_line_len = i * delta_length
        while (current_edge_ind + 1 < len(length_cumsum)
               and current_line_len >= length_cumsum[current_edge_ind + 1]):
            current_edge_ind += 1
        current_edge_end_shift = current_line_len - length_cumsum[current_edge_ind]
        if current_edge_ind >= len(length_list):
            break
        end_shift_ratio = current_edge_end_shift / length_list[current_edge_ind]
        current_point = (
            line[current_edge_ind]
            + (line[current_edge_ind + 1] - line[current_edge_ind]) * end_shift_ratio
        )
        resampled.append(current_point)
    resampled.append(line[-1])
    return np.array(resampled)


def _sample_points_grouped(line: np.ndarray) -> np.ndarray:
    """按段长分组取均值重采样（sample_points_on_bbox）。"""
    length_list = [norm(line[i + 1] - line[i]) for i in range(len(line) - 1)]
    total_length = sum(length_list)
    mean_length = total_length / (len(length_list) + 1e-8)
    group = [[0]]
    for i in range(len(length_list)):
        point_id = i + 1
        if length_list[i] < 0.9 * mean_length:
            for g in group:
                if i in g:
                    g.append(point_id)
                    break
        else:
            g = [point_id]
            group.append(g)

    top_tail_len = norm(line[0] - line[-1])
    if top_tail_len < 0.9 * mean_length:
        group[0].extend(g)
        group.remove(g)

    mean_positions = []
    for indices in group:
        xs = ys = 0.0
        for index in indices:
            x, y = line[index]
            xs += x
            ys += y
        num = len(indices)
        mean_positions.append((xs / num, ys / num))
    return np.array(mean_positions)


def _vector_slope(vec) -> float:
    return abs(vec[1] / (vec[0] + 1e-8))


def _vector_angle(vec1: np.ndarray, vec2: np.ndarray):
    if vec1.ndim > 1:
        unit1 = vec1 / (norm(vec1, axis=-1) + 1e-8).reshape((-1, 1))
    else:
        unit1 = vec1 / (norm(vec1, axis=-1) + 1e-8)
    if vec2.ndim > 1:
        unit2 = vec2 / (norm(vec2, axis=-1) + 1e-8).reshape((-1, 1))
    else:
        unit2 = vec2 / (norm(vec2, axis=-1) + 1e-8)
    return np.arccos(np.clip(np.sum(unit1 * unit2, axis=-1), -1.0, 1.0))


def _find_head_tail(points: np.ndarray) -> Tuple[List[int], List[int]]:
    """在多点文字多边形中找头边和尾边的点索引（find_head_tail）。"""
    if len(points) > 4:
        pad_points = np.vstack([points, points[0]])
        edge_vec = pad_points[1:] - pad_points[:-1]

        theta_sum = []
        adjacent_vec_theta = []
        for i, edge_vec1 in enumerate(edge_vec):
            adjacent_ind = [x % len(edge_vec) for x in [i - 1, i + 1]]
            adjacent_edge_vec = edge_vec[adjacent_ind]
            theta_sum.append(
                np.sum(_vector_angle(edge_vec1, adjacent_edge_vec)))
            adjacent_vec_theta.append(
                _vector_angle(adjacent_edge_vec[0], adjacent_edge_vec[1]))
        theta_sum_score = np.array(theta_sum) / np.pi
        adjacent_theta_score = np.array(adjacent_vec_theta) / np.pi
        poly_center = np.mean(points, axis=0)
        edge_dist = np.maximum(
            norm(pad_points[1:] - poly_center, axis=-1),
            norm(pad_points[:-1] - poly_center, axis=-1),
        )
        dist_score = edge_dist / np.max(edge_dist)
        position_score = np.zeros(len(edge_vec))
        score = 0.5 * theta_sum_score + 0.15 * adjacent_theta_score
        score += 0.35 * dist_score
        if len(points) % 2 == 0:
            position_score[(len(score) // 2 - 1)] += 1
            position_score[-1] += 1
        score += 0.1 * position_score
        pad_score = np.concatenate([score, score])
        score_matrix = np.zeros((len(score), len(score) - 3))
        x = np.arange(len(score) - 3) / float(len(score) - 4)
        gaussian = (
            1.0 / (np.sqrt(2.0 * np.pi) * 0.5)
            * np.exp(-np.power((x - 0.5) / 0.5, 2.0) / 2)
        )
        gaussian = gaussian / np.max(gaussian)
        for i in range(len(score)):
            score_matrix[i, :] = (
                score[i]
                + pad_score[(i + 2):(i + len(score) - 1)] * gaussian * 0.3
            )

        head_start, tail_increment = np.unravel_index(
            score_matrix.argmax(), score_matrix.shape)
        tail_start = (head_start + tail_increment + 2) % len(points)
        head_end = (head_start + 1) % len(points)
        tail_end = (tail_start + 1) % len(points)

        if head_end > tail_end:
            head_start, tail_start = tail_start, head_start
            head_end, tail_end = tail_end, head_end
        return [head_start, head_end], [tail_start, tail_end]

    # 4 点退化情形
    if _vector_slope(points[1] - points[0]) + _vector_slope(
            points[3] - points[2]) < _vector_slope(
            points[2] - points[1]) + _vector_slope(points[0] - points[3]):
        horizontal_edge_inds = [[0, 1], [2, 3]]
        vertical_edge_inds = [[3, 0], [1, 2]]
    else:
        horizontal_edge_inds = [[3, 0], [1, 2]]
        vertical_edge_inds = [[0, 1], [2, 3]]

    vertical_len_sum = norm(
        points[vertical_edge_inds[0][0]] - points[vertical_edge_inds[0][1]]
    ) + norm(points[vertical_edge_inds[1][0]] - points[vertical_edge_inds[1][1]])
    horizontal_len_sum = norm(
        points[horizontal_edge_inds[0][0]] - points[horizontal_edge_inds[0][1]]
    ) + norm(points[horizontal_edge_inds[1][0]] - points[horizontal_edge_inds[1][1]])

    if vertical_len_sum > horizontal_len_sum * _ORIENTATION_THR:
        return horizontal_edge_inds[0], horizontal_edge_inds[1]
    return vertical_edge_inds[0], vertical_edge_inds[1]


def _reorder_poly_edge(points: np.ndarray):
    """把头尾两点以外的点拆成上边线和下边线（reorder_poly_edge）。"""
    head_inds, tail_inds = _find_head_tail(points)
    head_edge, tail_edge = points[head_inds], points[tail_inds]

    pad_points = np.vstack([points, points])
    if tail_inds[1] < 1:
        tail_inds[1] = len(points)
    sideline1 = pad_points[head_inds[1]:tail_inds[1]]
    sideline2 = pad_points[tail_inds[1]:(head_inds[1] + len(points))]
    return head_edge, tail_edge, sideline1, sideline2


# ---------------------------------------------------------------------------
# 直线文字裁剪（minAreaRect 透视变换）
# ---------------------------------------------------------------------------

def _rotate_crop(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    """四点透视裁剪；结果高/宽 >= 1.5 时旋转 90 度（get_rotate_crop_image）。"""
    img_crop_width = int(max(
        np.linalg.norm(points[0] - points[1]),
        np.linalg.norm(points[2] - points[3]),
    ))
    img_crop_height = int(max(
        np.linalg.norm(points[0] - points[3]),
        np.linalg.norm(points[1] - points[2]),
    ))
    pts_std = np.float32([
        [0, 0],
        [img_crop_width, 0],
        [img_crop_width, img_crop_height],
        [0, img_crop_height],
    ])
    M = cv2.getPerspectiveTransform(points.astype(np.float32), pts_std)
    dst_img = cv2.warpPerspective(
        img, M, (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC,
    )
    if dst_img.shape[0] * 1.0 / dst_img.shape[1] >= 1.5:
        dst_img = np.rot90(dst_img)
    return dst_img


def _minarea_rect_crop(img: np.ndarray, points: np.ndarray) -> Tuple[np.ndarray, list]:
    """minAreaRect + 点序整理 + 透视裁剪，返回 (裁剪图, 四点框)。"""
    bounding_box = cv2.minAreaRect(points.astype(np.float32))
    pts = sorted(list(cv2.boxPoints(bounding_box)), key=lambda x: x[0])

    if pts[1][1] > pts[0][1]:
        index_a, index_d = 0, 1
    else:
        index_a, index_d = 1, 0
    if pts[3][1] > pts[2][1]:
        index_b, index_c = 2, 3
    else:
        index_b, index_c = 3, 2

    box = [pts[index_a], pts[index_b], pts[index_c], pts[index_d]]
    return _rotate_crop(img, np.array(box)), box


def _mask_iou(points: np.ndarray, box: list, shape: Tuple[int, int]) -> float:
    """用掩膜近似计算多边形与四点框的 IoU（替代 shapely）。"""
    h, w = shape
    mask_p = np.zeros((h, w), dtype=np.uint8)
    mask_b = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask_p, [points.astype(np.int32)], 1)
    cv2.fillPoly(mask_b, [np.array(box, dtype=np.float32).astype(np.int32)], 1)
    inter = int(np.count_nonzero(mask_p & mask_b))
    union = int(np.count_nonzero(mask_p | mask_b))
    return inter / (union + 1e-10)


# ---------------------------------------------------------------------------
# 弯曲文字展开（移植 AutoRectifier / CurveTextRectifier 的 homography 路径）
# ---------------------------------------------------------------------------

def _homography(image, img_points, world_width, world_height,
                interpolation=cv2.INTER_CUBIC, ratio_width=1.0, ratio_height=1.0):
    _points = np.array(img_points).reshape(-1, 2).astype(np.float32)

    expand_x = int(0.5 * world_width * (ratio_width - 1))
    expand_y = int(0.5 * world_height * (ratio_height - 1))

    pt_lefttop = [expand_x, expand_y]
    pt_righttop = [expand_x + world_width, expand_y]
    pt_leftbottom = [expand_x + world_width, expand_y + world_height]
    pt_rightbottom = [expand_x, expand_y + world_height]
    pts_std = np.float32([pt_lefttop, pt_righttop, pt_leftbottom, pt_rightbottom])

    img_crop_width = int(world_width * ratio_width)
    img_crop_height = int(world_height * ratio_height)

    M = cv2.getPerspectiveTransform(_points, pts_std)
    return cv2.warpPerspective(
        image, M, (img_crop_width, img_crop_height),
        borderMode=cv2.BORDER_CONSTANT, flags=interpolation,
    )


def _is_horizontal_text(points) -> bool:
    pts = np.array(points).reshape(-1, 2)
    x = np.max(pts[:, 0]) - np.min(pts[:, 0])
    y = np.max(pts[:, 1]) - np.min(pts[:, 1])
    return y / x <= 1.5


def _horizontal_text_process(points):
    """生成图像坐标与展开后的世界坐标（horizontal_text_process）。"""
    poly = np.array(points).reshape(-1)

    dx_list = []
    dy_list = []
    for i in range(1, len(poly) // 2):
        xdx = poly[i * 2] - poly[(i - 1) * 2]
        xdy = poly[i * 2 + 1] - poly[(i - 1) * 2 + 1]
        dx_list.append(sqrt_d(xdx, xdy))

    for i in range(0, len(poly) // 4):
        ydx = poly[i * 2] - poly[len(poly) - 1 - (i * 2 + 1)]
        ydy = poly[i * 2 + 1] - poly[len(poly) - 1 - (i * 2)]
        dy_list.append(sqrt_d(ydx, ydy))

    dx_list = [
        (dx_list[i] + dx_list[len(dx_list) - 1 - i]) / 2
        for i in range(len(dx_list) // 2)
    ]

    height = np.around(np.mean(dy_list))

    rect_coord = [0, 0]
    for i in range(0, len(poly) // 4 - 1):
        x = rect_coord[-2] + dx_list[i]
        rect_coord.extend([x, 0])

    rect_coord_half = copy.deepcopy(rect_coord)
    for i in range(0, len(poly) // 4):
        x = rect_coord_half[len(rect_coord_half) - 2 * i - 2]
        rect_coord.extend([x, height])

    np_rect_coord = np.array(rect_coord).reshape(-1, 2)
    x_min, y_min = np.min(np_rect_coord[:, 0]), np.min(np_rect_coord[:, 1])
    x_max, y_max = np.max(np_rect_coord[:, 0]), np.max(np_rect_coord[:, 1])
    new_image_size = (int(x_max - x_min + 0.5), int(y_max - y_min + 0.5))
    x_mean = (x_max - x_min) / 2
    y_mean = (y_max - y_min) / 2
    np_rect_coord[:, 0] -= x_mean
    np_rect_coord[:, 1] -= y_mean

    rect_coord = np_rect_coord.reshape(-1)
    world_coord = np.zeros((len(rect_coord) // 2, 3), dtype=np.float32)
    world_coord[:, :2] = rect_coord.reshape(-1, 2)

    image_coord = np.array(poly).reshape(1, -1, 2)
    return image_coord, world_coord.reshape(1, -1, 3), new_image_size


def sqrt_d(a, b):
    return float(np.sqrt(a ** 2 + b ** 2))


def _vertical_text_process(points, org_size):
    """竖排文本：坐标旋转后按横排处理，再旋回（vertical_text_process）。"""
    org_w, org_h = org_size
    flat = np.array(points).reshape(-1).tolist()
    _points = np.array(flat[2:] + flat[:2]).reshape(-1, 2)

    adjusted = np.zeros(_points.shape, dtype=np.float32)
    adjusted[:, 0] = _points[:, 1]
    adjusted[:, 1] = org_h - _points[:, 0] - 1

    image_coord, world_coord, new_image_size = _horizontal_text_process(adjusted)

    image_coord = _points.reshape(1, -1, 2)
    world_back = np.zeros(world_coord.shape, dtype=np.float32)
    world_back[:, :, 0] = 0 - world_coord[:, :, 1]
    world_back[:, :, 1] = world_coord[:, :, 0]
    world_back[:, :, 2] = world_coord[:, :, 2]
    return image_coord, world_back, (new_image_size[1], new_image_size[0])


def _dc_homo(img, img_points, obj_points, is_horizontal_text,
             interpolation=cv2.INTER_LINEAR):
    """分段单应变换并水平拼接（divide and conquer homography）。"""
    _img_points = img_points.reshape(-1, 2)
    _obj_points = obj_points.reshape(-1, 3)

    homo_img_list = []
    width_list = []
    height_list = []
    for i in range(len(_img_points) // 2 - 1):
        new_img_points = np.zeros((4, 2), dtype=np.float32)
        new_obj_points = np.zeros((4, 2), dtype=np.float32)

        new_img_points[0:2, :] = _img_points[i:(i + 2), :2]
        new_img_points[2:4, :] = _img_points[::-1, :][i:(i + 2), :2][::-1, :]

        new_obj_points[0:2, :] = _obj_points[i:(i + 2), :2]
        new_obj_points[2:4, :] = _obj_points[::-1, :][i:(i + 2), :2][::-1, :]

        if is_horizontal_text:
            world_width = np.abs(new_obj_points[1, 0] - new_obj_points[0, 0])
            world_height = np.abs(new_obj_points[3, 1] - new_obj_points[0, 1])
        else:
            world_width = np.abs(new_obj_points[1, 1] - new_obj_points[0, 1])
            world_height = np.abs(new_obj_points[3, 0] - new_obj_points[0, 0])

        homo_img = _homography(
            img, new_img_points, world_width, world_height,
            interpolation=interpolation,
        )
        homo_img_list.append(homo_img)
        h, w = homo_img.shape[:2]
        width_list.append(w)
        height_list.append(h)

    rectified_image = np.zeros(
        (max(height_list), sum(width_list), 3), dtype=np.uint8)
    st = 0
    for homo_img, w, h in zip(homo_img_list, width_list, height_list):
        rectified_image[:h, st:st + w, :] = homo_img
        st += w

    if not is_horizontal_text:
        rectified_image = np.rot90(rectified_image, 3)
    return rectified_image


def _curve_rectify(img: np.ndarray, points) -> np.ndarray:
    """对弯曲文本多边形执行 homography 展开（AutoRectifier homography 模式）。"""
    _points = np.array(points).reshape(-1, 2)
    if len(_points) >= _MIN_RECTIFY_POINTS and len(_points) % 2 == 0:
        try:
            is_horizontal = _is_horizontal_text(points)
            if is_horizontal:
                image_coord, world_coord, _ = _horizontal_text_process(points)
            else:
                image_coord, world_coord, _ = _vertical_text_process(
                    points, (img.shape[1], img.shape[0]))
            return _dc_homo(img, image_coord, world_coord, is_horizontal)
        except Exception as e:
            logger.warning("弯曲文本矫正失败，回退矩形裁剪: %s", e)
            return _fallback_crop(img, _points)
    return _fallback_crop(img, _points)


def _fallback_crop(img: np.ndarray, points: np.ndarray) -> np.ndarray:
    """矫正失败/点数不足时的回退：4 点做单应裁剪，多点取 AABB 矩形。"""
    h, w = img.shape[:2]
    if len(points) != 4:
        x_min = int(np.min(points[:, 0]))
        y_min = int(np.min(points[:, 1]))
        x_max = int(np.max(points[:, 0]))
        y_max = int(np.max(points[:, 1]))
        x_min = np.clip(x_min, 0, w - 1)
        y_min = np.clip(y_min, 0, h - 1)
        x_max = np.clip(x_max, 0, w - 1)
        y_max = np.clip(y_max, 0, h - 1)
        return img[y_min:y_max, x_min:x_max, :].copy()

    img_crop_width = int(max(
        np.linalg.norm(points[0] - points[1]),
        np.linalg.norm(points[2] - points[3]),
    ))
    img_crop_height = int(max(
        np.linalg.norm(points[0] - points[3]),
        np.linalg.norm(points[1] - points[2]),
    ))
    return _homography(img, points, img_crop_width, img_crop_height)


# ---------------------------------------------------------------------------
# 对外入口
# ---------------------------------------------------------------------------

def poly_rect_crop(img: np.ndarray, points) -> np.ndarray:
    """
    按文字多边形裁剪/矫正文本条带（对齐 paddlex get_poly_rect_crop）。

    Args:
        img: BGR 图像。
        points: Nx2 文字多边形坐标（检测输出的 poly）。

    Returns:
        裁剪/展开后的文本条带图像。
    """
    points = np.array(points).astype(np.int32).reshape(-1, 2)
    temp_crop_img, temp_box = _minarea_rect_crop(img, points)
    if len(points) < 4:
        return temp_crop_img

    iou = _mask_iou(points, temp_box, img.shape[:2])
    if iou >= _STRAIGHT_IOU_THRESH:
        return temp_crop_img

    points_sample = _sample_points_grouped(points).astype(np.int32)
    if (points_sample.ndim != 2 or points_sample.shape[1] != 2
            or points_sample.shape[0] < 4):
        return temp_crop_img

    _head, _tail, top_line, bot_line = _reorder_poly_edge(points_sample)
    resample_top = _sample_points_uniform(top_line, 15)
    resample_bot = _sample_points_uniform(bot_line, 15)

    sideline_mean_shift = np.mean(resample_top, axis=0) - np.mean(resample_bot, axis=0)
    if sideline_mean_shift[1] > 0:
        resample_bot, resample_top = resample_top, resample_bot

    new_points = np.concatenate([resample_top, resample_bot])
    new_points_list = list(new_points.astype(np.float32).reshape(1, -1).tolist())

    if len(img.shape) == 2:
        img = np.stack((img,) * 3, axis=-1)
    return np.array(_curve_rectify(img, new_points_list[0]), dtype=np.uint8)
