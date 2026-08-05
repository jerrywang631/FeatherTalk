"""验证阶段的嘴部关键点距离指标。

复用项目自带的 SCRFD+PFLD 关键点检测器（data_utils/get_landmark.py），
在"生成帧贴回完整原图"之后重新跑一遍检测，跟GT关键点比对嘴部子集（默认索引90-110）
的平均欧氏距离（像素）。之所以要贴回完整原图再检测，而不是直接对着网络输出的
一小块嘴部区域跑检测，是因为PFLD是按"完整人脸"的几何关系训练的，直接喂一个
裁得很紧的嘴部patch会给出不可靠的结果。

这个指标比较费算力（每次调用要跑一次人脸检测+关键点回归），建议只在验证阶段、
且隔几个epoch才调用一次，不要每个batch都算。
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np

from face_utils import (
    FACE_BORDER,
    FACE_INNER_SIZE,
    compute_face_bbox,
    load_face_crop,
    read_landmarks,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATA_UTILS_DIR = os.path.join(_HERE, "data_utils")


def reconstruct_full_frame(
    pred_inner_uint8: np.ndarray, img_path: str, lms_path: str
) -> tuple[np.ndarray, np.ndarray]:
    """把网络预测的 FACE_INNER_SIZE 嘴部区域贴回完整原图。

    返回 (贴回后的完整图, 这一帧的GT关键点)。边框区域（贴回时crop周围那一圈）
    仍然来自真实原图，只有网络预测覆盖的内层区域被替换，跟 inference.py 的
    _paste_back 是同一套逻辑。
    """
    img = cv2.imread(img_path)
    landmarks = read_landmarks(lms_path)
    bbox = compute_face_bbox(landmarks)

    face_crop_ori = load_face_crop(img_path, lms_path)
    b = FACE_BORDER
    face_crop_ori[b:b + FACE_INNER_SIZE, b:b + FACE_INNER_SIZE] = pred_inner_uint8

    xmin, ymin, xmax, ymax = bbox
    crop_w, crop_h = xmax - xmin, ymax - ymin
    face_crop_resized = cv2.resize(face_crop_ori, (crop_w, crop_h))

    out = img.copy()
    out[ymin:ymax, xmin:xmax] = face_crop_resized
    return out, landmarks


class MouthLandmarkEvaluator:
    """封装 data_utils.get_landmark.Landmark，只加载一次模型，重复调用。"""

    def __init__(self, mouth_start: int = 90, mouth_end: int = 110):
        self.mouth_start = mouth_start
        self.mouth_end = mouth_end

        cwd = os.getcwd()
        if _DATA_UTILS_DIR not in sys.path:
            sys.path.insert(0, _DATA_UTILS_DIR)
        # Landmark() 内部用相对路径（'./mean_face.txt' 等）加载模型文件，必须切到 data_utils 下初始化
        os.chdir(_DATA_UTILS_DIR)
        try:
            from get_landmark import Landmark, face_det

            self._landmark = Landmark()
            self._face_det = face_det
        finally:
            os.chdir(cwd)

    def _detect(self, img: np.ndarray) -> np.ndarray | None:
        """在完整图像上跑一次 SCRFD+PFLD，返回全图坐标系下的关键点；检测不到人脸则返回 None。"""
        import torch

        cropped_imgs, boxes_list, _, _ = self._face_det(img, self._landmark.det_net)
        if not cropped_imgs:
            return None
        cropped = cropped_imgs[0]
        h, w = cropped.shape[:2]
        x1, y1, _, _ = boxes_list[0]

        inp = cv2.resize(cropped, (192, 192))
        inp = np.asarray(inp, dtype=np.float32) / 255.0
        inp = inp.transpose(2, 0, 1)
        inp = torch.from_numpy(inp)[None].to(self._landmark.device)

        with torch.no_grad():
            pre_landmark = self._landmark.pfld_backbone(inp)[0].cpu().numpy()
        pre_landmark = (pre_landmark + self._landmark.mean_face).reshape(-1, 2)
        pre_landmark[:, 0] = pre_landmark[:, 0] * w + x1
        pre_landmark[:, 1] = pre_landmark[:, 1] * h + y1
        return pre_landmark

    def mouth_distance(self, pred_inner_uint8: np.ndarray, img_path: str, lms_path: str) -> float | None:
        """预测的嘴部区域贴回原图后，跟GT关键点比嘴部子集的平均欧氏距离（像素）。检测失败返回 None。"""
        full_img, gt_landmarks = reconstruct_full_frame(pred_inner_uint8, img_path, lms_path)
        pred_landmarks = self._detect(full_img)
        if pred_landmarks is None:
            return None
        pred_mouth = pred_landmarks[self.mouth_start:self.mouth_end]
        gt_mouth = gt_landmarks[self.mouth_start:self.mouth_end].astype(np.float32)
        if pred_mouth.shape[0] != gt_mouth.shape[0] or pred_mouth.shape[0] == 0:
            return None
        return float(np.linalg.norm(pred_mouth - gt_mouth, axis=1).mean())
