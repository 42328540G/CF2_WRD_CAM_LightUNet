
import cv2
import numpy as np
from PIL import Image

import paddle
import paddle.nn.functional as F
import paddle.vision.transforms as T


seg_infer_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def extract_leaf_mask_from_image(original_img):
    """
    original_img: RGB格式 numpy 图像
    return: 0/255 叶片区域 mask
    """
    img_bgr = cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 宽松提取绿色、黄色、褐色叶片区域
    lower = np.array([10, 20, 20])
    upper = np.array([110, 255, 255])

    leaf_mask = cv2.inRange(hsv, lower, upper)

    kernel5 = np.ones((5, 5), np.uint8)
    kernel7 = np.ones((7, 7), np.uint8)

    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel7)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel5)

    return leaf_mask


@paddle.no_grad()
def segment_single_image(
    seg_model,
    img_path,
    prob_threshold=0.5,
    use_leaf_constraint=True
):
    """
    单张图像分割推理与严重度计算。

    return:
        original_img: RGB原图
        pred_mask: 0/1病斑mask
        leaf_mask: 0/255叶片mask
        severity: 病斑面积/叶片面积 * 100
        lesion_area: 病斑像素数
        leaf_area: 叶片像素数
    """
    seg_model.eval()

    pil_img = Image.open(img_path).convert("RGB")
    original_img = np.array(pil_img)

    h, w = original_img.shape[:2]

    input_tensor = seg_infer_transform(pil_img)
    input_tensor = input_tensor.unsqueeze(0)

    logits = seg_model(input_tensor)
    probs = F.softmax(logits, axis=1)

    lesion_prob = probs[:, 1, :, :]
    pred_mask = (lesion_prob.numpy()[0] >= prob_threshold).astype("uint8")

    pred_mask = cv2.resize(
        pred_mask,
        (w, h),
        interpolation=cv2.INTER_NEAREST
    )

    leaf_mask = extract_leaf_mask_from_image(original_img)

    if use_leaf_constraint:
        pred_mask = cv2.bitwise_and(
            pred_mask,
            (leaf_mask > 0).astype("uint8")
        )

    lesion_area = int(pred_mask.sum())
    leaf_area = int((leaf_mask > 0).sum())

    severity = lesion_area / leaf_area * 100 if leaf_area > 0 else 0.0

    return original_img, pred_mask, leaf_mask, severity, lesion_area, leaf_area


def make_overlay(original_img, pred_mask, alpha=0.5):
    """
    将病斑mask以红色叠加到原图上。
    """
    overlay = original_img.copy()

    red = np.zeros_like(original_img)
    red[:, :, 0] = 255

    mask_bool = pred_mask > 0

    overlay[mask_bool] = (
        alpha * red[mask_bool] + (1 - alpha) * overlay[mask_bool]
    ).astype("uint8")

    return overlay
