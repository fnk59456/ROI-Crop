import cv2
import numpy as np
from PIL import Image

def split_image(image_np, rows, cols, overlap=0):
    """
    將影像 (NumPy) 分割成 rows x cols 塊，考慮重疊。回傳 (tiles, tile_h, tile_w)。
    tiles 為 [((r,c), tile_np), ...]
    """
    h, w = image_np.shape[:2]
    tile_h = h // rows
    tile_w = w // cols
    tiles = []

    for r in range(rows):
        for c in range(cols):
            y_start = max(r * tile_h - overlap, 0)
            y_end = min((r + 1) * tile_h + overlap, h)
            x_start = max(c * tile_w - overlap, 0)
            x_end = min((c + 1) * tile_w + overlap, w)
            tile = image_np[y_start:y_end, x_start:x_end]
            tiles.append(((r, c), tile))
    return tiles, tile_h, tile_w

def detect_contours_on_tile(tile_np,
                            binary_threshold,
                            it_min_threshold, it_max_threshold,
                            width_min, width_max,
                            height_min, height_max,
                            binary_inv=False):
    """
    對單塊 tile (灰階 NumPy 陣列) 做二值化，找 contours。
    使用矩形抓取，支持長寬限制，面積自動計算。
    回傳「局部座標系」的 ROI 資訊 (localX, localY, w, h...)。
    binary_inv: 是否反轉二值化結果
    width_min, width_max: 寬度上下限
    height_min, height_max: 高度上下限
    angle: 物件的旋轉角度（-90到90度之間）
    """
    rois = []
    thresh_type = cv2.THRESH_BINARY_INV if binary_inv else cv2.THRESH_BINARY
    _, thresh = cv2.threshold(tile_np, binary_threshold, 255, thresh_type)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        # 获取边界矩形（矩形抓取）
        x, y, w, h = cv2.boundingRect(contour)
        
        # 使用長寬過濾（主要卡控）
        if w < width_min or w > width_max or h < height_min or h > height_max:
            continue
        
        # 計算矩形面積
        area = w * h
        
        # 自動計算面積限制（基於長寬限制）
        auto_area_min = width_min * height_min
        auto_area_max = width_max * height_max
        
        # 使用自動計算的面積過濾（輔助卡控）
        if area < auto_area_min or area > auto_area_max:
            continue
        
        # 计算平均强度
        roi = tile_np[y:y+h, x:x+w]
        mean_val = cv2.mean(roi)[0]
        it_value = mean_val * area

        # 計算旋轉角度（基於矩形）
        # 對於矩形抓取，角度計算更簡單
        angle = 0  # 矩形抓取預設角度為0，或可根據需要計算

        # 使用IT值过滤
        if it_min_threshold <= it_value <= it_max_threshold:
            rois.append({
                "localX": x,
                "localY": y,
                "Width": w,
                "Height": h,
                "Mean_Intensity": mean_val,
                "Area": area,
                "Intensity x Area": it_value,
                "Angle": round(angle, 2),  # 四捨五入到小數點後兩位
                "Contour": contour  # 保存轮廓信息用于后续处理
            })

    return rois
