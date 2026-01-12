import cv2
import numpy as np
from PIL import Image
import os

def calculate_expanded_roi(roi, expand_offset):
    """
    計算外擴後的ROI座標，保持中心位置不變
    
    Args:
        roi: ROI資料字典
        expand_offset: 外擴像素數
    
    Returns:
        外擴後的座標和尺寸
    """
    original_x = roi['ROI_X']
    original_y = roi['ROI_Y']
    original_w = roi['Width']
    original_h = roi['Height']
    
    # 計算外擴後的尺寸
    expanded_w = original_w + 2 * expand_offset
    expanded_h = original_h + 2 * expand_offset
    
    # 計算外擴後的左上角座標（保持中心不變）
    expanded_x = original_x - expand_offset
    expanded_y = original_y - expand_offset
    
    return {
        'x': expanded_x,
        'y': expanded_y,
        'w': expanded_w,
        'h': expanded_h
    }

def validate_expanded_roi(expanded_x, expanded_y, expanded_w, expanded_h, image_shape):
    """
    驗證外擴後的ROI是否在圖片範圍內，並調整到邊界內
    
    Args:
        expanded_x: 外擴後左上角X座標
        expanded_y: 外擴後左上角Y座標
        expanded_w: 外擴後寬度
        expanded_h: 外擴後高度
        image_shape: 圖片尺寸 (height, width)
    
    Returns:
        調整後的座標和尺寸
    """
    img_h, img_w = image_shape[:2]
    
    # 調整到圖片邊界內
    x_start = max(0, expanded_x)
    y_start = max(0, expanded_y)
    x_end = min(img_w, expanded_x + expanded_w)
    y_end = min(img_h, expanded_y + expanded_h)
    
    # 確保尺寸有效
    final_w = max(1, x_end - x_start)
    final_h = max(1, y_end - y_start)
    
    return x_start, y_start, final_w, final_h

def save_roi_crops(roi_data, input_folder, output_folder, tile_offset_x=0, tile_offset_y=0, image_offset_x=15000, image_offset_y=0, overlap=0, crop_expand_offset=0):
    """
    根据ROI数据保存ROI图片，正确处理offset坐标
    
    Args:
        roi_data: ROI数据列表
        input_folder: 输入图片文件夹路径
        output_folder: 输出文件夹路径
        tile_offset_x: Tile的X偏移量
        tile_offset_y: Tile的Y偏移量
        image_offset_x: 图片间的X偏移量
        image_offset_y: 图片间的Y偏移量
        overlap: 重叠量
        crop_expand_offset: ROI外擴像素數
    """
    if not roi_data:
        print("没有ROI数据可处理")
        return
    
    # 确保输出文件夹存在
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"创建输出文件夹: {output_folder}")
    
    # 获取输入文件夹中的所有图片文件
    input_files = [f for f in os.listdir(input_folder) 
                   if f.lower().endswith(('.jpg', '.png', '.tif'))]
    
    # 自定义排序函数，确保scan1, scan2, scan3...的顺序
    def natural_sort_key(filename):
        import re
        match = re.search(r'scan(\d+)', filename.lower())
        if match:
            return int(match.group(1))
        return 0
    
    input_files = sorted(input_files, key=natural_sort_key)
    
    # 按原始文件名分组ROI数据（使用ORI欄位）
    roi_by_file = {}
    for roi in roi_data:
        # 使用ORI欄位獲取原始文件名
        if 'ORI' in roi:
            filename = roi['ORI']
        else:
            # 如果沒有ORI欄位，使用舊的邏輯從座標反推
            roi_x = roi['ROI_X']
            roi_y = roi['ROI_Y']
            
            # 根据坐标范围确定属于哪个原始文件
            file_idx = 0
            for i, input_file in enumerate(input_files):
                # 计算当前文件的offset
                current_x_offset = i * (image_offset_x - overlap)
                # 只有當 image_offset_y > 0 時才啟用網格排列，否則為水平拍攝模式
                current_y_offset = (image_offset_y * (i // 3)) if image_offset_y > 0 else 0
                
                # 根据X坐标范围判断
                if i == 0:
                    # 第一个文件
                    if roi_x < image_offset_x - overlap:
                        file_idx = i
                        break
                else:
                    # 后续文件
                    prev_x_offset = (i - 1) * (image_offset_x - overlap)
                    if prev_x_offset <= roi_x < current_x_offset + (image_offset_x - overlap):
                        file_idx = i
                        break
            else:
                # 如果没找到匹配的文件，使用最后一个文件
                file_idx = len(input_files) - 1
            
            if file_idx < len(input_files):
                filename = input_files[file_idx]
            else:
                filename = input_files[0] if input_files else "unknown.tif"
        
        if filename not in roi_by_file:
            roi_by_file[filename] = []
        roi_by_file[filename].append(roi)
    
    # 获取文件列表并排序
    filenames = sorted([f for f in roi_by_file.keys()], key=natural_sort_key)
    
    
    # 直接使用枚舉索引，與 main.py 保持一致
    # 不需要複雜的索引映射，因為檔案已經按照 natural_sort_key 排序
    
    saved_count = 0
    # 处理每个图片文件，直接使用枚舉索引與 main.py 保持一致
    for idx, filename in enumerate(filenames):
        rois = roi_by_file[filename]
        image_path = os.path.join(input_folder, filename)
        
        if not os.path.exists(image_path):
            print(f"错误：图片文件不存在: {image_path}")
            continue
            
        try:
            # 读取图片
            pil_img = Image.open(image_path).convert('L')
            image_np = np.array(pil_img)
            
            # 计算当前文件的offset
            current_x_offset = idx * (image_offset_x - overlap)
            # 只有當 image_offset_y > 0 時才啟用網格排列，否則為水平拍攝模式
            current_y_offset = (image_offset_y * (idx // 3)) if image_offset_y > 0 else 0
            
            # 处理每个ROI
            for roi in rois:
                # 从全局坐标还原到局部坐标
                global_x = roi['ROI_X']
                global_y = roi['ROI_Y']
                tile_row = roi['Tile_Row']
                tile_col = roi['Tile_Col']
                width = int(roi['Width'])
                height = int(roi['Height'])
                
                # 计算局部坐标
                local_x = global_x - current_x_offset - tile_col * tile_offset_x
                local_y = global_y - current_y_offset - tile_row * tile_offset_y
                
                # 應用ROI外擴
                if crop_expand_offset > 0:
                    # 計算外擴後的座標
                    expanded_roi = calculate_expanded_roi({
                        'ROI_X': local_x,
                        'ROI_Y': local_y,
                        'Width': width,
                        'Height': height
                    }, crop_expand_offset)
                    
                    # 驗證並調整到圖片邊界內
                    x_start, y_start, final_width, final_height = validate_expanded_roi(
                        expanded_roi['x'], expanded_roi['y'], 
                        expanded_roi['w'], expanded_roi['h'], 
                        image_np.shape
                    )
                    
                else:
                    # 沒有外擴，使用原始座標
                    x_start = max(0, local_x)
                    y_start = max(0, local_y)
                    final_width = min(image_np.shape[1] - x_start, width)
                    final_height = min(image_np.shape[0] - y_start, height)
                
                # 检查调整后的区域是否有效
                if final_width > 0 and final_height > 0:
                    # 检查是否完全超出图片边界
                    if x_start >= image_np.shape[1] or y_start >= image_np.shape[0]:
                        print(f"    ROI完全超出图片边界，跳过: ROI{global_x}_{global_y}")
                        continue
                        
                    # 检查ROI是否大部分在图片内
                    if x_start + final_width <= 0 or y_start + final_height <= 0:
                        print(f"    ROI完全在图片边界外，跳过: ROI{global_x}_{global_y}")
                        continue
                    
                    # 裁剪ROI区域
                    try:
                        # 使用轮廓掩码来精确贴合多边形边界
                        if 'Contour' in roi:
                            # 如果有轮廓数据，使用轮廓掩码
                            contour = roi['Contour']
                            
                            # 创建掩码
                            mask = np.zeros((final_height, final_width), dtype=np.uint8)
                            
                            # 将轮廓坐标转换为相对于ROI区域的局部坐标
                            contour_local = []
                            for point in contour:
                                # 全局轮廓点坐标
                                px, py = point[0]
                                # 转换为相对于ROI左上角的坐标
                                local_px = px - x_start
                                local_py = py - y_start
                                # 确保坐标在掩码范围内
                                local_px = max(0, min(final_width-1, local_px))
                                local_py = max(0, min(final_height-1, local_py))
                                contour_local.append([[local_px, local_py]])
                            
                            if len(contour_local) > 2:  # 至少需要3个点形成多边形
                                # 填充轮廓
                                cv2.fillPoly(mask, [np.array(contour_local)], 255)
                                
                                # 裁剪ROI区域
                                roi_crop = image_np[y_start:y_start+final_height, x_start:x_start+final_width]
                                
                                # 应用掩码，背景变为透明
                                roi_crop_masked = roi_crop.copy()
                                roi_crop_masked[mask == 0] = 0  # 背景设为0（黑色）
                                
                                # 保存为PNG（支持透明度）
                                crop_filename = f"ROI{global_x}_{global_y}.png"
                                crop_path = os.path.join(output_folder, crop_filename)
                                crop_path = os.path.normpath(crop_path)
                                
                                # 检查输出文件夹是否存在且可写
                                if not os.path.exists(output_folder):
                                    print(f"错误：输出文件夹不存在: {output_folder}")
                                    continue
                                    
                                if not os.access(output_folder, os.W_OK):
                                    print(f"错误：输出文件夹无写入权限: {output_folder}")
                                    continue
                                
                                # 保存ROI图片
                                try:
                                    success = cv2.imwrite(crop_path, roi_crop_masked)
                                    
                                    # 验证文件是否保存成功
                                    if success and os.path.exists(crop_path):
                                        file_size = os.path.getsize(crop_path)
                                        if file_size > 0:
                                            saved_count += 1
                                        else:
                                            print(f"错误：保存失败，文件大小为0: {crop_filename}")
                                            if os.path.exists(crop_path):
                                                os.remove(crop_path)
                                    else:
                                        print(f"错误：保存失败: {crop_filename}")
                                        
                                        # 尝试使用PIL保存作为备选方案
                                        try:
                                            pil_crop = Image.fromarray(roi_crop_masked)
                                            pil_crop.save(crop_path)
                                            
                                            if os.path.exists(crop_path):
                                                file_size = os.path.getsize(crop_path)
                                                if file_size > 0:
                                                    saved_count += 1
                                                else:
                                                    print(f"错误：PIL保存失败，文件大小为0: {crop_filename}")
                                            else:
                                                print(f"错误：PIL保存失败，文件不存在: {crop_filename}")
                                        except Exception as pil_error:
                                            print(f"错误：PIL保存失败: {crop_filename}, {pil_error}")
                                            
                                except Exception as save_error:
                                    print(f"错误：保存ROI图片时出错: {crop_filename}, {save_error}")
                                    continue
                            else:
                                # 回退到矩形裁剪
                                roi_crop = image_np[y_start:y_start+final_height, x_start:x_start+final_width]
                                
                                # 生成文件名 (ROIX_ROIY)
                                crop_filename = f"ROI{global_x}_{global_y}.png"
                                crop_path = os.path.join(output_folder, crop_filename)
                                
                                # 确保路径格式正确
                                crop_path = os.path.normpath(crop_path)
                                
                                # 检查输出文件夹是否存在且可写
                                if not os.path.exists(output_folder):
                                    print(f"错误：输出文件夹不存在: {output_folder}")
                                    continue
                                    
                                if not os.access(output_folder, os.W_OK):
                                    print(f"错误：输出文件夹无写入权限: {output_folder}")
                                    continue
                                
                                # 保存ROI图片
                                try:
                                    success = cv2.imwrite(crop_path, roi_crop)
                                    
                                    # 验证文件是否保存成功
                                    if success and os.path.exists(crop_path):
                                        file_size = os.path.getsize(crop_path)
                                        if file_size > 0:
                                            saved_count += 1
                                        else:
                                            print(f"错误：保存失败，文件大小为0: {crop_filename}")
                                            if os.path.exists(crop_path):
                                                os.remove(crop_path)
                                    else:
                                        print(f"错误：保存失败: {crop_filename}")
                                        
                                        # 尝试使用PIL保存作为备选方案
                                        try:
                                            pil_crop = Image.fromarray(roi_crop)
                                            pil_crop.save(crop_path)
                                            
                                            if os.path.exists(crop_path):
                                                file_size = os.path.getsize(crop_path)
                                                if file_size > 0:
                                                    saved_count += 1
                                                else:
                                                    print(f"错误：PIL保存失败，文件大小为0: {crop_filename}")
                                            else:
                                                print(f"错误：PIL保存失败，文件不存在: {crop_filename}")
                                        except Exception as pil_error:
                                            print(f"错误：PIL保存失败: {crop_filename}, {pil_error}")
                                            
                                except Exception as save_error:
                                    print(f"错误：保存ROI图片时出错: {crop_filename}, {save_error}")
                                    continue
                        else:
                            # 没有轮廓数据，使用矩形裁剪
                            roi_crop = image_np[y_start:y_start+final_height, x_start:x_start+final_width]
                            
                            # 生成文件名 (ROIX_ROIY)
                            crop_filename = f"ROI{global_x}_{global_y}.png"
                            crop_path = os.path.join(output_folder, crop_filename)
                            
                            # 确保路径格式正确
                            crop_path = os.path.normpath(crop_path)
                            
                            # 检查输出文件夹是否存在且可写
                            if not os.path.exists(output_folder):
                                print(f"错误：输出文件夹不存在: {output_folder}")
                                continue
                                
                            if not os.access(output_folder, os.W_OK):
                                print(f"错误：输出文件夹无写入权限: {output_folder}")
                                continue
                            
                            # 保存ROI图片
                            try:
                                success = cv2.imwrite(crop_path, roi_crop)
                                
                                # 验证文件是否保存成功
                                if success and os.path.exists(crop_path):
                                    file_size = os.path.getsize(crop_path)
                                    if file_size > 0:
                                        saved_count += 1
                                    else:
                                        print(f"错误：保存失败，文件大小为0: {crop_filename}")
                                        if os.path.exists(crop_path):
                                            os.remove(crop_path)
                                else:
                                    print(f"错误：保存失败: {crop_filename}")
                                    
                                    # 尝试使用PIL保存作为备选方案
                                    try:
                                        pil_crop = Image.fromarray(roi_crop)
                                        pil_crop.save(crop_path)
                                        
                                        if os.path.exists(crop_path):
                                            file_size = os.path.getsize(crop_path)
                                            if file_size > 0:
                                                saved_count += 1
                                            else:
                                                print(f"错误：PIL保存失败，文件大小为0: {crop_filename}")
                                        else:
                                            print(f"错误：PIL保存失败，文件不存在: {crop_filename}")
                                    except Exception as pil_error:
                                        print(f"错误：PIL保存失败: {crop_filename}, {pil_error}")
                                        
                            except Exception as save_error:
                                print(f"错误：保存ROI图片时出错: {crop_filename}, {save_error}")
                                continue
                            
                    except Exception as crop_error:
                        print(f"错误：裁剪ROI时出错: ROI{global_x}_{global_y}, {crop_error}")
                        continue
                        
                else:
                    print(f"错误：ROI区域无效，跳过: ROI{global_x}_{global_y} (调整后区域无效)")
                    
        except Exception as e:
            print(f"错误：处理图片 {filename} 时出错: {e}")
            continue
    
    print(f"ROI图片保存完成，成功保存 {saved_count} 个ROI图片")
