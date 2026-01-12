"""
網格化去重複模組
用於處理多影像間ROI的重複檢測，支援容差和品質選擇
"""

import numpy as np
from typing import List, Dict, Any, Tuple


def _build_grid_array(roi_list: List[Dict[str, Any]], quality_metric: str) -> Dict[str, np.ndarray]:
    """
    為網格內的ROI建立NumPy數組緩存（階段2優化）
    
    Args:
        roi_list: ROI列表
        quality_metric: 品質指標欄位名稱
    
    Returns:
        包含x, y, w, h, quality數組和roi對象列表的字典
    """
    count = len(roi_list)
    x_arr = np.zeros(count, dtype=np.int32)
    y_arr = np.zeros(count, dtype=np.int32)
    w_arr = np.zeros(count, dtype=np.int32)
    h_arr = np.zeros(count, dtype=np.int32)
    quality_arr = np.zeros(count, dtype=np.float64)
    
    for idx, roi in enumerate(roi_list):
        x_arr[idx] = int(roi['ROI_X'])
        y_arr[idx] = int(roi['ROI_Y'])
        w_arr[idx] = int(roi['Width'])
        h_arr[idx] = int(roi['Height'])
        quality_arr[idx] = float(roi.get(quality_metric, 0))
    
    return {
        'x': x_arr,
        'y': y_arr,
        'w': w_arr,
        'h': h_arr,
        'quality': quality_arr,
        'rois': roi_list  # 保留ROI對象引用
    }


def is_area_similar(roi1: Dict[str, Any], roi2: Dict[str, Any], 
                   area_similarity_threshold: float = 0.3,
                   verbose: bool = False) -> bool:
    """
    檢查兩個ROI的面積是否相似
    
    Args:
        roi1: 第一個ROI
        roi2: 第二個ROI
        area_similarity_threshold: 面積相似性閾值 (0.0-1.0)，預設0.3表示30%差異內視為相似
        verbose: 是否輸出詳細資訊
    
    Returns:
        bool: 如果面積相似返回True，否則返回False
    """
    w1, h1 = int(roi1['Width']), int(roi1['Height'])
    w2, h2 = int(roi2['Width']), int(roi2['Height'])
    
    # 計算面積
    area1 = w1 * h1
    area2 = w2 * h2
    
    # 避免除零錯誤
    if area1 == 0 and area2 == 0:
        return True
    if area1 == 0 or area2 == 0:
        return False
    
    # 計算面積差異百分比
    area_diff = abs(area1 - area2) / max(area1, area2)
    
    # 面積差異小於閾值視為相似
    is_similar = area_diff <= area_similarity_threshold
    
    if verbose:
        print(f"  面積相似性檢查: ROI1({w1}x{h1}={area1}) vs ROI2({w2}x{h2}={area2})")
        print(f"    面積差異: {area_diff:.3f} ({area_diff*100:.1f}%)")
        print(f"    閾值: {area_similarity_threshold:.3f} ({area_similarity_threshold*100:.1f}%)")
        print(f"    結果: {'相似' if is_similar else '不相似'}")
    
    return is_similar


def is_roi_in_boundary_zone(roi_x: float, 
                            image_offset_x: int, 
                            overlap: int, 
                            position_tolerance: int) -> bool:
    """
    判斷ROI是否位於影像邊界區域（需要去重的區域）
    
    邊界區域定義：
    - 每張影像的左右邊界各 position_tolerance * 2 的寬度
    - 如果 overlap > 0，則整個重疊區域都是邊界區域
    
    根據 main.py 的邏輯：
    - current_x_offset = idx * (image_offset_x - overlap)
    - 第一張影像 (idx=0): offset = 0, ROI X範圍 [0, image_offset_x)
    - 第二張影像 (idx=1): offset = image_offset_x - overlap, ROI X範圍 [image_offset_x - overlap, 2*image_offset_x - overlap)
    - 重疊區域：X範圍 [image_offset_x - overlap, image_offset_x)
    
    Args:
        roi_x: ROI的X座標（全局座標）
        image_offset_x: 影像間X方向偏移量（等於影像寬度）
        overlap: 影像間X方向重疊長度
        position_tolerance: 位置容差（像素）
    
    Returns:
        如果ROI在邊界區域返回True，否則返回False
    """
    if image_offset_x <= 0:
        # 如果沒有影像偏移，所有ROI都需要去重（保守策略）
        return True
    
    # 計算影像間距（考慮重疊）
    image_spacing = image_offset_x - overlap
    
    if image_spacing <= 0:
        # 如果間距為0或負數，所有ROI都需要去重
        return True
    
    # 計算ROI屬於哪張影像（從0開始）
    image_idx = int(roi_x // image_spacing)
    
    # 計算該影像的起始和結束X座標（全局座標）
    image_start_x = image_idx * image_spacing
    image_end_x = (image_idx + 1) * image_spacing
    
    # 邊界區域寬度（考慮容差和安全邊距）
    boundary_width = position_tolerance * 2
    
    # 檢查是否在左邊界區域（除了第一張影像）
    if image_idx > 0:
        left_boundary = image_start_x
        if abs(roi_x - left_boundary) <= boundary_width:
            return True
    
    # 檢查是否在右邊界區域（考慮容差）
    # 右邊界是 image_end_x，但實際影像結束位置是 image_start_x + image_offset_x
    # 所以需要檢查兩個位置：
    # 1. image_end_x（影像間距邊界，考慮容差）
    # 2. image_start_x + image_offset_x（實際影像結束位置，考慮容差）
    right_boundary_spacing = image_end_x
    right_boundary_actual = image_start_x + image_offset_x
    
    # 檢查是否在間距邊界附近（考慮容差）
    if abs(roi_x - right_boundary_spacing) <= boundary_width:
        return True
    
    # 檢查是否在實際影像結束邊界附近（考慮容差）
    if abs(roi_x - right_boundary_actual) <= boundary_width:
        return True
    
    # 如果 overlap > 0，檢查是否在重疊區域內
    # 重疊區域：從 image_offset_x - overlap 到 image_offset_x（第一張影像的右側）
    # 以及從 image_start_x 到 image_start_x + overlap（後續影像的左側）
    if overlap > 0:
        # 第一張影像的重疊區域（右側）：[image_offset_x - overlap, image_offset_x)
        if image_idx == 0:
            if (image_offset_x - overlap) <= roi_x < image_offset_x:
                return True
        
        # 後續影像的重疊區域（左側）：[image_start_x, image_start_x + overlap)
        if image_idx > 0:
            if image_start_x <= roi_x < (image_start_x + overlap):
                return True
    
    return False


def separate_boundary_rois(rois: List[Dict[str, Any]], 
                          image_offset_x: int, 
                          overlap: int, 
                          position_tolerance: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    分離邊界區域ROI和內部ROI
    
    Args:
        rois: ROI列表
        image_offset_x: 影像間X方向偏移量
        overlap: 影像間X方向重疊長度
        position_tolerance: 位置容差（像素）
    
    Returns:
        (boundary_rois, internal_rois) 元組
    """
    boundary_rois = []
    internal_rois = []
    
    for roi in rois:
        roi_x = float(roi['ROI_X'])
        if is_roi_in_boundary_zone(roi_x, image_offset_x, overlap, position_tolerance):
            boundary_rois.append(roi)
        else:
            internal_rois.append(roi)
    
    return boundary_rois, internal_rois


def _grid_based_deduplicate(rois: List[Dict[str, Any]], 
                                           grid_size: int = 12, 
                                           quality_metric: str = 'Intensity x Area',
                                           enable_quality_selection: bool = True,
                                           position_tolerance: int = 10,
                                           size_tolerance: int = 5,
                                           area_similarity_threshold: float = 0.3,
                                           enable_position_check: bool = True,
                                           enable_area_similarity_check: bool = True,
                                           enable_size_check: bool = True,
                                           verbose: bool = False) -> List[Dict[str, Any]]:
    """
    基於網格的ROI去重複算法（單進程版本，內部函數）
    這是實際執行去重複邏輯的函數，不包含多進程判斷
    """
    if not rois:
        return rois
    
    # 驗證網格大小設置
    if grid_size < position_tolerance:
        if verbose:
            print(f"⚠️  警告: 網格大小 ({grid_size}px) 小於位置容差 ({position_tolerance}px)")
            print(f"   建議將網格大小設為 >= {position_tolerance}px 以確保不遺漏重複ROI")
            print(f"   自動調整網格大小為 {position_tolerance}px")
        grid_size = position_tolerance
    
    # 預先計算平方容差（優化1：避免開方運算）
    position_tolerance_sq = position_tolerance * position_tolerance
    
    # 建立網格索引字典：grid_dict[(grid_x, grid_y)] = [roi1, roi2, ...]
    grid_dict: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    
    # 階段2優化：網格內ROI的NumPy數組緩存
    grid_arrays: Dict[Tuple[int, int], Dict[str, Any]] = {}
    
    # 使用NumPy向量化的閾值（當網格內ROI數量>=此值時使用向量化）
    numpy_vectorization_threshold = 5
    
    # ROI到網格的映射（優化2：快速查找ROI所在網格）
    roi_to_grid: Dict[int, Tuple[int, int]] = {}
    
    # 最終結果列表
    processed_rois: List[Dict[str, Any]] = []
    
    total_rois = len(rois)
    if verbose:
        print(f"開始網格化去重複處理，ROI總數: {total_rois}")
        print(f"網格大小: {grid_size}px, 位置容差: {position_tolerance}px, 尺寸容差: {size_tolerance}px")
        print(f"品質指標: {quality_metric}")
        print(f"檢查選項: 位置檢查={'啟用' if enable_position_check else '停用'}, "
              f"面積相似性檢查={'啟用' if enable_area_similarity_check else '停用'}, "
              f"尺寸檢查={'啟用' if enable_size_check else '停用'}")
    
    # 進度報告間隔（每處理多少個ROI報告一次）
    progress_interval = max(1, total_rois // 100) if total_rois > 100 else 1
    
    for roi_idx, roi in enumerate(rois):
        x = int(roi['ROI_X'])
        y = int(roi['ROI_Y'])
        w = int(roi['Width'])
        h = int(roi['Height'])
        quality = roi.get(quality_metric, 0)
        
        # 計算當前ROI所在的網格座標
        grid_x = x // grid_size
        grid_y = y // grid_size
        
        # 檢查是否與已處理的ROI重複
        found_duplicate = False
        best_existing_roi = None
        best_existing_grid_key = None
        best_existing_quality = -1
        
        # 檢查當前網格和周圍8個相鄰網格（3x3區域）
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                check_grid_x = grid_x + dx
                check_grid_y = grid_y + dy
                grid_key = (check_grid_x, check_grid_y)
                
                # 如果該網格中有ROI，進行比較
                if grid_key in grid_dict:
                    roi_list = grid_dict[grid_key]
                    roi_count = len(roi_list)
                    
                    # 階段2優化：當網格內ROI數量較多時，使用NumPy向量化計算
                    if roi_count >= numpy_vectorization_threshold and grid_key in grid_arrays:
                        # 使用NumPy向量化批量計算
                        grid_data = grid_arrays[grid_key]
                        ex_x_arr = grid_data['x']
                        ex_y_arr = grid_data['y']
                        ex_w_arr = grid_data['w']
                        ex_h_arr = grid_data['h']
                        ex_quality_arr = grid_data['quality']
                        
                        # 批量計算平方距離（向量化）
                        dx_sq_arr = (x - ex_x_arr) ** 2
                        dy_sq_arr = (y - ex_y_arr) ** 2
                        pos_diff_sq_arr = dx_sq_arr + dy_sq_arr
                        
                        # 批量計算尺寸差異
                        size_diff_arr = np.abs(w - ex_w_arr) + np.abs(h - ex_h_arr)
                        
                        # 位置檢查（如果啟用）- 批量篩選
                        if enable_position_check:
                            valid_mask = pos_diff_sq_arr <= position_tolerance_sq
                        else:
                            valid_mask = np.ones(roi_count, dtype=bool)
                        
                        # 對通過位置檢查的ROI進行重複判斷
                        if np.any(valid_mask):
                            valid_indices = np.where(valid_mask)[0]
                            
                            for idx in valid_indices:
                                ex_x = int(ex_x_arr[idx])
                                ex_y = int(ex_y_arr[idx])
                                ex_w = int(ex_w_arr[idx])
                                ex_h = int(ex_h_arr[idx])
                                ex_quality = float(ex_quality_arr[idx])
                                existing_roi = roi_list[idx]
                                
                                pos_diff_sq = float(pos_diff_sq_arr[idx])
                                size_diff = int(size_diff_arr[idx])
                                
                                # 判斷是否重複
                                is_duplicate = False
                                
                                # 面積相似性檢查（如果啟用）
                                if enable_area_similarity_check:
                                    if is_area_similar(roi, existing_roi, area_similarity_threshold, verbose=False):
                                        is_duplicate = True
                                # 尺寸檢查（如果啟用且面積檢查未啟用）
                                elif enable_size_check:
                                    if size_diff <= size_tolerance:
                                        is_duplicate = True
                                # 如果只啟用位置檢查
                                elif not enable_area_similarity_check and not enable_size_check:
                                    is_duplicate = True
                                
                                if is_duplicate:
                                    found_duplicate = True
                                    if enable_quality_selection:
                                        # 啟用品質選擇，找到品質最好的ROI
                                        if ex_quality > best_existing_quality:
                                            best_existing_quality = ex_quality
                                            best_existing_roi = existing_roi
                                            best_existing_grid_key = grid_key
                                    else:
                                        # 不啟用品質選擇，保留第一個找到的
                                        best_existing_quality = ex_quality
                                        best_existing_roi = existing_roi
                                        best_existing_grid_key = grid_key
                                        break  # 找到第一個重複就退出
                            
                            # 如果不需要品質選擇且已找到重複，跳出外層循環
                            if found_duplicate and not enable_quality_selection:
                                break
                    else:
                        # 網格內ROI數量較少，使用原有循環方式（避免NumPy開銷）
                        for existing_roi in roi_list:
                            ex_x = int(existing_roi['ROI_X'])
                            ex_y = int(existing_roi['ROI_Y'])
                            ex_w = int(existing_roi['Width'])
                            ex_h = int(existing_roi['Height'])
                            ex_quality = existing_roi.get(quality_metric, 0)
                            
                            # 計算位置和尺寸差異
                            # 優化1：使用平方距離避免開方運算
                            dx_sq = (x - ex_x) ** 2
                            dy_sq = (y - ex_y) ** 2
                            pos_diff_sq = dx_sq + dy_sq
                            size_diff = abs(w - ex_w) + abs(h - ex_h)
                            
                            # 位置檢查（如果啟用）- 使用平方距離比較
                            if enable_position_check and pos_diff_sq > position_tolerance_sq:
                                continue  # 位置太遠，跳過
                            
                            # 判斷是否重複
                            is_duplicate = False
                            
                            # 面積相似性檢查（如果啟用）
                            if enable_area_similarity_check:
                                if is_area_similar(roi, existing_roi, area_similarity_threshold, verbose=False):
                                    is_duplicate = True
                            # 尺寸檢查（如果啟用且面積檢查未啟用）
                            elif enable_size_check:
                                if size_diff <= size_tolerance:
                                    is_duplicate = True
                            # 如果只啟用位置檢查
                            elif not enable_area_similarity_check and not enable_size_check:
                                is_duplicate = True
                            
                            if is_duplicate:
                                found_duplicate = True
                                if enable_quality_selection:
                                    # 啟用品質選擇，找到品質最好的ROI
                                    if ex_quality > best_existing_quality:
                                        best_existing_quality = ex_quality
                                        best_existing_roi = existing_roi
                                        best_existing_grid_key = grid_key
                                else:
                                    # 不啟用品質選擇，保留第一個找到的
                                    best_existing_quality = ex_quality
                                    best_existing_roi = existing_roi
                                    best_existing_grid_key = grid_key
                                    break  # 找到第一個重複就退出
                        
                        # 如果不需要品質選擇且已找到重複，跳出外層循環
                        if found_duplicate and not enable_quality_selection:
                            break
            
            if found_duplicate and not enable_quality_selection:
                break
        
        # 處理重複或添加新ROI
        if found_duplicate:
            if enable_quality_selection and quality > best_existing_quality:
                # 當前ROI品質更好，替換現有的
                # 優化2：使用ROI到網格的映射快速定位舊ROI所在網格
                old_roi_id = id(best_existing_roi)
                if old_roi_id in roi_to_grid:
                    old_grid_key = roi_to_grid[old_roi_id]
                    # 從原網格中移除舊ROI
                    if old_grid_key in grid_dict and best_existing_roi in grid_dict[old_grid_key]:
                        grid_dict[old_grid_key].remove(best_existing_roi)
                        if not grid_dict[old_grid_key]:  # 如果網格為空，刪除鍵
                            del grid_dict[old_grid_key]
                            # 同時刪除對應的NumPy緩存
                            if old_grid_key in grid_arrays:
                                del grid_arrays[old_grid_key]
                        else:
                            # 更新NumPy緩存（重新構建）
                            if old_grid_key in grid_arrays:
                                roi_list = grid_dict[old_grid_key]
                                if len(roi_list) >= numpy_vectorization_threshold:
                                    grid_arrays[old_grid_key] = _build_grid_array(roi_list, quality_metric)
                                else:
                                    # 如果數量減少到閾值以下，刪除緩存
                                    del grid_arrays[old_grid_key]
                    # 刪除舊的映射
                    del roi_to_grid[old_roi_id]
                else:
                    # 如果映射中沒有（不應該發生），使用舊方法作為備份
                    for gk, roi_list in list(grid_dict.items()):
                        if best_existing_roi in roi_list:
                            roi_list.remove(best_existing_roi)
                            if not roi_list:
                                del grid_dict[gk]
                                # 同時刪除對應的NumPy緩存
                                if gk in grid_arrays:
                                    del grid_arrays[gk]
                            else:
                                # 更新NumPy緩存（重新構建）
                                if gk in grid_arrays:
                                    if len(roi_list) >= numpy_vectorization_threshold:
                                        grid_arrays[gk] = _build_grid_array(roi_list, quality_metric)
                                    else:
                                        del grid_arrays[gk]
                            break
                
                # 從processed_rois中替換
                if best_existing_roi in processed_rois:
                    idx = processed_rois.index(best_existing_roi)
                    processed_rois[idx] = roi
                
                # 添加到新網格並更新映射
                grid_key = (grid_x, grid_y)
                if grid_key not in grid_dict:
                    grid_dict[grid_key] = []
                grid_dict[grid_key].append(roi)
                roi_to_grid[id(roi)] = grid_key
                
                # 更新NumPy緩存（如果網格內ROI數量達到閾值）
                roi_list = grid_dict[grid_key]
                if len(roi_list) >= numpy_vectorization_threshold:
                    grid_arrays[grid_key] = _build_grid_array(roi_list, quality_metric)
                
                if verbose:
                    print(f"ROI {roi_idx}: 替換品質較差的ROI (品質: {quality:.2f} > {best_existing_quality:.2f})")
            else:
                # 保留現有ROI，跳過當前ROI
                if verbose:
                    print(f"ROI {roi_idx}: 發現重複，保留現有ROI (品質: {best_existing_quality:.2f} >= {quality:.2f})")
        else:
            # 沒有找到重複，添加新ROI
            processed_rois.append(roi)
            
            # 添加到網格索引並建立映射
            grid_key = (grid_x, grid_y)
            if grid_key not in grid_dict:
                grid_dict[grid_key] = []
            grid_dict[grid_key].append(roi)
            roi_to_grid[id(roi)] = grid_key
            
            # 更新NumPy緩存（如果網格內ROI數量達到閾值）
            roi_list = grid_dict[grid_key]
            if len(roi_list) >= numpy_vectorization_threshold:
                grid_arrays[grid_key] = _build_grid_array(roi_list, quality_metric)
            
            if verbose:
                print(f"ROI {roi_idx}: 添加新ROI (位置: {x}, {y}, 品質: {quality:.2f})")
        
        # 進度報告
        if (roi_idx + 1) % progress_interval == 0 or roi_idx == total_rois - 1:
            progress = (roi_idx + 1) / total_rois * 100
            if verbose:
                print(f"處理進度: {roi_idx + 1}/{total_rois} ({progress:.1f}%) - 已保留: {len(processed_rois)} 個ROI")
    
    reduction_rate = (1 - len(processed_rois) / len(rois)) * 100 if rois else 0
    if verbose:
        print(f"\n去重複完成，保留ROI數量: {len(processed_rois)} (原始: {len(rois)})")
        print(f"去重複率: {reduction_rate:.1f}%")
        print(f"網格統計: 使用了 {len(grid_dict)} 個網格")
    
    return processed_rois


def grid_based_deduplicate(rois: List[Dict[str, Any]], 
                          grid_size: int = 12, 
                          quality_metric: str = 'Intensity x Area',
                          enable_quality_selection: bool = True,
                          position_tolerance: int = 10,
                          size_tolerance: int = 5,
                          area_similarity_threshold: float = 0.3,
                          enable_position_check: bool = True,
                          enable_area_similarity_check: bool = True,
                          enable_size_check: bool = True,
                          image_offset_x: int = None,
                          overlap: int = None,
                          verbose: bool = False) -> List[Dict[str, Any]]:
    """
    基於網格的ROI去重複算法，使用空間分區優化效能，支援容差和品質選擇
    
    優化策略（方案A）：
    - 如果提供了 image_offset_x 和 overlap 參數，只對邊界區域的ROI進行去重
    - 內部ROI直接保留，不進行去重處理，大幅提升效能
    
    Args:
        rois: ROI資料列表，每個ROI包含ROI_X, ROI_Y, Width, Height等屬性
        grid_size: 網格大小（像素），建議設定為容差的1.5-2倍，且 >= position_tolerance
        quality_metric: 品質指標欄位名稱，用於選擇最佳ROI
        enable_quality_selection: 是否啟用品質選擇機制
        position_tolerance: 位置容差（像素），用於判斷ROI是否重複
        size_tolerance: 尺寸容差（像素），用於判斷ROI尺寸是否相似
        area_similarity_threshold: 面積相似性閾值 (0.0-1.0)，預設0.3表示30%差異內視為相似
        enable_position_check: 是否啟用位置檢查（必須啟用）
        enable_area_similarity_check: 是否啟用面積相似性檢查（推薦）
        enable_size_check: 是否啟用尺寸檢查（備用）
        image_offset_x: 影像間X方向偏移量（可選，用於邊界區域優化）
        overlap: 影像間X方向重疊長度（可選，用於邊界區域優化）
        verbose: 是否輸出詳細日誌
    
    Returns:
        去重複後的ROI列表
    """
    if not rois:
        return rois
    
    # 方案A：如果提供了 image_offset_x 和 overlap，只對邊界區域進行去重
    if image_offset_x is not None and overlap is not None:
        # 分離邊界ROI和內部ROI
        boundary_rois, internal_rois = separate_boundary_rois(
            rois, image_offset_x, overlap, position_tolerance
        )
        
        if verbose:
            total_rois = len(rois)
            boundary_count = len(boundary_rois)
            internal_count = len(internal_rois)
            boundary_ratio = (boundary_count / total_rois * 100) if total_rois > 0 else 0
            print(f"邊界區域優化:")
            print(f"  總ROI數量: {total_rois}")
            print(f"  邊界區域ROI: {boundary_count} ({boundary_ratio:.1f}%)")
            print(f"  內部區域ROI: {internal_count} ({100-boundary_ratio:.1f}%)")
            print(f"  只對邊界區域進行去重處理...")
        
        # 只對邊界ROI進行去重
        if boundary_rois:
            deduplicated_boundary_rois = _grid_based_deduplicate(
                rois=boundary_rois,
                grid_size=grid_size,
                quality_metric=quality_metric,
                enable_quality_selection=enable_quality_selection,
                position_tolerance=position_tolerance,
                size_tolerance=size_tolerance,
                area_similarity_threshold=area_similarity_threshold,
                enable_position_check=enable_position_check,
                enable_area_similarity_check=enable_area_similarity_check,
                enable_size_check=enable_size_check,
                verbose=verbose
            )
        else:
            deduplicated_boundary_rois = []
        
        # 合併去重後的邊界ROI和內部ROI
        result = deduplicated_boundary_rois + internal_rois
        
        if verbose:
            print(f"去重完成: 邊界區域 {boundary_count} -> {len(deduplicated_boundary_rois)}, "
                  f"內部區域 {internal_count} (未處理)")
        
        return result
    else:
        # 向後兼容：如果沒有提供邊界參數，對所有ROI進行去重
        return _grid_based_deduplicate(
            rois=rois,
            grid_size=grid_size,
            quality_metric=quality_metric,
            enable_quality_selection=enable_quality_selection,
            position_tolerance=position_tolerance,
            size_tolerance=size_tolerance,
            area_similarity_threshold=area_similarity_threshold,
            enable_position_check=enable_position_check,
            enable_area_similarity_check=enable_area_similarity_check,
            enable_size_check=enable_size_check,
            verbose=verbose
        )


def calculate_optimal_grid_size(rois: List[Dict[str, Any]], 
                               tolerance: int = 8,
                               roi_avg_size: float = None) -> int:
    """
    根據位置容差和ROI尺寸計算最佳網格大小
    
    核心原則：
    1. grid_size >= position_tolerance（保證不遺漏）
    2. grid_size = position_tolerance × 1.5 ~ 2.0（最佳效能）
    
    Args:
        rois: ROI資料列表（可選，用於計算平均ROI尺寸）
        tolerance: 位置容差（像素）
        roi_avg_size: ROI平均尺寸（可選，用於效能微調）
    
    Returns:
        建議的網格大小
    """
    if tolerance <= 0:
        return 15  # 預設值
    
    # 最小網格大小（保證不遺漏）
    min_grid_size = tolerance
    
    # 推薦網格大小（最佳效能範圍：1.5 ~ 2.0倍容差）
    optimal_grid_size = int(tolerance * 1.5)
    
    # 如果提供了ROI平均尺寸，可以根據ROI大小微調
    if roi_avg_size is None and rois:
        # 計算ROI尺寸統計
        roi_widths = [roi['Width'] for roi in rois]
        roi_heights = [roi['Height'] for roi in rois]
        
        if roi_widths and roi_heights:
            avg_width = sum(roi_widths) / len(roi_widths)
            avg_height = sum(roi_heights) / len(roi_heights)
            roi_avg_size = (avg_width + avg_height) / 2
    
    # 如果ROI很大，可以稍微增大網格以提升效能（但不超過容差的3倍）
    if roi_avg_size and roi_avg_size > 500:
        optimal_grid_size = min(optimal_grid_size, int(tolerance * 2.0))
    
    # 確保不小於最小值
    optimal_grid_size = max(optimal_grid_size, min_grid_size)
    
    # 確保不超過容差的3倍（避免網格過大導致效能下降）
    optimal_grid_size = min(optimal_grid_size, tolerance * 3)
    
    if rois:
        print(f"計算最佳網格大小: {optimal_grid_size}px")
        print(f"  位置容差: {tolerance}px")
        print(f"  最小網格大小（保證不遺漏）: {min_grid_size}px")
        print(f"  推薦網格大小（最佳效能）: {optimal_grid_size}px")
        if roi_avg_size:
            print(f"  ROI平均尺寸: {roi_avg_size:.1f}px")
        print(f"  ROI數量: {len(rois)}")
    
    return optimal_grid_size


def analyze_duplicate_patterns(rois: List[Dict[str, Any]], 
                              grid_size: int = 12) -> Dict[str, Any]:
    """
    分析ROI重複模式，提供統計資訊
    
    Args:
        rois: ROI資料列表
        grid_size: 網格大小
    
    Returns:
        重複模式分析結果
    """
    if not rois:
        return {"total_rois": 0, "duplicate_groups": 0, "duplicate_rate": 0.0}
    
    grid_rois = {}
    duplicate_groups = []
    
    for roi in rois:
        x = int(roi['ROI_X'])
        y = int(roi['ROI_Y'])
        w = int(roi['Width'])
        h = int(roi['Height'])
        
        grid_x = x // grid_size
        grid_y = y // grid_size
        key = (grid_x, grid_y, w, h)
        
        if key in grid_rois:
            if key not in [group['key'] for group in duplicate_groups]:
                duplicate_groups.append({
                    'key': key,
                    'rois': [grid_rois[key], roi],
                    'count': 2
                })
            else:
                # 找到對應的組，添加ROI
                for group in duplicate_groups:
                    if group['key'] == key:
                        group['rois'].append(roi)
                        group['count'] += 1
                        break
        else:
            grid_rois[key] = roi
    
    total_rois = len(rois)
    duplicate_count = sum(group['count'] for group in duplicate_groups)
    duplicate_rate = duplicate_count / total_rois if total_rois > 0 else 0
    
    analysis = {
        "total_rois": total_rois,
        "duplicate_groups": len(duplicate_groups),
        "duplicate_count": duplicate_count,
        "duplicate_rate": duplicate_rate,
        "grid_size": grid_size,
        "groups_detail": duplicate_groups
    }
    
    print(f"重複模式分析:")
    print(f"  總ROI數量: {total_rois}")
    print(f"  重複組數: {len(duplicate_groups)}")
    print(f"  重複ROI數量: {duplicate_count}")
    print(f"  重複率: {duplicate_rate * 100:.1f}%")
    
    return analysis


def validate_deduplication_result(original_rois: List[Dict[str, Any]], 
                                deduplicated_rois: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    驗證去重複結果的正確性
    
    Args:
        original_rois: 原始ROI列表
        deduplicated_rois: 去重複後的ROI列表
    
    Returns:
        驗證結果
    """
    original_count = len(original_rois)
    deduplicated_count = len(deduplicated_rois)
    
    # 檢查數量變化
    reduction_count = original_count - deduplicated_count
    reduction_rate = reduction_count / original_count if original_count > 0 else 0
    
    # 檢查是否有ROI遺失（簡單檢查）
    original_positions = set((roi['ROI_X'], roi['ROI_Y'], roi['Width'], roi['Height']) for roi in original_rois)
    deduplicated_positions = set((roi['ROI_X'], roi['ROI_Y'], roi['Width'], roi['Height']) for roi in deduplicated_rois)
    
    # 檢查去重複後的ROI是否都在原始ROI中
    missing_rois = deduplicated_positions - original_positions
    is_valid = len(missing_rois) == 0
    
    validation_result = {
        "is_valid": is_valid,
        "original_count": original_count,
        "deduplicated_count": deduplicated_count,
        "reduction_count": reduction_count,
        "reduction_rate": reduction_rate,
        "missing_rois_count": len(missing_rois),
        "missing_rois": list(missing_rois)
    }
    
    print(f"去重複結果驗證:")
    print(f"  原始ROI數量: {original_count}")
    print(f"  去重複後數量: {deduplicated_count}")
    print(f"  減少數量: {reduction_count}")
    print(f"  減少率: {reduction_rate * 100:.1f}%")
    print(f"  結果有效性: {'通過' if is_valid else '失敗'}")
    
    if missing_rois:
        print(f"  警告: 發現 {len(missing_rois)} 個不存在的ROI")
    
    return validation_result
