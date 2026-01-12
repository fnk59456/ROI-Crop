#!/usr/bin/env python3
"""
調試去重複問題
詳細分析為什麼還有ROI沒有被正確去重複
"""

from grid_deduplication import grid_based_deduplicate
import random

def create_debug_rois():
    """創建調試用的ROI數據"""
    rois = []
    
    # 模擬scan1.tif的ROI
    scan1_rois = [
        {"Filename": "scan1.tif", "ROI_X": 3782, "ROI_Y": 213, "Width": 782, "Height": 773, "Intensity x Area": 1000},
        {"Filename": "scan1.tif", "ROI_X": 3782, "ROI_Y": 213, "Width": 782, "Height": 773, "Intensity x Area": 1200},
        {"Filename": "scan1.tif", "ROI_X": 3782, "ROI_Y": 213, "Width": 782, "Height": 773, "Intensity x Area": 1100},
        {"Filename": "scan1.tif", "ROI_X": 3782, "ROI_Y": 213, "Width": 782, "Height": 773, "Intensity x Area": 1300},
        {"Filename": "scan1.tif", "ROI_X": 3782, "ROI_Y": 213, "Width": 782, "Height": 773, "Intensity x Area": 1050},
    ]
    
    # 模擬scan2.tif的ROI（X座標差8像素，Y座標差2像素）
    scan2_rois = [
        {"Filename": "scan2.tif", "ROI_X": 3790, "ROI_Y": 211, "Width": 782, "Height": 774, "Intensity x Area": 1150},
        {"Filename": "scan2.tif", "ROI_X": 3790, "ROI_Y": 211, "Width": 782, "Height": 774, "Intensity x Area": 1250},
        {"Filename": "scan2.tif", "ROI_X": 3790, "ROI_Y": 211, "Width": 782, "Height": 774, "Intensity x Area": 1080},
        {"Filename": "scan2.tif", "ROI_X": 3790, "ROI_Y": 211, "Width": 782, "Height": 774, "Intensity x Area": 1350},
        {"Filename": "scan2.tif", "ROI_X": 3790, "ROI_Y": 211, "Width": 782, "Height": 774, "Intensity x Area": 1020},
    ]
    
    # 添加一些不重複的ROI
    unique_rois = [
        {"Filename": "scan1.tif", "ROI_X": 1000, "ROI_Y": 1000, "Width": 750, "Height": 750, "Intensity x Area": 800},
        {"Filename": "scan2.tif", "ROI_X": 2000, "ROI_Y": 2000, "Width": 750, "Height": 750, "Intensity x Area": 900},
        {"Filename": "scan1.tif", "ROI_X": 3000, "ROI_Y": 3000, "Width": 750, "Height": 750, "Intensity x Area": 850},
    ]
    
    # 合併所有ROI並打亂順序
    all_rois = scan1_rois + scan2_rois + unique_rois
    random.shuffle(all_rois)
    
    return all_rois

def analyze_duplicates(rois):
    """分析ROI中的重複模式"""
    print("=== 重複模式分析 ===")
    
    # 按位置分組
    position_groups = {}
    for i, roi in enumerate(rois):
        pos_key = (roi['ROI_X'], roi['ROI_Y'])
        if pos_key not in position_groups:
            position_groups[pos_key] = []
        position_groups[pos_key].append((i, roi))
    
    print(f"位置分組數量: {len(position_groups)}")
    
    for pos_key, group in position_groups.items():
        if len(group) > 1:
            print(f"重複位置 {pos_key}: {len(group)}個ROI")
            for idx, roi in group:
                print(f"  {idx}: {roi['Filename']} 品質({roi['Intensity x Area']})")
    
    print()

def debug_deduplication():
    """調試去重複過程"""
    print("=== 調試去重複過程 ===\n")
    
    # 創建測試數據
    rois = create_debug_rois()
    print(f"原始ROI數量: {len(rois)}")
    
    # 分析重複模式
    analyze_duplicates(rois)
    
    # 顯示原始數據
    print("原始ROI數據:")
    for i, roi in enumerate(rois):
        print(f"  {i}: {roi['Filename']} - 位置({roi['ROI_X']}, {roi['ROI_Y']}) 尺寸({roi['Width']}x{roi['Height']}) 品質({roi['Intensity x Area']})")
    
    print("\n" + "="*60 + "\n")
    
    # 執行去重複並詳細記錄
    print("=== 執行去重複 ===")
    deduplicated = grid_based_deduplicate(
        rois.copy(),
        grid_size=15,
        quality_metric='Intensity x Area',
        enable_quality_selection=True,
        position_tolerance=10,
        size_tolerance=5
    )
    
    print(f"\n去重複結果: {len(rois)} -> {len(deduplicated)}")
    print(f"去重複率: {(1 - len(deduplicated) / len(rois)) * 100:.1f}%")
    
    # 分析去重複後的數據
    print("\n去重複後的ROI:")
    for i, roi in enumerate(deduplicated):
        print(f"  {i}: {roi['Filename']} - 位置({roi['ROI_X']}, {roi['ROI_Y']}) 尺寸({roi['Width']}x{roi['Height']}) 品質({roi['Intensity x Area']})")
    
    # 檢查是否還有重複
    print("\n=== 檢查去重複後是否還有重複 ===")
    remaining_duplicates = []
    for i in range(len(deduplicated)):
        for j in range(i + 1, len(deduplicated)):
            roi1 = deduplicated[i]
            roi2 = deduplicated[j]
            
            pos_diff = ((roi1['ROI_X'] - roi2['ROI_X']) ** 2 + (roi1['ROI_Y'] - roi2['ROI_Y']) ** 2) ** 0.5
            size_diff = abs(roi1['Width'] - roi2['Width']) + abs(roi1['Height'] - roi2['Height'])
            
            if pos_diff <= 10 and size_diff <= 5:
                remaining_duplicates.append((i, j, pos_diff, size_diff))
                print(f"發現剩餘重複: ROI {i} 和 ROI {j}, 位置差: {pos_diff:.1f}px, 尺寸差: {size_diff}px")
    
    if not remaining_duplicates:
        print("去重複後沒有剩餘重複ROI")
    else:
        print(f"發現 {len(remaining_duplicates)} 組剩餘重複")

if __name__ == "__main__":
    debug_deduplication()
