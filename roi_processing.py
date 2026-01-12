import pandas as pd
import os

def assign_roi_labels(rois, y_tolerance=2):
    """
    根據 Y 座標分組，再根據 X 排序，最後指派 Label。
    y_tolerance：Y 座標的容忍度，用於將多個 ROI 歸為同一列。
    """
    if not rois:
        return rois

    # 先按 Y 排序
    rois = sorted(rois, key=lambda r: r['ROI_Y'])

    rows = []
    current_row = [rois[0]]
    for i in range(1, len(rois)):
        curr = rois[i]
        prev = current_row[-1]
        if abs(curr['ROI_Y'] - prev['ROI_Y']) <= y_tolerance:
            current_row.append(curr)
        else:
            rows.append(current_row)
            current_row = [curr]
    rows.append(current_row)

    # 每一行再依 X 排序並給 Label
    label = 0
    processed = []
    for row_idx, row in enumerate(rows):
        row.sort(key=lambda r: r['ROI_X'])
        for col_idx, roi in enumerate(row):
            roi['Row'] = row_idx
            roi['Col'] = col_idx
            roi['Label'] = label
            label += 1
            processed.append(roi)
    return processed

def save_roi_data(rois, output_folder, filename="roi_data.csv"):
    """
    將 ROI 資料儲存為 CSV。若 rois 為空，不進行存檔。
    """
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    if not rois:
        print("警告：沒有 ROI 資料可存檔。")
        return

    df = pd.DataFrame(rois)
    csv_path = os.path.join(output_folder, filename)
    df.to_csv(csv_path, index=False)
    print(f"ROI data saved to {csv_path}")
