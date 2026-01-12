import cv2
import numpy as np
from PIL import Image
import pandas as pd
import os

# Set paths for input and output folders
input_folder = 'input'
output_folder = 'output'
# 設定各個方向的偏移量
# 小圖的x, y方向偏移
tile_offset_x = 5000
tile_offset_y = 36667
# 整張圖的x, y方向偏移
image_offset_x = 15000
image_offset_y = 0
Image.MAX_IMAGE_PIXELS = None

# Ensure the output folder exists
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Initialize list to store DataFrames
dfs = []

# Get filenames of images in the input folder
filenames = [f for f in os.listdir(input_folder) if f.lower().endswith((".jpg", ".png", "tif"))]
filenames.sort()  # Ensure filenames are sorted for proper offset handling
total_files = len(filenames)
batch_size = 10  # Data of 10 images per CSV file

csv_count = 0  # Count of CSV files
total_rows = 0  # Total rows in the current batch of 13 CSV files
rows_summary = ""  # String to accumulate summary of row counts for text file output

def split_image(image, rows, cols):
    """Split the image into rows x cols grid."""
    h, w = image.shape[:2]
    tile_h, tile_w = h // rows, w // cols
    tiles = []

    for row in range(rows):
        for col in range(cols):
            x_start, x_end = col * tile_w, (col + 1) * tile_w
            y_start, y_end = row * tile_h, (row + 1) * tile_h
            tile = image[y_start:y_end, x_start:x_end]

            # Ensure tile has 3 channels for compatibility
            if len(tile.shape) == 2:
                tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)

            tiles.append(((row, col), tile))

    return tiles, tile_h, tile_w

def stitch_tiles(tiles, rows, cols, tile_h, tile_w, tile_offset_x, tile_offset_y):
    """Stitch tiles back into a single image."""
    full_height = tile_h * rows + (rows - 1) * tile_offset_y
    full_width = tile_w * cols + (cols - 1) * tile_offset_x
    stitched = np.zeros((full_height, full_width, 3), dtype=np.uint8)

    for (row, col), tile in tiles:
        y_start = row * (tile_h + tile_offset_y)
        y_end = y_start + tile.shape[0]
        x_start = col * (tile_w + tile_offset_x)
        x_end = x_start + tile.shape[1]

        # Place the tile in the stitched image
        stitched[y_start:y_end, x_start:x_end] = tile

    return stitched

def assign_roi_labels(rois):
    """Assign ROI labels based on x, y coordinates with tolerance."""
    if not rois:
        return rois

    threshold = 2
    rows = []
    current_row = [rois[0]]

    # First pass: Group ROIs into rows based on Y coordinates
    for i in range(1, len(rois)):
        current_roi = rois[i]
        prev_roi = current_row[-1]

        if abs(current_roi['ROI_Y'] - prev_roi['ROI_Y']) <= threshold:
            # Same row
            current_row.append(current_roi)
        else:
            # New row
            rows.append(current_row)
            current_row = [current_roi]
    rows.append(current_row)

    # Second pass: Sort ROIs within each row by X coordinate
    label = 0
    processed_rois = []
    for row_idx, row in enumerate(rows):
        row.sort(key=lambda roi: roi['ROI_X'])

        for col_idx, roi in enumerate(row):
            roi['Row'] = row_idx
            roi['Col'] = col_idx
            roi['Label'] = label
            label += 1
            processed_rois.append(roi)

    return processed_rois

for i in range(0, total_files, batch_size):
    dfs = []  # Store DataFrames for each batch
    batch_filenames = filenames[i:i+batch_size]

    for idx, filename in enumerate(batch_filenames):
        # Open image and convert to grayscale
        image_path = os.path.join(input_folder, filename)
        image = Image.open(image_path).convert('L')

        # Convert to NumPy array for processing
        image_np = np.array(image)

        # Split image into 10x3 grid
        tiles, tile_h, tile_w = split_image(image_np, rows=3, cols=3)

        # Calculate X and Y offsets for current image
        current_x_offset = idx * image_offset_x
        current_y_offset = (idx // 3) * image_offset_y  # 每三張裁切增加一次 Y 偏移

        # Process each tile
        processed_tiles = []
        all_rois = []
        roi_set = set()  # To track unique ROIs
        for (row, col), tile in tiles:
            tile_filename = f"{filename}_tile_{row}_{col}.jpg"
            tile_path = os.path.join(output_folder, tile_filename)

            # Save the tile
            Image.fromarray(tile).save(tile_path)

            # Set binary threshold and apply binarization
            gray_tile = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
            _, thresholded = cv2.threshold(gray_tile, 120, 255, cv2.THRESH_BINARY)

            # Find contours
            contours, _ = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Process contours
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                area = cv2.contourArea(contour)
                roi = gray_tile[y:y+h, x:x+w]
                mean_val = cv2.mean(roi)[0]
                it = mean_val * area

                it_min_threshold = 100000
                it_max_threshold = 1000000
                width_max = 46
                height_max = 96
                width_min = 34
                height_min = 84

                if (it_min_threshold <= it <= it_max_threshold and 
                    width_min < w < width_max and 
                    height_min < h < height_max):
                    
                    adjusted_x = x + current_x_offset + col * tile_offset_x
                    adjusted_y = y + current_y_offset + row * tile_offset_y
                    roi_key = (adjusted_x, adjusted_y, w, h)

                    if roi_key not in roi_set:
                        roi_set.add(roi_key)
                        cv2.rectangle(tile, (x, y), (x+w, y+h), (0, 255, 0), 2)

                        roi_data = {
                            'Filename': tile_filename,
                            'ROI_X': adjusted_x,
                            'ROI_Y': adjusted_y,
                            'Width': w,
                            'Height': h,
                            'Mean_Intensity': mean_val,
                            'Area': area,
                            'Intensity x Area': it
                        }
                        all_rois.append(roi_data)

            processed_tiles.append(((row, col), tile))

            # Save marked tile
            marked_tile_path = os.path.join(output_folder, f'marked_{tile_filename}')
            cv2.imwrite(marked_tile_path, tile)

        # Stitch processed tiles
        if processed_tiles:
            stitched_image = stitch_tiles(processed_tiles, rows=3, cols=3, tile_h=tile_h, tile_w=tile_w, tile_offset_x=tile_offset_x, tile_offset_y=tile_offset_y)
            stitched_image_path = os.path.join(output_folder, f"stitched_{filename}")
            cv2.imwrite(stitched_image_path, stitched_image)

        # Process ROIs and create DataFrame
        if all_rois:
            all_rois = assign_roi_labels(all_rois)
            labeled_df = pd.DataFrame(all_rois)
            dfs.append(labeled_df)

    # Save batch data to CSV
    if dfs:
        all_data = pd.concat(dfs, ignore_index=True)
        csv_output_path = os.path.join(output_folder, f'contour_data_batch_{i//batch_size + 1}.csv')

        try:
            all_data.to_csv(csv_output_path, index=False)
            csv_count += 1
            total_rows += len(all_data)

            if csv_count % 13 == 0 or i + batch_size >= total_files:
                rows_summary += f"Rows in last {csv_count} CSV files: {total_rows}\n"
                total_rows = 0
        except Exception as e:
            print(f"Failed to save CSV: {e}")

# Save the row summary
summary_file_path = os.path.join(output_folder, 'rows_summary.txt')
with open(summary_file_path, 'w') as f:
    f.write(rows_summary)

print("Processing complete. Check the output folder for results.")
