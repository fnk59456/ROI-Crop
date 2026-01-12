import sys
import os
import time
import datetime
import json
import cv2
import numpy as np
from PIL import Image
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton, QLabel,
    QFileDialog, QSpinBox, QTableWidget, QTableWidgetItem,
    QMessageBox, QProgressBar, QHBoxLayout, QTextEdit, QCheckBox
)

from image_processing import split_image, detect_contours_on_tile
from roi_processing import assign_roi_labels, save_roi_data
from grid_deduplication import grid_based_deduplicate, calculate_optimal_grid_size, analyze_duplicate_patterns

Image.MAX_IMAGE_PIXELS = None

class Worker(QThread):
    progressChanged = pyqtSignal(int, int, float)
    roiDataReady = pyqtSignal(list, int, float)
    messageSignal = pyqtSignal(str)

    def __init__(
        self,
        input_folder,
        output_folder,
        tile_offset_x,
        tile_offset_y,
        image_offset_x,
        image_offset_y,
        rows, cols,
        it_min_threshold,
        it_max_threshold,
        width_min,
        width_max,
        height_min,
        height_max,
        binary_threshold,
        overlap,
        binary_inv,
        save_crops,
        enable_grid_dedup,
        grid_size,
        quality_metric,
        position_tolerance,
        size_tolerance,
        area_similarity_threshold,
        enable_position_check,
        enable_area_similarity_check,
        enable_size_check,
        crop_expand_offset
    ):
        super().__init__()
        self.input_folder = input_folder
        self.output_folder = output_folder

        # offset
        self.tile_offset_x = tile_offset_x
        self.tile_offset_y = tile_offset_y
        self.image_offset_x = image_offset_x
        self.image_offset_y = image_offset_y

        self.rows = rows
        self.cols = cols

        self.it_min_threshold = it_min_threshold
        self.it_max_threshold = it_max_threshold
        self.width_min = width_min
        self.width_max = width_max
        self.height_min = height_min
        self.height_max = height_max
        self.binary_threshold = binary_threshold
        self.overlap = overlap
        self.binary_inv = binary_inv
        self.save_crops = save_crops
        
        # 網格化去重複參數
        self.enable_grid_dedup = enable_grid_dedup
        self.grid_size = grid_size
        self.quality_metric = quality_metric
        self.position_tolerance = position_tolerance
        self.size_tolerance = size_tolerance
        self.area_similarity_threshold = area_similarity_threshold
        self.enable_position_check = enable_position_check
        self.enable_area_similarity_check = enable_area_similarity_check
        self.enable_size_check = enable_size_check
        self.crop_expand_offset = crop_expand_offset

        self.roi_data = []
        self.start_time = 0

    def run(self):
        self.start_time = time.time()

        filenames = [f for f in os.listdir(self.input_folder)
                     if f.lower().endswith(('.jpg', '.png', '.tif'))]
        
        # 自定义排序函数，确保scan1, scan2, scan3...的顺序
        def natural_sort_key(filename):
            # 提取文件名中的数字部分
            import re
            match = re.search(r'scan(\d+)', filename.lower())
            if match:
                return int(match.group(1))
            return 0
        
        # 重新排序文件
        filenames = sorted(filenames, key=natural_sort_key)
        total_files = len(filenames)
        if total_files == 0:
            self.messageSignal.emit("沒有可處理的影像檔。")
            self.roiDataReady.emit([], 0, 0)
            return

        if not os.path.exists(self.output_folder):
            os.makedirs(self.output_folder)

        roi_set = set()
        for idx, filename in enumerate(filenames):
            elapsed = time.time() - self.start_time
            self.progressChanged.emit(idx + 1, total_files, elapsed)

            image_path = os.path.join(self.input_folder, filename)
            try:
                pil_img = Image.open(image_path).convert('L')
                image_np = np.array(pil_img)
            except Exception as e:
                self.messageSignal.emit(f"讀取失敗: {filename}, 錯誤: {e}")
                continue

            # 分割影像
            tiles, tile_h, tile_w = split_image(image_np, self.rows, self.cols)

            current_x_offset = idx * (self.image_offset_x - self.overlap)
            # 只有當 image_offset_y > 0 時才啟用網格排列，否則為水平拍攝模式
            current_y_offset = (self.image_offset_y * (idx // 3)) if self.image_offset_y > 0 else 0

            for (r, c), tile_np in tiles:
                rois_local = detect_contours_on_tile(
                    tile_np,
                    self.binary_threshold,
                    self.it_min_threshold, self.it_max_threshold,
                    self.width_min, self.width_max,
                    self.height_min, self.height_max,
                    self.binary_inv
                )
                for roi_local in rois_local:
                    x_local = roi_local["localX"]
                    y_local = roi_local["localY"]
                    w = roi_local["Width"]
                    h = roi_local["Height"]

                    adjusted_x = x_local + current_x_offset + c * self.tile_offset_x
                    adjusted_y = y_local + current_y_offset + r * self.tile_offset_y
                    key = (adjusted_x, adjusted_y, w, h)

                    if key not in roi_set:
                        roi_set.add(key)
                        # 生成與crop輸出一致的檔名格式
                        crop_filename = f"ROI{adjusted_x}_{adjusted_y}.png"
                        
                        self.roi_data.append({
                            "Filename": crop_filename,
                            "ORI": filename,  # 原始圖片來源
                            "Tile_Row": r,
                            "Tile_Col": c,
                            "ROI_X": adjusted_x,
                            "ROI_Y": adjusted_y,
                            "Width": w,
                            "Height": h,
                            "Mean_Intensity": roi_local["Mean_Intensity"],
                            "Area": roi_local["Area"],
                            "Intensity x Area": roi_local["Intensity x Area"],
                            "Angle": roi_local["Angle"]
                        })

        # 網格化去重複處理
        if self.enable_grid_dedup and self.roi_data:
            self.messageSignal.emit("開始網格化去重複處理...")
            original_count = len(self.roi_data)
            
            # 如果grid_size為0，自動計算最佳網格大小
            if self.grid_size <= 0:
                self.grid_size = calculate_optimal_grid_size(
                    self.roi_data, 
                    tolerance=self.position_tolerance
                )
                self.messageSignal.emit(f"自動計算網格大小: {self.grid_size}px (基於位置容差 {self.position_tolerance}px)")
            
            # 執行網格化去重複（方案A：只對邊界區域進行去重）
            self.roi_data = grid_based_deduplicate(
                self.roi_data, 
                grid_size=self.grid_size,
                quality_metric=self.quality_metric,
                enable_quality_selection=True,
                position_tolerance=self.position_tolerance,  # 使用GUI設定的位置容差
                size_tolerance=self.size_tolerance,          # 使用GUI設定的尺寸容差
                area_similarity_threshold=self.area_similarity_threshold,  # 使用GUI設定的面積相似性閾值
                enable_position_check=self.enable_position_check,
                enable_area_similarity_check=self.enable_area_similarity_check,
                enable_size_check=self.enable_size_check,
                image_offset_x=self.image_offset_x,  # 傳遞影像間X方向偏移量
                overlap=self.overlap                # 傳遞影像間X方向重疊長度
            )
            
            deduplicated_count = len(self.roi_data)
            reduction_rate = (original_count - deduplicated_count) / original_count * 100
            self.messageSignal.emit(f"去重複完成: {original_count} -> {deduplicated_count} (減少 {reduction_rate:.1f}%)")
            
            # 分析重複模式
            analysis = analyze_duplicate_patterns(self.roi_data, self.grid_size)
            self.messageSignal.emit(f"重複率: {analysis['duplicate_rate']*100:.1f}%")

        self.roi_data = assign_roi_labels(self.roi_data)
        save_roi_data(self.roi_data, self.output_folder, "roi_data.csv")

        # 如果勾选了保存ROI图片，则保存ROI图片
        if self.save_crops:
            from crop import save_roi_crops
            save_roi_crops(
                self.roi_data, 
                self.input_folder, 
                self.output_folder,
                self.tile_offset_x,
                self.tile_offset_y,
                self.image_offset_x,
                self.image_offset_y,
                self.overlap,
                self.crop_expand_offset
            )

        total_elapsed = time.time() - self.start_time
        self.roiDataReady.emit(self.roi_data, len(self.roi_data), total_elapsed)


class ImageProcessorGUI(QWidget):
    def __init__(self):
        super().__init__()

        # 預設參數
        self.input_folder = ""
        self.output_folder = ""
        self.tile_offset_x = 0
        self.tile_offset_y = 0
        self.image_offset_x = 15000
        self.image_offset_y = 0
        self.rows = 1
        self.cols = 1
        self.it_min_threshold = 100000
        self.it_max_threshold = 100000000
        self.width_min = 600    # 最小寬度
        self.width_max = 800    # 最大寬度
        self.height_min = 600   # 最小高度
        self.height_max = 800   # 最大高度
        self.binary_threshold = 80
        self.overlap = 0
        self.binary_inv = True
        self.save_crops = True
        self.crop_expand_offset = 30  # ROI外擴像素數（預設30px）
        
        # 網格化去重複參數
        self.enable_grid_dedup = True
        self.grid_size = 15  # 針對750x750 ROI優化
        self.quality_metric = "Intensity x Area"
        self.position_tolerance = 15  # 位置容差（像素）
        self.size_tolerance = 5       # 尺寸容差（像素）
        self.area_similarity_threshold = 0.3  # 面積相似性閾值 (30%)
        
        # 檢查選項（可選）
        self.enable_position_check = True      # 位置檢查（必須）
        self.enable_area_similarity_check = False  # 面積相似性檢查
        self.enable_size_check = False         # 尺寸檢查
        
        self.roi_data = []
        self.worker = None

        self.initUI()

    def initUI(self):
        layout = QVBoxLayout()

        # 資料夾選擇
        self.input_label = QLabel("Input Folder: Not Selected")
        btn_input = QPushButton("Select Input Folder")
        btn_input.clicked.connect(self.select_input_folder)
        layout.addWidget(self.input_label)
        layout.addWidget(btn_input)

        self.output_label = QLabel("Output Folder: Not Selected")
        btn_output = QPushButton("Select Output Folder")
        btn_output.clicked.connect(self.select_output_folder)
        layout.addWidget(self.output_label)
        layout.addWidget(btn_output)

        # 參數匯出/匯入按鈕
        param_buttons_layout = QHBoxLayout()
        btn_export = QPushButton("📤 Export Parameters")
        btn_export.clicked.connect(self.export_parameters_to_json)
        btn_export.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 8px;")
        btn_import = QPushButton("📥 Import Parameters")
        btn_import.clicked.connect(self.import_parameters_from_json)
        btn_import.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold; padding: 8px;")
        param_buttons_layout.addWidget(btn_export)
        param_buttons_layout.addWidget(btn_import)
        layout.addLayout(param_buttons_layout)

        # offset
        self.tile_offset_x_input = QSpinBox()
        self.tile_offset_x_input.setRange(0, 999999)
        self.tile_offset_x_input.setValue(self.tile_offset_x)
        self.tile_offset_x_input.setPrefix("Tile Offset X: ")
        self.tile_offset_x_input.valueChanged.connect(self.update_tile_offset_x)
        layout.addWidget(self.tile_offset_x_input)

        self.tile_offset_y_input = QSpinBox()
        self.tile_offset_y_input.setRange(0, 999999)
        self.tile_offset_y_input.setValue(self.tile_offset_y)
        self.tile_offset_y_input.setPrefix("Tile Offset Y: ")
        self.tile_offset_y_input.valueChanged.connect(self.update_tile_offset_y)
        layout.addWidget(self.tile_offset_y_input)

        self.image_offset_x_input = QSpinBox()
        self.image_offset_x_input.setRange(0, 999999)
        self.image_offset_x_input.setValue(self.image_offset_x)
        self.image_offset_x_input.setPrefix("Image Offset X: ")
        self.image_offset_x_input.valueChanged.connect(self.update_image_offset_x)
        layout.addWidget(self.image_offset_x_input)

        self.image_offset_y_input = QSpinBox()
        self.image_offset_y_input.setRange(0, 999999)
        self.image_offset_y_input.setValue(self.image_offset_y)
        self.image_offset_y_input.setPrefix("Image Offset Y: ")
        self.image_offset_y_input.valueChanged.connect(self.update_image_offset_y)
        layout.addWidget(self.image_offset_y_input)

        # rows, cols
        self.rows_input = QSpinBox()
        self.rows_input.setRange(1, 10)
        self.rows_input.setValue(self.rows)
        self.rows_input.setPrefix("Rows: ")
        self.rows_input.valueChanged.connect(self.update_rows)
        layout.addWidget(self.rows_input)

        self.cols_input = QSpinBox()
        self.cols_input.setRange(1, 10)
        self.cols_input.setValue(self.cols)
        self.cols_input.setPrefix("Cols: ")
        self.cols_input.valueChanged.connect(self.update_cols)
        layout.addWidget(self.cols_input)

        # ROI 閾值
        self.it_min_input = QSpinBox()
        self.it_min_input.setRange(0, 999999999)
        self.it_min_input.setValue(self.it_min_threshold)
        self.it_min_input.setPrefix("Min IT: ")
        self.it_min_input.valueChanged.connect(self.update_it_min)
        layout.addWidget(self.it_min_input)

        self.it_max_input = QSpinBox()
        self.it_max_input.setRange(0, 999999999)
        self.it_max_input.setValue(self.it_max_threshold)
        self.it_max_input.setPrefix("Max IT: ")
        self.it_max_input.valueChanged.connect(self.update_it_max)
        layout.addWidget(self.it_max_input)


        # 長寬限制設定
        width_height_group = QLabel("矩形抓取 - 長寬限制")
        width_height_group.setStyleSheet("font-weight: bold; color: #333; margin-top: 10px;")
        layout.addWidget(width_height_group)

        self.width_min_input = QSpinBox()
        self.width_min_input.setRange(1, 9999)
        self.width_min_input.setValue(self.width_min)
        self.width_min_input.setPrefix("Min Width: ")
        self.width_min_input.valueChanged.connect(self.update_width_min)
        layout.addWidget(self.width_min_input)

        self.width_max_input = QSpinBox()
        self.width_max_input.setRange(1, 9999)
        self.width_max_input.setValue(self.width_max)
        self.width_max_input.setPrefix("Max Width: ")
        self.width_max_input.valueChanged.connect(self.update_width_max)
        layout.addWidget(self.width_max_input)

        self.height_min_input = QSpinBox()
        self.height_min_input.setRange(1, 9999)
        self.height_min_input.setValue(self.height_min)
        self.height_min_input.setPrefix("Min Height: ")
        self.height_min_input.valueChanged.connect(self.update_height_min)
        layout.addWidget(self.height_min_input)

        self.height_max_input = QSpinBox()
        self.height_max_input.setRange(1, 9999)
        self.height_max_input.setValue(self.height_max)
        self.height_max_input.setPrefix("Max Height: ")
        self.height_max_input.valueChanged.connect(self.update_height_max)
        layout.addWidget(self.height_max_input)

        self.binary_threshold_input = QSpinBox()
        self.binary_threshold_input.setRange(0, 255)
        self.binary_threshold_input.setValue(self.binary_threshold)
        self.binary_threshold_input.setPrefix("Binary Threshold: ")
        self.binary_threshold_input.valueChanged.connect(self.update_binary_threshold)
        layout.addWidget(self.binary_threshold_input)

        # 在 binary_threshold_input 之後添加勾選框
        self.binary_inv_checkbox = QCheckBox("Binary Threshold Invert")
        self.binary_inv_checkbox.setChecked(self.binary_inv)
        self.binary_inv_checkbox.stateChanged.connect(self.update_binary_inv)
        layout.addWidget(self.binary_inv_checkbox)

        # ROI图片保存勾选框
        self.save_crops_checkbox = QCheckBox("保存ROI图片")
        self.save_crops_checkbox.setChecked(self.save_crops)
        self.save_crops_checkbox.stateChanged.connect(self.update_save_crops)
        layout.addWidget(self.save_crops_checkbox)

        # ROI外擴設定
        self.crop_expand_input = QSpinBox()
        self.crop_expand_input.setRange(0, 200)
        self.crop_expand_input.setValue(self.crop_expand_offset)
        self.crop_expand_input.setPrefix("ROI外擴: ")
        self.crop_expand_input.setSuffix(" px")
        self.crop_expand_input.valueChanged.connect(self.update_crop_expand_offset)
        layout.addWidget(self.crop_expand_input)
        
        # 外擴說明
        expand_tip = QLabel("💡 ROI外擴：保持中心位置不變，向外擴展指定像素")
        expand_tip.setStyleSheet("color: #666; font-size: 11px; font-style: italic;")
        layout.addWidget(expand_tip)

        # overlap
        self.overlap_input = QSpinBox()
        self.overlap_input.setRange(0, 9999)
        self.overlap_input.setValue(self.overlap)
        self.overlap_input.setPrefix("Overlap: ")
        self.overlap_input.valueChanged.connect(self.update_overlap)
        layout.addWidget(self.overlap_input)

        # 網格化去重複設定
        self.grid_dedup_checkbox = QCheckBox("啟用網格化去重複")
        self.grid_dedup_checkbox.setChecked(self.enable_grid_dedup)
        self.grid_dedup_checkbox.stateChanged.connect(self.update_enable_grid_dedup)
        layout.addWidget(self.grid_dedup_checkbox)

        self.grid_size_input = QSpinBox()
        self.grid_size_input.setRange(0, 1000)
        self.grid_size_input.setValue(self.grid_size)
        self.grid_size_input.setPrefix("網格大小: ")
        self.grid_size_input.setSuffix(" px")
        self.grid_size_input.valueChanged.connect(self.update_grid_size)
        layout.addWidget(self.grid_size_input)

        # 品質指標選擇
        from PyQt6.QtWidgets import QComboBox
        self.quality_metric_combo = QComboBox()
        self.quality_metric_combo.addItems(["Intensity x Area", "Mean_Intensity", "Area"])
        self.quality_metric_combo.setCurrentText(self.quality_metric)
        self.quality_metric_combo.currentTextChanged.connect(self.update_quality_metric)
        layout.addWidget(QLabel("品質指標:"))
        layout.addWidget(self.quality_metric_combo)
        
        # 容差設定
        self.position_tolerance_input = QSpinBox()
        self.position_tolerance_input.setRange(1, 1000)
        self.position_tolerance_input.setValue(self.position_tolerance)
        self.position_tolerance_input.setPrefix("位置容差: ")
        self.position_tolerance_input.setSuffix(" px")
        self.position_tolerance_input.valueChanged.connect(self.update_position_tolerance)
        layout.addWidget(self.position_tolerance_input)
        
        self.size_tolerance_input = QSpinBox()
        self.size_tolerance_input.setRange(1, 200)
        self.size_tolerance_input.setValue(self.size_tolerance)
        self.size_tolerance_input.setPrefix("尺寸容差: ")
        self.size_tolerance_input.setSuffix(" px")
        self.size_tolerance_input.valueChanged.connect(self.update_size_tolerance)
        layout.addWidget(self.size_tolerance_input)
        
        # 面積相似性閾值設定
        self.area_similarity_input = QSpinBox()
        self.area_similarity_input.setRange(1, 100)
        self.area_similarity_input.setValue(int(self.area_similarity_threshold * 100))
        self.area_similarity_input.setPrefix("面積相似性閾值: ")
        self.area_similarity_input.setSuffix(" %")
        self.area_similarity_input.valueChanged.connect(self.update_area_similarity_threshold)
        layout.addWidget(self.area_similarity_input)
        
        # 檢查選項設定
        checks_group = QLabel("檢查選項 (可選，影響效能)")
        checks_group.setStyleSheet("font-weight: bold; color: #333;")
        layout.addWidget(checks_group)
        
        self.position_check_checkbox = QCheckBox("位置檢查 (必須)")
        self.position_check_checkbox.setChecked(self.enable_position_check)
        self.position_check_checkbox.setEnabled(False)  # 位置檢查必須啟用
        self.position_check_checkbox.stateChanged.connect(self.update_enable_position_check)
        layout.addWidget(self.position_check_checkbox)
        
        self.area_similarity_check_checkbox = QCheckBox("面積相似性檢查 (推薦)")
        self.area_similarity_check_checkbox.setChecked(self.enable_area_similarity_check)
        self.area_similarity_check_checkbox.stateChanged.connect(self.update_enable_area_similarity_check)
        layout.addWidget(self.area_similarity_check_checkbox)
        
        self.size_check_checkbox = QCheckBox("尺寸檢查 (備用)")
        self.size_check_checkbox.setChecked(self.enable_size_check)
        self.size_check_checkbox.stateChanged.connect(self.update_enable_size_check)
        layout.addWidget(self.size_check_checkbox)
        
        # 效能提示
        performance_tip = QLabel("💡 大量ROI時建議只啟用位置檢查以提升效能")
        performance_tip.setStyleSheet("color: #666; font-size: 11px; font-style: italic;")
        layout.addWidget(performance_tip)
        
        # 初始化控制項啟用狀態
        self.grid_size_input.setEnabled(self.enable_grid_dedup)
        self.quality_metric_combo.setEnabled(self.enable_grid_dedup)
        self.position_tolerance_input.setEnabled(self.enable_grid_dedup)
        self.size_tolerance_input.setEnabled(self.enable_grid_dedup)
        self.area_similarity_input.setEnabled(self.enable_grid_dedup)
        self.position_check_checkbox.setEnabled(self.enable_grid_dedup)
        self.area_similarity_check_checkbox.setEnabled(self.enable_grid_dedup)
        self.size_check_checkbox.setEnabled(self.enable_grid_dedup)

        # 開始處理按鈕
        self.process_button = QPushButton("Start Processing")
        self.process_button.clicked.connect(self.start_processing)
        layout.addWidget(self.process_button)

        # 進度與結果表
        progress_layout = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_label = QLabel("進度: 0 / 0 | 時間: 0.00s")
        progress_layout.addWidget(self.progress_bar)
        progress_layout.addWidget(self.progress_label)
        layout.addLayout(progress_layout)

        # ROI 表格
        self.roi_table = QTableWidget()
        self.roi_table.setColumnCount(12)
        self.roi_table.setHorizontalHeaderLabels([
            "Filename", "ORI", "Tile_Row", "Tile_Col",
            "ROI_X", "ROI_Y", "Width", "Height",
            "Mean_Intensity", "Area", "Angle", "Label"
        ])
        layout.addWidget(self.roi_table)

        # 這裡增加一個 QTextEdit 來顯示 log 檔案內容
        self.log_viewer = QTextEdit()
        self.log_viewer.setReadOnly(True)
        self.log_viewer.setPlaceholderText("Log 檔案內容將顯示在此處。")
        layout.addWidget(self.log_viewer)

        self.setLayout(layout)
        self.setWindowTitle("Image Processor (No Stitch) with Log Display")
        self.setGeometry(100, 100, 800, 800)

    def select_input_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Input Folder")
        if folder:
            self.input_folder = folder
            self.input_label.setText(f"Input Folder: {folder}")

    def select_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self.output_folder = folder
            self.output_label.setText(f"Output Folder: {folder}")

    def start_processing(self):
        if not self.input_folder or not self.output_folder:
            QMessageBox.warning(self, "錯誤", "請先選擇輸入、輸出資料夾！")
            return

        self.progress_bar.setValue(0)
        self.progress_label.setText("進度: 0 / 0 | 時間: 0.00s")
        self.roi_table.setRowCount(0)
        self.roi_data = []
        self.log_viewer.clear()  # 清除舊紀錄

        self.worker = Worker(
            input_folder=self.input_folder,
            output_folder=self.output_folder,
            tile_offset_x=self.tile_offset_x,
            tile_offset_y=self.tile_offset_y,
            image_offset_x=self.image_offset_x,
            image_offset_y=self.image_offset_y,
            rows=self.rows,
            cols=self.cols,
            it_min_threshold=self.it_min_threshold,
            it_max_threshold=self.it_max_threshold,
            width_min=self.width_min,
            width_max=self.width_max,
            height_min=self.height_min,
            height_max=self.height_max,
            binary_threshold=self.binary_threshold,
            overlap=self.overlap,
            binary_inv=self.binary_inv,
            save_crops=self.save_crops,
            enable_grid_dedup=self.enable_grid_dedup,
            grid_size=self.grid_size,
            quality_metric=self.quality_metric,
            position_tolerance=self.position_tolerance,
            size_tolerance=self.size_tolerance,
            area_similarity_threshold=self.area_similarity_threshold,
            enable_position_check=self.enable_position_check,
            enable_area_similarity_check=self.enable_area_similarity_check,
            enable_size_check=self.enable_size_check,
            crop_expand_offset=self.crop_expand_offset
        )
        self.worker.progressChanged.connect(self.on_progress_changed)
        self.worker.roiDataReady.connect(self.on_roi_data_ready)
        self.worker.messageSignal.connect(self.on_worker_message)

        self.worker.start()

    def on_progress_changed(self, current_idx, total_files, elapsed):
        self.progress_bar.setMaximum(total_files)
        self.progress_bar.setValue(current_idx)
        self.progress_label.setText(f"進度: {current_idx} / {total_files} | 時間: {elapsed:.2f}s")

    def on_roi_data_ready(self, rois, total_roi_count, total_time):
        self.roi_data = rois
        
        # 優化：對於大量ROI，使用分批更新或限制顯示
        if total_roi_count > 10000:
            # 只顯示前10000個ROI，避免GUI凍結
            self.update_roi_table(limit=10000)
            QMessageBox.information(
                self,
                "完成",
                f"處理完成！共偵測到 {total_roi_count} 個 ROI。\n"
                f"完整資料已儲存至 CSV 檔案。\n耗時: {total_time:.2f} 秒"
            )
        else:
            self.update_roi_table()
            QMessageBox.information(
                self,
                "完成",
                f"處理完成！共偵測到 {total_roi_count} 個 ROI。\n耗時: {total_time:.2f} 秒"
            )

        # 這裡寫入 Log
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        filenames = [
            f for f in os.listdir(self.input_folder)
            if f.lower().endswith(('.jpg', '.png', '.tif'))
        ]
        total_images = len(filenames)

        log_path = os.path.join(self.output_folder, "processing_log.txt")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("===== Processing Log =====\n")
            f.write(f"Log Time: {now_str}\n")
            f.write(f"Input Folder: {self.input_folder}\n")
            f.write(f"Output Folder: {self.output_folder}\n")
            f.write(f"Rows x Cols: {self.rows} x {self.cols}\n")
            f.write(f"Tile Offset: X={self.tile_offset_x}, Y={self.tile_offset_y}\n")
            f.write(f"Image Offset: X={self.image_offset_x}, Y={self.image_offset_y}\n")
            f.write(f"ROI Thresholds: Min IT={self.it_min_threshold}, Max IT={self.it_max_threshold}\n")
            f.write(f"Width Range: ({self.width_min}~{self.width_max})px, Height Range: ({self.height_min}~{self.height_max})px\n")
            f.write(f"Area Range: ({self.width_min * self.height_min}~{self.width_max * self.height_max})\n")
            f.write(f"Binary Threshold: {self.binary_threshold}\n")
            f.write(f"Processed Images: {total_images}\n")
            f.write(f"Detected ROI: {total_roi_count} (with rotation angles)\n")
            f.write(f"Elapsed Time (s): {total_time:.2f}\n\n")

        # 讀取剛剛寫入的 log，顯示在 log_viewer
        self.show_log_content(log_path)

    def show_log_content(self, log_path):
        """讀取 log 檔案內容並顯示到 self.log_viewer"""
        if os.path.exists(log_path):
            try:
                with open(log_path, "r", encoding="utf-8") as f:
                    content = f.read()
                self.log_viewer.setPlainText(content)
            except Exception as e:
                self.log_viewer.setPlainText(f"無法讀取 Log 檔: {e}")
        else:
            self.log_viewer.setPlainText("尚未產生 log 檔案。")

    def on_worker_message(self, msg):
        print(msg)

    def update_roi_table(self, limit=None):
        """
        更新ROI表格
        
        Args:
            limit: 限制顯示的ROI數量，如果為None則顯示所有ROI
        """
        # 優化：對於大量ROI，限制顯示數量避免GUI凍結
        display_count = limit if limit is not None and limit < len(self.roi_data) else len(self.roi_data)
        
        # 暫時禁用表格更新以提高效能
        self.roi_table.setUpdatesEnabled(False)
        
        try:
            self.roi_table.setRowCount(display_count)
            
            # 批量更新表格（每1000行更新一次進度）
            batch_size = 1000
            for row_idx in range(display_count):
                roi = self.roi_data[row_idx]
                for col_idx, key in enumerate([
                    "Filename", "ORI", "Tile_Row", "Tile_Col",
                    "ROI_X", "ROI_Y", "Width", "Height",
                    "Mean_Intensity", "Area", "Angle", "Label"
                ]):
                    val = roi.get(key, "")
                    self.roi_table.setItem(row_idx, col_idx, QTableWidgetItem(str(val)))
                
                # 每處理一批更新一次GUI（避免完全凍結）
                if (row_idx + 1) % batch_size == 0:
                    self.roi_table.setUpdatesEnabled(True)
                    QApplication.processEvents()  # 處理GUI事件，保持響應
                    self.roi_table.setUpdatesEnabled(False)
            
            # 如果有限制，添加提示行
            if limit is not None and len(self.roi_data) > limit:
                self.roi_table.setRowCount(display_count + 1)
                info_item = QTableWidgetItem(f"（僅顯示前 {limit} 個 ROI，共 {len(self.roi_data)} 個）")
                info_item.setFlags(Qt.ItemFlag.NoItemFlags)  # 設為只讀
                self.roi_table.setItem(display_count, 0, info_item)
                # 合併單元格
                self.roi_table.setSpan(display_count, 0, 1, 12)
        finally:
            # 重新啟用表格更新
            self.roi_table.setUpdatesEnabled(True)

    # 更新 offset
    def update_tile_offset_x(self, v): self.tile_offset_x = v
    def update_tile_offset_y(self, v): self.tile_offset_y = v
    def update_image_offset_x(self, v): self.image_offset_x = v
    def update_image_offset_y(self, v): self.image_offset_y = v
    def update_rows(self, v): self.rows = v
    def update_cols(self, v): self.cols = v
    def update_it_min(self, v): self.it_min_threshold = v
    def update_it_max(self, v): self.it_max_threshold = v
    def update_width_min(self, v): self.width_min = v
    def update_width_max(self, v): self.width_max = v
    def update_height_min(self, v): self.height_min = v
    def update_height_max(self, v): self.height_max = v
    def update_binary_threshold(self, v): self.binary_threshold = v
    def update_overlap(self, v): self.overlap = v
    def update_binary_inv(self, state):
        self.binary_inv = bool(state)
    
    def update_save_crops(self, state):
        self.save_crops = bool(state)
    
    def update_crop_expand_offset(self, v):
        self.crop_expand_offset = v
        self.crop_expand_input.setToolTip(f"ROI外擴: {v}px (保持中心位置不變，向外擴展{v}像素)")
    
    def update_enable_grid_dedup(self, state):
        self.enable_grid_dedup = bool(state)
        # 當啟用網格化去重複時，啟用相關控制項
        self.grid_size_input.setEnabled(self.enable_grid_dedup)
        self.quality_metric_combo.setEnabled(self.enable_grid_dedup)
        self.position_tolerance_input.setEnabled(self.enable_grid_dedup)
        self.size_tolerance_input.setEnabled(self.enable_grid_dedup)
        self.area_similarity_input.setEnabled(self.enable_grid_dedup)
        self.position_check_checkbox.setEnabled(self.enable_grid_dedup)
        self.area_similarity_check_checkbox.setEnabled(self.enable_grid_dedup)
        self.size_check_checkbox.setEnabled(self.enable_grid_dedup)
    
    def update_grid_size(self, v):
        self.grid_size = v
        if v == 0:
            # 顯示提示：0表示自動計算
            self.grid_size_input.setToolTip("設為0將自動計算最佳網格大小")
        else:
            self.grid_size_input.setToolTip(f"網格大小: {v}px")
    
    def update_quality_metric(self, text):
        self.quality_metric = text
    
    def update_position_tolerance(self, v):
        self.position_tolerance = v
        self.position_tolerance_input.setToolTip(f"位置容差: {v}px (建議設定為實際誤差的1.2-1.5倍)")
    
    def update_size_tolerance(self, v):
        self.size_tolerance = v
        self.size_tolerance_input.setToolTip(f"尺寸容差: {v}px (建議設定為實際尺寸差異的1.5-2倍)")
    
    def update_area_similarity_threshold(self, v):
        self.area_similarity_threshold = v / 100.0  # 轉換為0-1範圍
        self.area_similarity_input.setToolTip(f"面積相似性閾值: {v}% (面積差異在此範圍內視為相似)")
    
    def update_enable_position_check(self, state):
        self.enable_position_check = bool(state)
        # 位置檢查必須啟用，不允許關閉
        if not self.enable_position_check:
            self.position_check_checkbox.setChecked(True)
            self.enable_position_check = True
    
    def update_enable_area_similarity_check(self, state):
        self.enable_area_similarity_check = bool(state)
        # 更新提示文字
        if self.enable_area_similarity_check:
            self.area_similarity_check_checkbox.setToolTip("啟用面積相似性檢查，可檢測被切到一半的元件")
        else:
            self.area_similarity_check_checkbox.setToolTip("停用面積相似性檢查，提升效能但可能遺漏被切元件")
    
    def update_enable_size_check(self, state):
        self.enable_size_check = bool(state)
        # 更新提示文字
        if self.enable_size_check:
            self.size_check_checkbox.setToolTip("啟用尺寸檢查，作為面積相似性檢查的備用方案")
        else:
            self.size_check_checkbox.setToolTip("停用尺寸檢查，提升效能但可能遺漏尺寸相似的元件")
    
    def get_all_parameters(self):
        """收集所有當前參數到字典中"""
        return {
            "tile_offset_x": self.tile_offset_x,
            "tile_offset_y": self.tile_offset_y,
            "image_offset_x": self.image_offset_x,
            "image_offset_y": self.image_offset_y,
            "rows": self.rows,
            "cols": self.cols,
            "it_min_threshold": self.it_min_threshold,
            "it_max_threshold": self.it_max_threshold,
            "width_min": self.width_min,
            "width_max": self.width_max,
            "height_min": self.height_min,
            "height_max": self.height_max,
            "binary_threshold": self.binary_threshold,
            "overlap": self.overlap,
            "binary_inv": self.binary_inv,
            "save_crops": self.save_crops,
            "crop_expand_offset": self.crop_expand_offset,
            "enable_grid_dedup": self.enable_grid_dedup,
            "grid_size": self.grid_size,
            "quality_metric": self.quality_metric,
            "position_tolerance": self.position_tolerance,
            "size_tolerance": self.size_tolerance,
            "area_similarity_threshold": self.area_similarity_threshold,
            "enable_position_check": self.enable_position_check,
            "enable_area_similarity_check": self.enable_area_similarity_check,
            "enable_size_check": self.enable_size_check
        }
    
    def set_all_parameters(self, params):
        """從字典中設定所有參數並更新UI"""
        # 更新實例變數
        self.tile_offset_x = params.get("tile_offset_x", 0)
        self.tile_offset_y = params.get("tile_offset_y", 0)
        self.image_offset_x = params.get("image_offset_x", 15000)
        self.image_offset_y = params.get("image_offset_y", 0)
        self.rows = params.get("rows", 1)
        self.cols = params.get("cols", 1)
        self.it_min_threshold = params.get("it_min_threshold", 100000)
        self.it_max_threshold = params.get("it_max_threshold", 100000000)
        self.width_min = params.get("width_min", 600)
        self.width_max = params.get("width_max", 800)
        self.height_min = params.get("height_min", 600)
        self.height_max = params.get("height_max", 800)
        self.binary_threshold = params.get("binary_threshold", 80)
        self.overlap = params.get("overlap", 0)
        self.binary_inv = params.get("binary_inv", True)
        self.save_crops = params.get("save_crops", True)
        self.crop_expand_offset = params.get("crop_expand_offset", 30)
        self.enable_grid_dedup = params.get("enable_grid_dedup", True)
        self.grid_size = params.get("grid_size", 15)
        self.quality_metric = params.get("quality_metric", "Intensity x Area")
        self.position_tolerance = params.get("position_tolerance", 15)
        self.size_tolerance = params.get("size_tolerance", 5)
        self.area_similarity_threshold = params.get("area_similarity_threshold", 0.3)
        self.enable_position_check = params.get("enable_position_check", True)
        self.enable_area_similarity_check = params.get("enable_area_similarity_check", False)
        self.enable_size_check = params.get("enable_size_check", False)
        
        # 更新UI控件
        self.input_label.setText(f"Input Folder: {self.input_folder if self.input_folder else 'Not Selected'}")
        self.output_label.setText(f"Output Folder: {self.output_folder if self.output_folder else 'Not Selected'}")
        self.tile_offset_x_input.setValue(self.tile_offset_x)
        self.tile_offset_y_input.setValue(self.tile_offset_y)
        self.image_offset_x_input.setValue(self.image_offset_x)
        self.image_offset_y_input.setValue(self.image_offset_y)
        self.rows_input.setValue(self.rows)
        self.cols_input.setValue(self.cols)
        self.it_min_input.setValue(self.it_min_threshold)
        self.it_max_input.setValue(self.it_max_threshold)
        self.width_min_input.setValue(self.width_min)
        self.width_max_input.setValue(self.width_max)
        self.height_min_input.setValue(self.height_min)
        self.height_max_input.setValue(self.height_max)
        self.binary_threshold_input.setValue(self.binary_threshold)
        self.overlap_input.setValue(self.overlap)
        self.binary_inv_checkbox.setChecked(self.binary_inv)
        self.save_crops_checkbox.setChecked(self.save_crops)
        self.crop_expand_input.setValue(self.crop_expand_offset)
        self.grid_dedup_checkbox.setChecked(self.enable_grid_dedup)
        self.grid_size_input.setValue(self.grid_size)
        self.quality_metric_combo.setCurrentText(self.quality_metric)
        self.position_tolerance_input.setValue(self.position_tolerance)
        self.size_tolerance_input.setValue(self.size_tolerance)
        self.area_similarity_input.setValue(int(self.area_similarity_threshold * 100))
        self.position_check_checkbox.setChecked(self.enable_position_check)
        self.area_similarity_check_checkbox.setChecked(self.enable_area_similarity_check)
        self.size_check_checkbox.setChecked(self.enable_size_check)
    
    def export_parameters_to_json(self):
        """匯出參數到JSON檔案"""
        try:
            # 生成預設檔名（帶時間戳記）
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            default_filename = f"parameters_{timestamp}.json"
            
            # 開啟儲存檔案對話框
            file_path, _ = QFileDialog.getSaveFileName(
                self,
                "匯出參數",
                default_filename,
                "JSON Files (*.json);;All Files (*)"
            )
            
            if file_path:
                # 收集所有參數
                params = self.get_all_parameters()
                
                # 寫入JSON檔案
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(params, f, indent=4, ensure_ascii=False)
                
                QMessageBox.information(
                    self,
                    "匯出成功",
                    f"參數已成功匯出到:\n{file_path}"
                )
        except Exception as e:
            QMessageBox.critical(
                self,
                "匯出失敗",
                f"匯出參數時發生錯誤:\n{str(e)}"
            )
    
    def import_parameters_from_json(self):
        """從JSON檔案匯入參數"""
        try:
            # 開啟選擇檔案對話框
            file_path, _ = QFileDialog.getOpenFileName(
                self,
                "匯入參數",
                "",
                "JSON Files (*.json);;All Files (*)"
            )
            
            if file_path:
                # 讀取JSON檔案
                with open(file_path, 'r', encoding='utf-8') as f:
                    params = json.load(f)
                
                # 設定所有參數
                self.set_all_parameters(params)
                
                QMessageBox.information(
                    self,
                    "匯入成功",
                    f"參數已成功從以下檔案匯入:\n{file_path}"
                )
        except json.JSONDecodeError as e:
            QMessageBox.critical(
                self,
                "匯入失敗",
                f"JSON檔案格式錯誤:\n{str(e)}"
            )
        except Exception as e:
            QMessageBox.critical(
                self,
                "匯入失敗",
                f"匯入參數時發生錯誤:\n{str(e)}"
            )


if __name__ == "__main__":
    app = QApplication(sys.argv)
    gui = ImageProcessorGUI()
    gui.show()
    sys.exit(app.exec())
