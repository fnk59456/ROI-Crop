#!/usr/bin/env python3
"""
CSV座標視覺化工具
讓使用者選擇CSV檔案，根據指定的XY欄位繪製散點圖
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QWidget, QPushButton, QFileDialog, QComboBox, 
                             QSpinBox, QLabel, QMessageBox, QGroupBox, QGridLayout,
                             QSlider, QCheckBox, QTextEdit, QSplitter)
from PyQt6.QtCore import Qt
import os

class CoordinatePlotter(QMainWindow):
    def __init__(self):
        super().__init__()
        self.df = None
        self.current_x_col = "ROI_X"
        self.current_y_col = "ROI_Y"
        self.point_size = 20
        self.show_labels = False
        
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle("CSV座標視覺化工具")
        self.setGeometry(100, 100, 1200, 800)
        
        # 創建中央widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 創建主布局
        main_layout = QHBoxLayout(central_widget)
        
        # 創建分割器
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)
        
        # 左側控制面板
        control_panel = self.create_control_panel()
        splitter.addWidget(control_panel)
        
        # 右側圖表區域
        self.create_plot_area()
        splitter.addWidget(self.plot_widget)
        
        # 設定分割器比例
        splitter.setSizes([300, 900])
        
    def create_control_panel(self):
        """創建控制面板"""
        control_widget = QWidget()
        layout = QVBoxLayout(control_widget)
        
        # 檔案選擇區域
        file_group = QGroupBox("檔案選擇")
        file_layout = QVBoxLayout(file_group)
        
        self.file_button = QPushButton("選擇CSV檔案")
        self.file_button.clicked.connect(self.load_csv)
        file_layout.addWidget(self.file_button)
        
        self.file_label = QLabel("未選擇檔案")
        self.file_label.setWordWrap(True)
        file_layout.addWidget(self.file_label)
        
        layout.addWidget(file_group)
        
        # 欄位選擇區域
        column_group = QGroupBox("欄位選擇")
        column_layout = QGridLayout(column_group)
        
        # X軸欄位
        column_layout.addWidget(QLabel("X軸欄位:"), 0, 0)
        self.x_column_combo = QComboBox()
        self.x_column_combo.currentTextChanged.connect(self.update_plot)
        column_layout.addWidget(self.x_column_combo, 0, 1)
        
        # Y軸欄位
        column_layout.addWidget(QLabel("Y軸欄位:"), 1, 0)
        self.y_column_combo = QComboBox()
        self.y_column_combo.currentTextChanged.connect(self.update_plot)
        column_layout.addWidget(self.y_column_combo, 1, 1)
        
        layout.addWidget(column_group)
        
        # 顯示設定區域
        display_group = QGroupBox("顯示設定")
        display_layout = QGridLayout(display_group)
        
        # 點大小
        display_layout.addWidget(QLabel("點大小:"), 0, 0)
        self.point_size_slider = QSlider(Qt.Orientation.Horizontal)
        self.point_size_slider.setRange(1, 100)
        self.point_size_slider.setValue(self.point_size)
        self.point_size_slider.valueChanged.connect(self.update_point_size)
        display_layout.addWidget(self.point_size_slider, 0, 1)
        
        self.point_size_label = QLabel(f"{self.point_size}")
        display_layout.addWidget(self.point_size_label, 0, 2)
        
        # 顯示標籤
        self.show_labels_checkbox = QCheckBox("顯示標籤")
        self.show_labels_checkbox.stateChanged.connect(self.toggle_labels)
        display_layout.addWidget(self.show_labels_checkbox, 1, 0, 1, 2)
        
        # 顏色選擇
        display_layout.addWidget(QLabel("顏色:"), 2, 0)
        self.color_combo = QComboBox()
        self.color_combo.addItems(["藍色", "紅色", "綠色", "紫色", "橙色", "隨機"])
        self.color_combo.currentTextChanged.connect(self.update_plot)
        display_layout.addWidget(self.color_combo, 2, 1)
        
        layout.addWidget(display_group)
        
        # 統計資訊區域
        stats_group = QGroupBox("統計資訊")
        stats_layout = QVBoxLayout(stats_group)
        
        self.stats_text = QTextEdit()
        self.stats_text.setMaximumHeight(150)
        self.stats_text.setReadOnly(True)
        stats_layout.addWidget(self.stats_text)
        
        layout.addWidget(stats_group)
        
        # 操作按鈕
        button_layout = QHBoxLayout()
        
        self.refresh_button = QPushButton("重新整理")
        self.refresh_button.clicked.connect(self.update_plot)
        self.refresh_button.setEnabled(False)
        button_layout.addWidget(self.refresh_button)
        
        self.export_button = QPushButton("匯出圖片")
        self.export_button.clicked.connect(self.export_plot)
        self.export_button.setEnabled(False)
        button_layout.addWidget(self.export_button)
        
        layout.addLayout(button_layout)
        
        # 添加彈性空間
        layout.addStretch()
        
        return control_widget
        
    def create_plot_area(self):
        """創建圖表區域"""
        self.plot_widget = QWidget()
        plot_layout = QVBoxLayout(self.plot_widget)
        
        # 創建matplotlib圖表
        self.figure = Figure(figsize=(10, 8))
        self.canvas = FigureCanvas(self.figure)
        plot_layout.addWidget(self.canvas)
        
        # 初始化空圖表
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title("CSV座標視覺化")
        self.ax.set_xlabel("X座標")
        self.ax.set_ylabel("Y座標")
        self.ax.grid(True, alpha=0.3)
        
    def load_csv(self):
        """載入CSV檔案"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "選擇CSV檔案", "", "CSV檔案 (*.csv);;所有檔案 (*)"
        )
        
        if file_path:
            try:
                # 讀取CSV檔案
                self.df = pd.read_csv(file_path)
                
                # 更新檔案標籤
                filename = os.path.basename(file_path)
                self.file_label.setText(f"已載入: {filename}")
                
                # 更新欄位選擇下拉選單
                self.update_column_combos()
                
                # 啟用控制項
                self.refresh_button.setEnabled(True)
                self.export_button.setEnabled(True)
                
                # 顯示統計資訊
                self.update_stats()
                
                # 自動繪製圖表
                self.update_plot()
                
                QMessageBox.information(self, "成功", f"成功載入CSV檔案！\n共 {len(self.df)} 筆資料")
                
            except Exception as e:
                QMessageBox.critical(self, "錯誤", f"載入CSV檔案失敗：\n{str(e)}")
                
    def update_column_combos(self):
        """更新欄位選擇下拉選單"""
        if self.df is not None:
            columns = list(self.df.columns)
            
            # 清空並重新填充
            self.x_column_combo.clear()
            self.y_column_combo.clear()
            
            self.x_column_combo.addItems(columns)
            self.y_column_combo.addItems(columns)
            
            # 設定預設值
            if "ROI_X" in columns:
                self.x_column_combo.setCurrentText("ROI_X")
            if "ROI_Y" in columns:
                self.y_column_combo.setCurrentText("ROI_Y")
                
    def update_point_size(self, value):
        """更新點大小"""
        self.point_size = value
        self.point_size_label.setText(str(value))
        if self.df is not None:
            self.update_plot()
            
    def toggle_labels(self, state):
        """切換標籤顯示"""
        self.show_labels = bool(state)
        if self.df is not None:
            self.update_plot()
            
    def update_stats(self):
        """更新統計資訊"""
        if self.df is None:
            return
            
        stats_text = f"資料筆數: {len(self.df)}\n"
        stats_text += f"欄位數量: {len(self.df.columns)}\n"
        
        if self.current_x_col in self.df.columns and self.current_y_col in self.df.columns:
            x_data = pd.to_numeric(self.df[self.current_x_col], errors='coerce')
            y_data = pd.to_numeric(self.df[self.current_y_col], errors='coerce')
            
            # 移除無效值
            valid_mask = ~(x_data.isna() | y_data.isna())
            x_valid = x_data[valid_mask]
            y_valid = y_data[valid_mask]
            
            if len(x_valid) > 0:
                stats_text += f"\nX座標範圍: {x_valid.min():.1f} ~ {x_valid.max():.1f}\n"
                stats_text += f"Y座標範圍: {y_valid.min():.1f} ~ {y_valid.max():.1f}\n"
                stats_text += f"有效資料點: {len(x_valid)}\n"
                
                # 計算重複點
                coords = list(zip(x_valid, y_valid))
                unique_coords = set(coords)
                duplicate_count = len(coords) - len(unique_coords)
                stats_text += f"重複點數量: {duplicate_count}\n"
                
        self.stats_text.setText(stats_text)
        
    def update_plot(self):
        """更新圖表"""
        if self.df is None:
            return
            
        # 獲取當前選擇的欄位
        self.current_x_col = self.x_column_combo.currentText()
        self.current_y_col = self.y_column_combo.currentText()
        
        if not self.current_x_col or not self.current_y_col:
            return
            
        try:
            # 清空圖表
            self.ax.clear()
            
            # 獲取座標數據
            x_data = pd.to_numeric(self.df[self.current_x_col], errors='coerce')
            y_data = pd.to_numeric(self.df[self.current_y_col], errors='coerce')
            
            # 移除無效值
            valid_mask = ~(x_data.isna() | y_data.isna())
            x_valid = x_data[valid_mask]
            y_valid = y_data[valid_mask]
            
            if len(x_valid) == 0:
                self.ax.text(0.5, 0.5, "無有效數據", ha='center', va='center', transform=self.ax.transAxes)
                self.canvas.draw()
                return
                
            # 選擇顏色
            color_map = {
                "藍色": "blue",
                "紅色": "red", 
                "綠色": "green",
                "紫色": "purple",
                "橙色": "orange",
                "隨機": None
            }
            color = color_map.get(self.color_combo.currentText(), "blue")
            
            # 繪製散點圖
            if color == "隨機":
                scatter = self.ax.scatter(x_valid, y_valid, s=self.point_size, alpha=0.6, c=np.random.rand(len(x_valid)))
            else:
                scatter = self.ax.scatter(x_valid, y_valid, s=self.point_size, alpha=0.6, c=color)
            
            # 設定標題和標籤
            self.ax.set_title(f"座標分佈圖 ({len(x_valid)} 個點)")
            self.ax.set_xlabel(f"{self.current_x_col}")
            self.ax.set_ylabel(f"{self.current_y_col}")
            self.ax.grid(True, alpha=0.3)
            
            # 顯示標籤（如果啟用）
            if self.show_labels and len(x_valid) <= 100:  # 只對少量數據顯示標籤
                for i, (x, y) in enumerate(zip(x_valid, y_valid)):
                    self.ax.annotate(str(i), (x, y), xytext=(5, 5), textcoords='offset points', fontsize=8)
            
            # 設定等比例縮放
            self.ax.set_aspect('equal', adjustable='box')
            
            # 顛倒Y軸，讓(0,0)在左上角
            self.ax.invert_yaxis()
            
            # 更新統計資訊
            self.update_stats()
            
            # 重新繪製
            self.canvas.draw()
            
        except Exception as e:
            QMessageBox.critical(self, "錯誤", f"繪製圖表失敗：\n{str(e)}")
            
    def export_plot(self):
        """匯出圖表"""
        if self.df is None:
            return
            
        file_path, _ = QFileDialog.getSaveFileName(
            self, "匯出圖片", "coordinate_plot.png", 
            "PNG檔案 (*.png);;PDF檔案 (*.pdf);;SVG檔案 (*.svg)"
        )
        
        if file_path:
            try:
                self.figure.savefig(file_path, dpi=300, bbox_inches='tight')
                QMessageBox.information(self, "成功", f"圖片已匯出至：\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "錯誤", f"匯出失敗：\n{str(e)}")

def main():
    app = QApplication(sys.argv)
    window = CoordinatePlotter()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
