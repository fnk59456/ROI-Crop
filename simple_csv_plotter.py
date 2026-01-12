#!/usr/bin/env python3
"""
簡化版CSV座標視覺化工具
使用tkinter作為GUI，減少依賴
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.widgets import Cursor
import numpy as np
import os

class SimpleCSVPlotter:
    def __init__(self, root):
        self.root = root
        self.root.title("CSV Visualization Tool")
        self.root.geometry("1000x700")
        
        self.df = None
        self.current_x_col = "ROI_X"
        self.current_y_col = "ROI_Y"
        self.point_size = 20
        self.scatter_data = None  # 儲存散點圖數據
        self.annotation = None    # 儲存註解物件
        
        self.setup_ui()
        
    def setup_ui(self):
        """設置用戶界面"""
        # 創建主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左側控制面板
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        
        # 檔案選擇區域
        file_group = ttk.LabelFrame(control_frame, text="檔案選擇")
        file_group.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(file_group, text="選擇CSV檔案", command=self.load_csv).pack(pady=5)
        
        self.file_label = ttk.Label(file_group, text="未選擇檔案", wraplength=200)
        self.file_label.pack(pady=5)
        
        # 欄位選擇區域
        column_group = ttk.LabelFrame(control_frame, text="欄位選擇")
        column_group.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(column_group, text="X軸欄位:").pack(anchor=tk.W)
        self.x_column_combo = ttk.Combobox(column_group, state="readonly")
        self.x_column_combo.pack(fill=tk.X, pady=2)
        self.x_column_combo.bind("<<ComboboxSelected>>", self.update_plot)
        
        ttk.Label(column_group, text="Y軸欄位:").pack(anchor=tk.W, pady=(10, 0))
        self.y_column_combo = ttk.Combobox(column_group, state="readonly")
        self.y_column_combo.pack(fill=tk.X, pady=2)
        self.y_column_combo.bind("<<ComboboxSelected>>", self.update_plot)
        
        # 顯示設定區域
        display_group = ttk.LabelFrame(control_frame, text="顯示設定")
        display_group.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Label(display_group, text="點大小:").pack(anchor=tk.W)
        self.point_size_var = tk.IntVar(value=self.point_size)
        self.point_size_scale = ttk.Scale(display_group, from_=1, to=100, 
                                        variable=self.point_size_var, 
                                        orient=tk.HORIZONTAL,
                                        command=self.update_point_size)
        self.point_size_scale.pack(fill=tk.X, pady=2)
        
        self.point_size_label = ttk.Label(display_group, text=f"{self.point_size}")
        self.point_size_label.pack()
        
        # 顏色選擇
        ttk.Label(display_group, text="顏色:").pack(anchor=tk.W, pady=(10, 0))
        self.color_var = tk.StringVar(value="藍色")
        color_combo = ttk.Combobox(display_group, textvariable=self.color_var, 
                                 values=["藍色", "紅色", "綠色", "紫色", "橙色"], 
                                 state="readonly")
        color_combo.pack(fill=tk.X, pady=2)
        color_combo.bind("<<ComboboxSelected>>", self.update_plot)
        
        # 顯示標籤
        self.show_labels_var = tk.BooleanVar()
        ttk.Checkbutton(display_group, text="顯示標籤", 
                       variable=self.show_labels_var,
                       command=self.update_plot).pack(anchor=tk.W, pady=(10, 0))
        
        # 統計資訊區域
        stats_group = ttk.LabelFrame(control_frame, text="統計資訊")
        stats_group.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        self.stats_text = tk.Text(stats_group, height=8, width=25)
        stats_scrollbar = ttk.Scrollbar(stats_group, orient=tk.VERTICAL, command=self.stats_text.yview)
        self.stats_text.configure(yscrollcommand=stats_scrollbar.set)
        
        self.stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        stats_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 操作按鈕
        button_frame = ttk.Frame(control_frame)
        button_frame.pack(fill=tk.X)
        
        ttk.Button(button_frame, text="重新整理", command=self.update_plot).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(button_frame, text="匯出圖片", command=self.export_plot).pack(side=tk.LEFT)
        
        # 右側圖表區域
        self.create_plot_area(main_frame)
        
    def create_plot_area(self, parent):
        """創建圖表區域"""
        plot_frame = ttk.Frame(parent)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 創建matplotlib圖表
        self.fig, self.ax = plt.subplots(figsize=(8, 6))
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # 初始化空圖表
        self.ax.set_title("CSV Visualization")
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.grid(True, alpha=0.3)
        
        # 設定游標懸停事件
        self.canvas.mpl_connect("motion_notify_event", self.on_hover)
        
    def load_csv(self):
        """載入CSV檔案"""
        file_path = filedialog.askopenfilename(
            title="選擇CSV檔案",
            filetypes=[("CSV檔案", "*.csv"), ("所有檔案", "*.*")]
        )
        
        if file_path:
            try:
                # 讀取CSV檔案
                self.df = pd.read_csv(file_path)
                
                # 更新檔案標籤
                filename = os.path.basename(file_path)
                self.file_label.config(text=f"已載入: {filename}")
                
                # 更新欄位選擇下拉選單
                self.update_column_combos()
                
                # 顯示統計資訊
                self.update_stats()
                
                # 自動繪製圖表
                self.update_plot()
                
                messagebox.showinfo("成功", f"成功載入CSV檔案！\n共 {len(self.df)} 筆資料")
                
            except Exception as e:
                messagebox.showerror("錯誤", f"載入CSV檔案失敗：\n{str(e)}")
                
    def update_column_combos(self):
        """更新欄位選擇下拉選單"""
        if self.df is not None:
            columns = list(self.df.columns)
            
            # 清空並重新填充
            self.x_column_combo['values'] = columns
            self.y_column_combo['values'] = columns
            
            # 設定預設值
            if "ROI_X" in columns:
                self.x_column_combo.set("ROI_X")
            if "ROI_Y" in columns:
                self.y_column_combo.set("ROI_Y")
                
    def update_point_size(self, value):
        """更新點大小"""
        self.point_size = int(float(value))
        self.point_size_label.config(text=str(self.point_size))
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
                
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(1.0, stats_text)
        
    def update_plot(self, event=None):
        """更新圖表"""
        if self.df is None:
            return
            
        # 獲取當前選擇的欄位
        self.current_x_col = self.x_column_combo.get()
        self.current_y_col = self.y_column_combo.get()
        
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
                "橙色": "orange"
            }
            color = color_map.get(self.color_var.get(), "blue")
            
            # 繪製散點圖
            scatter = self.ax.scatter(x_valid, y_valid, s=self.point_size, alpha=0.6, c=color)
            
            # 儲存散點圖數據供懸停使用
            self.scatter_data = {
                'x': x_valid.values,
                'y': y_valid.values,
                'scatter': scatter
            }
            
            # 設定標題和標籤
            self.ax.set_title(f"Scatter ({len(x_valid)} points)")
            self.ax.set_xlabel(f"{self.current_x_col}")
            self.ax.set_ylabel(f"{self.current_y_col}")
            self.ax.grid(True, alpha=0.3)
            
            # 顯示標籤（如果啟用）
            if self.show_labels_var.get() and len(x_valid) <= 100:  # 只對少量數據顯示標籤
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
            messagebox.showerror("錯誤", f"繪製圖表失敗：\n{str(e)}")
    
    def on_hover(self, event):
        """處理游標懸停事件"""
        if self.scatter_data is None or event.inaxes != self.ax:
            return
        
        # 清除之前的註解
        if self.annotation:
            self.annotation.set_visible(False)
            self.annotation = None
        
        # 獲取游標位置
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            # 恢復原始點大小
            if hasattr(self.scatter_data['scatter'], 'set_sizes'):
                self.scatter_data['scatter'].set_sizes([self.point_size] * len(self.scatter_data['x']))
            self.canvas.draw()
            return
        
        # 計算距離最近的點
        distances = np.sqrt((self.scatter_data['x'] - x)**2 + (self.scatter_data['y'] - y)**2)
        min_idx = np.argmin(distances)
        min_distance = distances[min_idx]
        
        # 計算閾值（基於數據範圍的百分比）
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        x_range = xlim[1] - xlim[0]
        y_range = ylim[1] - ylim[0]
        
        # 使用較大的閾值，讓檢測更容易觸發
        threshold = max(x_range, y_range) * 0.05  # 5%的圖表範圍
        
        # 調試信息（可以在控制台看到）
        print(f"游標位置: ({x:.1f}, {y:.1f}), 最近點距離: {min_distance:.1f}, 閾值: {threshold:.1f}")
        
        if min_distance < threshold:
            closest_x = self.scatter_data['x'][min_idx]
            closest_y = self.scatter_data['y'][min_idx]
            
            print(f"顯示座標: ({closest_x:.1f}, {closest_y:.1f})")
            
            # 創建註解
            self.annotation = self.ax.annotate(
                f'({closest_x:.1f}, {closest_y:.1f})',
                xy=(closest_x, closest_y),
                xytext=(10, 10),
                textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                fontsize=9,
                fontweight='bold'
            )
            self.annotation.set_visible(True)
            
            # 高亮最近的點
            self.scatter_data['scatter'].set_sizes([self.point_size * 1.5 if i == min_idx else self.point_size 
                                                  for i in range(len(self.scatter_data['x']))])
        else:
            # 恢復原始點大小
            if hasattr(self.scatter_data['scatter'], 'set_sizes'):
                self.scatter_data['scatter'].set_sizes([self.point_size] * len(self.scatter_data['x']))
        
        # 重新繪製
        self.canvas.draw()
            
    def export_plot(self):
        """匯出圖表"""
        if self.df is None:
            return
            
        file_path = filedialog.asksaveasfilename(
            title="匯出圖片",
            defaultextension=".png",
            filetypes=[("PNG檔案", "*.png"), ("PDF檔案", "*.pdf"), ("SVG檔案", "*.svg")]
        )
        
        if file_path:
            try:
                self.fig.savefig(file_path, dpi=300, bbox_inches='tight')
                messagebox.showinfo("成功", f"圖片已匯出至：\n{file_path}")
            except Exception as e:
                messagebox.showerror("錯誤", f"匯出失敗：\n{str(e)}")

def main():
    root = tk.Tk()
    app = SimpleCSVPlotter(root)
    root.mainloop()

if __name__ == "__main__":
    main()
