"""
工作流配方管理工具
用於管理和執行多專案分析流程的配方
"""
import json
import os
from datetime import datetime
from pathlib import Path

class RecipeManager:
    """配方管理器"""
    
    def __init__(self, recipe_path=None):
        self.recipe_path = recipe_path
        self.recipe = None
        if recipe_path and os.path.exists(recipe_path):
            self.load_recipe(recipe_path)
    
    def load_recipe(self, recipe_path):
        """載入配方"""
        with open(recipe_path, 'r', encoding='utf-8') as f:
            self.recipe = json.load(f)
        self.recipe_path = recipe_path
        print(f"✓ 已載入配方: {self.recipe.get('workflow_name', 'Unknown')}")
        return self.recipe
    
    def save_recipe(self, recipe_path=None):
        """儲存配方"""
        if recipe_path is None:
            recipe_path = self.recipe_path
        
        with open(recipe_path, 'w', encoding='utf-8') as f:
            json.dump(self.recipe, f, indent=2, ensure_ascii=False)
        print(f"✓ 已儲存配方: {recipe_path}")
    
    def extract_project_params(self, project_name):
        """提取特定專案的參數"""
        if not self.recipe:
            raise ValueError("尚未載入配方")
        
        if project_name not in self.recipe.get('projects', {}):
            raise ValueError(f"配方中找不到專案: {project_name}")
        
        return self.recipe['projects'][project_name]['parameters']
    
    def export_project_recipe(self, project_name, output_path):
        """匯出單一專案的配方JSON"""
        params = self.extract_project_params(project_name)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(params, f, indent=4, ensure_ascii=False)
        
        print(f"✓ 已匯出 {project_name} 配方到: {output_path}")
        return output_path
    
    def update_project_params(self, project_name, params):
        """更新專案參數"""
        if not self.recipe:
            raise ValueError("尚未載入配方")
        
        if project_name not in self.recipe.get('projects', {}):
            raise ValueError(f"配方中找不到專案: {project_name}")
        
        self.recipe['projects'][project_name]['parameters'].update(params)
        print(f"✓ 已更新 {project_name} 參數")
    
    def validate_recipe(self):
        """驗證配方完整性"""
        if not self.recipe:
            return False, "尚未載入配方"
        
        required_fields = ['workflow_name', 'version', 'projects']
        for field in required_fields:
            if field not in self.recipe:
                return False, f"缺少必要欄位: {field}"
        
        # 檢查各專案配置
        for project_name, project_config in self.recipe.get('projects', {}).items():
            if 'parameters' not in project_config:
                return False, f"專案 {project_name} 缺少 parameters"
        
        return True, "配方驗證通過"
    
    def get_workflow_info(self):
        """取得工作流資訊"""
        if not self.recipe:
            return None
        
        info = {
            'name': self.recipe.get('workflow_name', 'Unknown'),
            'version': self.recipe.get('version', 'Unknown'),
            'description': self.recipe.get('description', ''),
            'projects': list(self.recipe.get('projects', {}).keys()),
            'enabled_projects': [
                name for name, config in self.recipe.get('projects', {}).items()
                if config.get('enabled', True)
            ]
        }
        return info
    
    def print_workflow_summary(self):
        """列印工作流摘要"""
        info = self.get_workflow_info()
        if not info:
            print("尚未載入配方")
            return
        
        print("\n" + "="*60)
        print(f"工作流: {info['name']}")
        print(f"版本: {info['version']}")
        print(f"描述: {info['description']}")
        print("-"*60)
        print("專案列表:")
        for i, project in enumerate(info['enabled_projects'], 1):
            status = "✓" if project in info['enabled_projects'] else "✗"
            print(f"  {i}. [{status}] {project}")
        print("="*60 + "\n")


class WorkflowExecutor:
    """工作流執行器（簡化版）"""
    
    def __init__(self, recipe_manager):
        self.recipe_manager = recipe_manager
        self.recipe = recipe_manager.recipe
    
    def prepare_directories(self):
        """準備輸出目錄"""
        base_path = self.recipe.get('workflow_settings', {}).get('output_base_path', './output')
        
        # 創建時間戳記資料夾
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(base_path, f"workflow_{timestamp}")
        
        # 為每個專案創建子目錄
        for project_name in self.recipe.get('projects', {}).keys():
            project_dir = os.path.join(output_dir, project_name)
            os.makedirs(project_dir, exist_ok=True)
        
        print(f"✓ 已創建輸出目錄: {output_dir}")
        return output_dir
    
    def export_all_project_recipes(self, output_dir):
        """匯出所有專案的配方"""
        recipes_dir = os.path.join(output_dir, "recipes")
        os.makedirs(recipes_dir, exist_ok=True)
        
        for project_name in self.recipe.get('projects', {}).keys():
            recipe_path = os.path.join(recipes_dir, f"{project_name}_params.json")
            self.recipe_manager.export_project_recipe(project_name, recipe_path)
        
        print(f"✓ 已匯出所有專案配方到: {recipes_dir}")
        return recipes_dir
    
    def run_workflow_manual(self):
        """手動執行工作流（生成指引）"""
        print("\n" + "="*60)
        print("手動執行工作流指引")
        print("="*60)
        
        output_dir = self.prepare_directories()
        recipes_dir = self.export_all_project_recipes(output_dir)
        
        print("\n請按照以下步驟執行：\n")
        
        stages = self.recipe.get('data_flow', {}).get('stages', [])
        for stage in stages:
            stage_num = stage.get('stage')
            project = stage.get('project')
            
            print(f"階段 {stage_num}: {project}")
            print(f"  1. 開啟 {project} 應用程式")
            print(f"  2. 點擊「Import Parameters」按鈕")
            print(f"  3. 選擇配方: {recipes_dir}/{project}_params.json")
            print(f"  4. 設定輸入/輸出路徑")
            print(f"  5. 執行處理")
            print(f"  輸入: {stage.get('input')}")
            print(f"  輸出: {stage.get('output')}")
            print()
        
        print("="*60)


# 使用範例
if __name__ == "__main__":
    print("工作流配方管理工具\n")
    
    # 載入配方
    recipe_path = "workflow_recipe_template.json"
    
    if not os.path.exists(recipe_path):
        print(f"找不到配方檔案: {recipe_path}")
        print("請先創建配方檔案")
    else:
        # 創建配方管理器
        manager = RecipeManager(recipe_path)
        
        # 驗證配方
        valid, message = manager.validate_recipe()
        print(f"配方驗證: {message}\n")
        
        if valid:
            # 顯示工作流摘要
            manager.print_workflow_summary()
            
            # 創建執行器
            executor = WorkflowExecutor(manager)
            
            # 生成手動執行指引
            executor.run_workflow_manual()
            
            print("\n提示:")
            print("  - 各專案的配方已匯出到 recipes/ 目錄")
            print("  - 可在各GUI程式中使用「Import Parameters」載入")
            print("  - 建議按照階段順序執行")
