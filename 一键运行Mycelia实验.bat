@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [1/2] 正在 RTX 5060 GPU 上运行 Mycelia 双世界通识自生长实测...
python run_mycelia_experiments.py
if errorlevel 1 (
    echo 实验运行失败，请查看上方报错。
    pause
    exit /b 1
)
echo [2/2] 正在刷新 Mycelia 实验看板 dashboard.html ...
python build_dashboard.py
echo 完成！正在打开实验看板...
start "" "%~dp0dashboard.html"
pause
