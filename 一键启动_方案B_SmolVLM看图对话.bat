@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [方案 B] 正在启动 Mycelia-VLM (SmolVLM-500M 多模态 3 柱看图大脑) 现场对话...
python chat_mycelia_vlm.py
pause
