@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [方案 A] 正在启动 Mycelia-LLM (Qwen2.5-1.5B 中文 3 柱自生长大脑) 现场对话...
python chat_mycelia_llm.py
pause
