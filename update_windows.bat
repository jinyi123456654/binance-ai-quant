@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   Binance AI Quant — Windows 本地一键同步最新代码
echo ============================================================
git pull origin main
if exist ".venv\Scripts\python.exe" (
    .venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple || .venv\Scripts\python.exe -m pip install -r requirements.txt
)
echo.
echo 同步完成！双击 start_windows.bat 即可启动最新版本。
pause
