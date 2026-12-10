@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ============================================================
echo   Binance AI Quant — Windows 本地一键启动脚本
echo ============================================================
echo.

:: 1. 检测 Python 环境
set "PY_CMD="
where py >nul 2>&1 && (
    py -3 --version >nul 2>&1 && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    where python >nul 2>&1 && (
        python --version >nul 2>&1 && set "PY_CMD=python"
    )
)
if not defined PY_CMD (
    echo [错误] 未检测到 Python 3！
    echo 请先前往 https://www.python.org/downloads/ 下载安装 Python 3.12（安装时务必勾选 Add Python to PATH）。
    echo.
    pause
    exit /b 1
)
echo [1/4] 检测到 Python: %PY_CMD%

:: 2. 自动读取 Windows 系统代理（Clash / v2rayN 等），直连币安与 Gemini
if not defined HTTPS_PROXY (
    for /f "delims=" %%P in ('%PY_CMD% -c "import urllib.request; p=urllib.request.getproxies(); print(p.get('https') or p.get('http') or '')" 2^>nul') do set "SYS_PROXY=%%P"
    if defined SYS_PROXY (
        set "HTTP_PROXY=!SYS_PROXY!"
        set "HTTPS_PROXY=!SYS_PROXY!"
        echo [代理] 已自动接入系统代理: !HTTPS_PROXY!
    )
)

:: 3. 初始化独立虚拟环境与依赖（仅首次运行耗时约 30~60 秒）
if not exist ".venv\Scripts\python.exe" (
    echo [2/4] 首次运行，正在创建 Python 独立虚拟环境 .venv ...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败，请检查 Python 安装是否完整。
        pause
        exit /b 1
    )
)

if not exist ".venv\.deps_installed" (
    echo [3/4] 正在安装量化系统依赖包（优先使用清华国内镜像加速）...
    .venv\Scripts\python.exe -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple || .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple || .venv\Scripts\python.exe -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络连接后重试。
        pause
        exit /b 1
    )
    echo ok > .venv\.deps_installed
) else (
    echo [2/4] 虚拟环境与依赖已就绪，跳过安装。
)

if not exist ".env" (
    if exist ".env.example" copy /y ".env.example" ".env" >nul
)

echo.
echo [4/4] 正在启动 Binance AI Quant 本地服务 (端口 8080)...
echo       浏览器即将自动打开 http://127.0.0.1:8080
echo       [重要警告] 严禁本地电脑与腾讯云同时开启同一个币安实盘自动下单！
echo       关闭本窗口即可停止本地运行。
echo ============================================================
echo.

start "" cmd /c "timeout /t 3 /nobreak >nul && start http://127.0.0.1:8080"
.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8080

echo.
echo 服务已退出。
pause
