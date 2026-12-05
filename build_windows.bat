@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Chua tim thay .venv. Hay tao moi truong va cai requirements-build.txt truoc.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m PyInstaller --noconfirm --clean --windowed --onedir ^
    --name TimSach ^
    --add-data "assets;assets" ^
    --collect-all PySide6 ^
    --collect-all paddleocr ^
    --collect-all paddle ^
    --collect-all torch ^
    --collect-all keybert ^
    --collect-all sentence_transformers ^
    --collect-all pymupdf ^
    app.py
if errorlevel 1 (
    echo Dong goi that bai. Kiem tra loi PyInstaller phia tren.
    pause
    exit /b 1
)

set "ISCC="
where ISCC.exe >nul 2>nul && set "ISCC=ISCC.exe"
if not defined ISCC if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"

if not defined ISCC (
    echo Da tao dist\TimSach\TimSach.exe.
    echo Cai Inno Setup 6 va chay lai script nay de tao Setup.exe.
    pause
    exit /b 0
)

"%ISCC%" installer.iss
if errorlevel 1 pause
