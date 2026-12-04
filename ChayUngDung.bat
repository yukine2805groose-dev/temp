@echo off
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" app.py
    exit /b 0
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" app.py
    if errorlevel 1 pause
    exit /b 0
)

set "PREVIEW_RUNTIME=%~dp0..\.ui-preview-runtime"
if exist "%PREVIEW_RUNTIME%\pythonw.exe" (
    if not exist "%PREVIEW_RUNTIME%\profile" mkdir "%PREVIEW_RUNTIME%\profile"
    set "USERPROFILE=%PREVIEW_RUNTIME%\profile"
    start "" "%PREVIEW_RUNTIME%\pythonw.exe" "%~dp0app.py"
    exit /b 0
)

echo Khong tim thay Python runtime. Hay dung ban cai dat day du hoac tao .venv theo README.md.
pause
exit /b 1
