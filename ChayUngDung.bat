@echo off
cd /d "%~dp0"

REM [DA SUA] Uu tien moi truong Python cua du an neu da duoc cai dat.
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" app.py
    exit /b 0
)

REM [DA SUA] Dung Python portable trong workspace de xem giao dien tren may nay.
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
