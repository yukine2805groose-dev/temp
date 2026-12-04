$ErrorActionPreference = "Stop"

$ProjectDir = $PSScriptRoot
$VenvPython = Join-Path $ProjectDir ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    $PythonCommand = Get-Command py -ErrorAction SilentlyContinue
    if ($PythonCommand) {
        & py -3.10 -m venv (Join-Path $ProjectDir ".venv")
    } else {
        $PythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $PythonCommand) {
            throw "Can not find Python. Install Python 3.10 64-bit, then run this script again."
        }
        & python -m venv (Join-Path $ProjectDir ".venv")
    }
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
}

$Version = & $VenvPython -c "import struct,sys; print(str(sys.version_info.major)+'.'+str(sys.version_info.minor)+' '+str(struct.calcsize('P')*8))"
if ($LASTEXITCODE -ne 0 -or $Version -ne "3.10 64") {
    throw "The build requires Python 3.10 64-bit. Found: $Version"
}
$PythonHome = (& $VenvPython -c "import sys; print(sys.base_prefix)").Trim()
if ($LASTEXITCODE -ne 0 -or -not (Test-Path (Join-Path $PythonHome "python.exe"))) {
    throw "Could not locate the base Python installation at $PythonHome"
}

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "Could not upgrade pip." }
& $VenvPython -m pip install -r (Join-Path $ProjectDir "requirements.txt") `
    pyinstaller==6.11.1 pyinstaller-hooks-contrib==2024.10
if ($LASTEXITCODE -ne 0) { throw "Could not install the application/build dependencies." }

& $VenvPython -m pip uninstall -y opencv-python opencv-contrib-python
if ($LASTEXITCODE -ne 0) { throw "Could not remove conflicting OpenCV packages." }
& $VenvPython -m pip install --force-reinstall --no-deps "opencv-python-headless>=4.8,<5"
if ($LASTEXITCODE -ne 0) { throw "Could not install headless OpenCV." }

Push-Location $ProjectDir
try {
    $BuildHome = Join-Path $ProjectDir ".build-home"
    New-Item -ItemType Directory -Force -Path `
        $BuildHome, `
        (Join-Path $BuildHome "AppData\Local"), `
        (Join-Path $BuildHome "AppData\Roaming"), `
        (Join-Path $BuildHome ".cache"), `
        (Join-Path $BuildHome ".matplotlib") | Out-Null
    $env:USERPROFILE = $BuildHome
    $env:APPDATA = Join-Path $BuildHome "AppData\Roaming"
    $env:LOCALAPPDATA = Join-Path $BuildHome "AppData\Local"
    $env:MPLCONFIGDIR = Join-Path $BuildHome ".matplotlib"
    & $VenvPython -m PyInstaller --noconfirm --clean TimSachTuAnhBia.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }

    $OutputDir = Join-Path $ProjectDir "dist\TimSachTuAnhBia"
    $RuntimeDir = Join-Path $OutputDir "runtime"
    New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
    Copy-Item -Path (Join-Path $PythonHome "*") -Destination $RuntimeDir -Recurse -Force
    $RuntimePackages = Join-Path $RuntimeDir "Lib\site-packages"
    New-Item -ItemType Directory -Force -Path $RuntimePackages | Out-Null
    Copy-Item -Path (Join-Path $ProjectDir ".venv\Lib\site-packages\*") `
        -Destination $RuntimePackages -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $ProjectDir "app.py") -Destination $OutputDir -Force
    Copy-Item -LiteralPath (Join-Path $ProjectDir "manguon.py") -Destination $OutputDir -Force
} finally {
    Pop-Location
}

Write-Host "Build complete: $ProjectDir\dist\TimSachTuAnhBia\TimSachTuAnhBia.exe"
