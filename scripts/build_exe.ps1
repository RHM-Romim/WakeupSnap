# Build a standalone Windows executable for WakeupSnap using PyInstaller.
# Usage: .\scripts\build_exe.ps1

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$EntryScript = Join-Path $ProjectRoot "src\wakeupsnap\__main__.py"
$IconPath = Join-Path $ProjectRoot "src\wakeupsnap\assets\wakeupsnap.ico"

if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found at $VenvPython. Run 'python -m venv .venv' and 'pip install -e .[dev]' first."
}

if (-not (Test-Path $IconPath)) {
    & $VenvPython (Join-Path $ProjectRoot "scripts\generate_icon.py")
}

Write-Host "Building WakeupSnap standalone Windows application..." -ForegroundColor Cyan

Push-Location $ProjectRoot
try {
    & $VenvPython -m PyInstaller `
        --noconfirm `
        --clean `
        --windowed `
        --name "WakeupSnap" `
        --icon $IconPath `
        --paths (Join-Path $ProjectRoot "src") `
        --collect-all "sounddevice" `
        --exclude-module "PySide6.QtWebEngineCore" `
        --exclude-module "PySide6.QtWebEngineWidgets" `
        --exclude-module "PySide6.QtPdf" `
        --exclude-module "PySide6.Qt3DCore" `
        --exclude-module "PySide6.QtQuick" `
        $EntryScript

    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

Write-Host "`nBuild complete! Executable: $(Join-Path $ProjectRoot 'dist\WakeupSnap\WakeupSnap.exe')" -ForegroundColor Green
