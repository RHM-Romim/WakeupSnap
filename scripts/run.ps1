# Launch WakeupSnap using the local virtual environment.
# Usage: .\scripts\run.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\pythonw.exe"

if (-not (Test-Path $VenvPython)) {
    $VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
}
if (-not (Test-Path $VenvPython)) {
    throw "Virtual environment not found. Create it with: python -m venv .venv; .\.venv\Scripts\pip install -e .[dev]"
}

Start-Process -FilePath $VenvPython -ArgumentList "-m", "wakeupsnap" -WorkingDirectory $ProjectRoot
