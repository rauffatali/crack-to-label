$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repoRoot

function Write-Step([string]$message) {
    Write-Host "`n==> $message" -ForegroundColor Cyan
}

function Require-Command([string]$name, [string]$hint) {
    if (-not (Get-Command $name -ErrorAction SilentlyContinue)) {
        throw "$name was not found on PATH. $hint"
    }
}

Write-Host "MIIRAG / Crack-to-Label - Fresh Windows Setup" -ForegroundColor Green
Write-Host "Repository: $repoRoot"

Write-Step "Checking required system tools"
Require-Command git "Install Git for Windows, reopen PowerShell, then run this script again."
Require-Command node "Install the current Node.js LTS release, reopen PowerShell, then run this script again."
Require-Command npm "npm is normally installed with Node.js LTS."

Write-Step "Checking uv"
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    Write-Host "uv was not found. Installing it for the current Windows user..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    $candidateUvDirs = @(
        (Join-Path $env:USERPROFILE '.local\bin'),
        (Join-Path $env:USERPROFILE '.cargo\bin')
    )
    foreach ($dir in $candidateUvDirs) {
        if ((Test-Path $dir) -and ($env:Path -notlike "*$dir*")) {
            $env:Path = "$dir;$env:Path"
        }
    }
    $uv = Get-Command uv -ErrorAction SilentlyContinue
}
if (-not $uv) {
    throw "uv was installed but is still not visible in this PowerShell session. Close PowerShell, open it again, and rerun bootstrap-windows.ps1."
}
& $uv.Source --version

Write-Step "Creating the Python 3.12 environment and installing project dependencies"
& $uv.Source sync --python 3.12
if ($LASTEXITCODE -ne 0) {
    throw "uv sync failed. Review the error above before continuing."
}

$python = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw "The expected virtual-environment Python was not created at $python."
}

Write-Step "Installing web frontend dependencies"
$frontend = Join-Path $repoRoot 'gui\web\frontend'
Push-Location $frontend
try {
    npm ci
    if ($LASTEXITCODE -ne 0) {
        throw "npm ci failed."
    }
} finally {
    Pop-Location
}

Write-Step "Running installation smoke checks"
& $python -c "import sys; assert sys.version_info[:2] == (3, 12); import fastapi, uvicorn, torch, torchvision, cv2, PIL, ultralytics; print('Python environment OK:', sys.version.split()[0]); print('PyTorch:', torch.__version__)"
if ($LASTEXITCODE -ne 0) {
    throw "The Python smoke check failed."
}

Push-Location $frontend
try {
    npm run build
    if ($LASTEXITCODE -ne 0) {
        throw "Frontend build failed."
    }
} finally {
    Pop-Location
}

Write-Step "Running MIIRAG doctor"
& $python -m miirag doctor
if ($LASTEXITCODE -ne 0) {
    Write-Host "Doctor reports setup items that are expected before a dataset is loaded. Installation itself completed successfully." -ForegroundColor Yellow
}

Write-Host "`nSetup complete." -ForegroundColor Green
Write-Host "Start the application with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe -m miirag start"
Write-Host "or:" -ForegroundColor Green
Write-Host "  run.bat --web"
Write-Host "`nThe first browser page should be Setup. Load a dataset there before opening Trainer or MIIRAG Human Loop."
