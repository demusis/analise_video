# Video Forensics Viewer - Build Script for Windows x64
# Run this script from the project root directory

param(
    [switch]$SkipVenv,
    [switch]$CleanBuild
)

$ErrorActionPreference = "Stop"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "Video Forensics Viewer - Build Script" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check Python
Write-Host "Checking Python installation..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    Write-Host "Found: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "ERROR: Python not found. Please install Python 3.10+ and add to PATH." -ForegroundColor Red
    exit 1
}

# Clean build if requested
if ($CleanBuild) {
    Write-Host ""
    Write-Host "Cleaning previous build..." -ForegroundColor Yellow
    if (Test-Path "build") { Remove-Item -Recurse -Force "build" }
    if (Test-Path "dist") { Remove-Item -Recurse -Force "dist" }
    if (Test-Path ".venv") { Remove-Item -Recurse -Force ".venv" }
    Write-Host "Clean complete." -ForegroundColor Green
}

# Create virtual environment
if (-not $SkipVenv) {
    Write-Host ""
    Write-Host "Creating virtual environment..." -ForegroundColor Yellow
    
    if (-not (Test-Path ".venv")) {
        python -m venv .venv
        Write-Host "Virtual environment created." -ForegroundColor Green
    } else {
        Write-Host "Virtual environment already exists." -ForegroundColor Green
    }
    
    # Activate virtual environment
    Write-Host "Activating virtual environment..." -ForegroundColor Yellow
    & ".\.venv\Scripts\Activate.ps1"
    
    # Install dependencies
    Write-Host ""
    Write-Host "Installing dependencies..." -ForegroundColor Yellow
    pip install --upgrade pip
    pip install -r requirements.txt
    Write-Host "Dependencies installed." -ForegroundColor Green
} else {
    Write-Host "Skipping virtual environment setup (using system Python)." -ForegroundColor Yellow
}

# Check for FFmpeg binaries
Write-Host ""
Write-Host "Checking for FFmpeg binaries..." -ForegroundColor Yellow
$ffmpegPath = "app\resources\bin\ffmpeg.exe"
$ffprobePath = "app\resources\bin\ffprobe.exe"

$ffmpegMissing = -not (Test-Path $ffmpegPath)
$ffprobeMissing = -not (Test-Path $ffprobePath)

if ($ffmpegMissing -or $ffprobeMissing) {
    Write-Host ""
    Write-Host "WARNING: FFmpeg binaries not found!" -ForegroundColor Yellow
    if ($ffmpegMissing) { Write-Host "  Missing: $ffmpegPath" -ForegroundColor Yellow }
    if ($ffprobeMissing) { Write-Host "  Missing: $ffprobePath" -ForegroundColor Yellow }
    Write-Host ""
    Write-Host "The executable will work but export functionality will be disabled." -ForegroundColor Yellow
    Write-Host "Download FFmpeg from: https://ffmpeg.org/download.html" -ForegroundColor Cyan
    Write-Host "Recommended: https://www.gyan.dev/ffmpeg/builds/ (essentials build)" -ForegroundColor Cyan
    Write-Host ""
    
    $continue = Read-Host "Continue build without FFmpeg? (y/n)"
    if ($continue -ne "y") {
        Write-Host "Build cancelled." -ForegroundColor Red
        exit 1
    }
} else {
    Write-Host "FFmpeg binaries found." -ForegroundColor Green
}

# Run PyInstaller
Write-Host ""
Write-Host "Building executable with PyInstaller..." -ForegroundColor Yellow
Write-Host "This may take several minutes..." -ForegroundColor Gray

pyinstaller video_forensics.spec --clean --noconfirm

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "ERROR: PyInstaller build failed!" -ForegroundColor Red
    exit 1
}

# Check output
$exePath = "dist\VideoForensicsViewer.exe"
if (Test-Path $exePath) {
    $exeSize = (Get-Item $exePath).Length / 1MB
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "BUILD SUCCESSFUL!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "Executable: $exePath" -ForegroundColor Cyan
    Write-Host "Size: $([math]::Round($exeSize, 2)) MB" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "To run the application:" -ForegroundColor Yellow
    Write-Host "  .\dist\VideoForensicsViewer.exe" -ForegroundColor White
} else {
    Write-Host ""
    Write-Host "ERROR: Executable not found at expected location!" -ForegroundColor Red
    exit 1
}
