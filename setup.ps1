<#
.SYNOPSIS
  Zero-friction setup helper for Roshi's Model Manager MCP Antigravity Plugin, CLI & Supervisor Daemon (Windows).
.PARAMETER InstallPlugin
  Copy this plugin into ~/.gemini/config/plugins/roshi-model-manager-mcp for Antigravity auto-discovery.
.PARAMETER StartDaemon
  Start the always-on local Supervisor Daemon (https://roshi.models.local) after setup.
.PARAMETER InstallAutostart
  Register a per-user Windows Scheduled Task so the Supervisor Daemon starts automatically at login.
.PARAMETER ScanSystem
  Run an initial system scan to index already installed Ollama, HuggingFace, ComfyUI, LM Studio, and Roshi models.
.PARAMETER SkipDefaultRunners
  Skip automatic provisioning of core local runners (llama.cpp and onnxruntime).
#>
param(
    [switch]$InstallPlugin,
    [switch]$StartDaemon,
    [switch]$InstallAutostart,
    [switch]$ScanSystem,
    [switch]$SkipDefaultRunners
)

$ErrorActionPreference = "Stop"
$RepoRoot = $PSScriptRoot

Write-Host "==> Checking Python..." -ForegroundColor Cyan
$py = Get-Command python -ErrorAction Stop
Write-Host "    Found: $($py.Source)"

if ($InstallPlugin) {
    $Target = Join-Path $env:USERPROFILE ".gemini\config\plugins\roshi-model-manager-mcp"
    Write-Host "==> Installing Roshi's Model Manager MCP plugin to $Target ..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $Target | Out-Null
    $Items = @(
        "plugin.json",
        "mcp_config.json",
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "bootstrap_mcp.py",
        "run_mcp.py",
        "setup.ps1",
        "setup.sh",
        "model-manager-tool.ps1",
        "assets",
        "rules",
        "skills",
        "model_manager_mcp"
    )
    foreach ($item in $Items) {
        $src = Join-Path $RepoRoot $item
        $dst = Join-Path $Target $item
        if (Test-Path $src) {
            if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
            Copy-Item -Recurse -Force $src $dst
        }
    }
    Get-ChildItem -Path $Target -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "    Plugin installed!" -ForegroundColor Green
}

Write-Host "==> Pre-warming lightweight Python environment (mcp, psutil, httpx)..." -ForegroundColor Cyan
$VenvDir = Join-Path $env:USERPROFILE ".cache\roshi-model-manager-mcp\venv"
if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    python -m venv $VenvDir
}
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
& $VenvPy -m pip install --quiet --upgrade pip
& $VenvPy -m pip install --quiet "mcp>=2.0.0" "psutil>=5.9.0" "httpx>=0.27.0"
"ok" | Set-Content -Path (Join-Path $VenvDir ".deps_ready_v1") -Encoding ASCII
Write-Host "    Core Python environment ready at $VenvDir" -ForegroundColor Green

$env:PYTHONPATH = $RepoRoot

if (-not $SkipDefaultRunners) {
    Write-Host "==> Ensuring core local runners (llama.cpp + onnxruntime) are installed..." -ForegroundColor Cyan
    & $VenvPy -m model_manager_mcp.cli install-default-runners --execute
}

if ($ScanSystem) {
    Write-Host "==> Scanning system for existing models & runners..." -ForegroundColor Cyan
    & $VenvPy -m model_manager_mcp.cli scan
}

if ($StartDaemon) {
    Write-Host "==> Starting Model Manager Supervisor Daemon (https://roshi.models.local)..." -ForegroundColor Cyan
    & $VenvPy -m model_manager_mcp.cli daemon start
}

if ($InstallAutostart) {
    Write-Host "==> Registering OS login auto-start for Supervisor Daemon..." -ForegroundColor Cyan
    & $VenvPy -m model_manager_mcp.cli daemon install-autostart
}

Write-Host ""
Write-Host "All set! Next steps:" -ForegroundColor Green
Write-Host "  - System doctor:   .\model-manager-tool.ps1 doctor"
Write-Host "  - Scan models:     .\model-manager-tool.ps1 scan"
Write-Host "  - Find for task:   .\model-manager-tool.ps1 find-task decision"
Write-Host "  - Live status:     .\model-manager-tool.ps1 status"
Write-Host "  - Start daemon:    .\model-manager-tool.ps1 daemon start"
