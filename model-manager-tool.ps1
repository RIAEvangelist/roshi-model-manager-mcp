<#
.SYNOPSIS
  Convenience wrapper for Roshi's Model Manager MCP CLI using the cached plugin venv.
.EXAMPLE
  .\model-manager-tool.ps1 doctor
  .\model-manager-tool.ps1 scan
  .\model-manager-tool.ps1 find-task decision
  .\model-manager-tool.ps1 status
  .\model-manager-tool.ps1 daemon start
#>
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$VenvPy = Join-Path $env:USERPROFILE ".cache\roshi-model-manager-mcp\venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    $VenvPy = (Get-Command python -ErrorAction Stop).Source
}
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$Root;$env:PYTHONPATH" } else { $Root }
& $VenvPy -m model_manager_mcp.cli @args
exit $LASTEXITCODE
