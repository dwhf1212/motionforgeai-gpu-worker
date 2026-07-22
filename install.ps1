param(
  [Parameter(Mandatory=$true)][string]$ComfyUIPath,
  [Parameter(Mandatory=$true)][string]$ControlPlane,
  [string]$Python = 'python',
  [string]$ComfyUIPython = 'python'
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path $PSScriptRoot).Path
& $Python "$Root\worker.py" install --comfyui-dir $ComfyUIPath --control-plane $ControlPlane --comfyui-python $ComfyUIPython
exit $LASTEXITCODE
