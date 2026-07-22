param([string]$Python = 'python', [switch]$ComfyUIOnly)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path $PSScriptRoot).Path
$ArgsList = @("$Root\worker.py", 'start')
if ($ComfyUIOnly) { $ArgsList += '--comfyui-only' }
& $Python @ArgsList
exit $LASTEXITCODE
