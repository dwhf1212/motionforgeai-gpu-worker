param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path $PSScriptRoot).Path
& $Python "$Root\worker.py" stop
exit $LASTEXITCODE
