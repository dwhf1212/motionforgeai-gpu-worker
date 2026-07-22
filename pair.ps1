param([string]$Code = '', [string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path $PSScriptRoot).Path
if ($Code) {
  & $Python "$Root\worker.py" pair $Code
} else {
  & $Python "$Root\worker.py" pair
}
exit $LASTEXITCODE
