# PowerShell 7. No existing result directory is reused by a new numerical run.
[CmdletBinding()]
param(
    [ValidateSet('all','gate','study','report','verify','sample')][string] $Action = 'all',
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,48}$')][string] $RunId = ('r_' + (Get-Date -Format 'yyyyMMdd_HHmmss')),
    [string] $Python = 'python'
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$Python = (Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
foreach ($folder in '.work\temp','.work\cache','.work\mpl') {
    New-Item -ItemType Directory -Path (Join-Path $root $folder) -Force | Out-Null
}
$vars=@{
    TMP="$root\.work\temp"; TEMP="$root\.work\temp"; PYTHONDONTWRITEBYTECODE='1'; PYTHONUTF8='1'
    PYTHONOPTIMIZE='0'; PYTHONPATH=$root; PYTHONPYCACHEPREFIX="$root\.work\pycache"
    PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'; MPLCONFIGDIR="$root\.work\mpl"; XDG_CACHE_HOME="$root\.work\cache"
    OMP_NUM_THREADS='1'; OPENBLAS_NUM_THREADS='1'; MKL_NUM_THREADS='1'; NUMEXPR_NUM_THREADS='1'
}
$prior=@{}
Push-Location -LiteralPath $root
try {
    foreach ($k in $vars.Keys) {
        $prior[$k]=[Environment]::GetEnvironmentVariable($k,'Process')
        [Environment]::SetEnvironmentVariable($k,$vars[$k],'Process')
    }
    $path = Join-Path $root "runs\$RunId"
    Write-Host "Phase 1   $Action   $path"
    if ($Action -in 'gate','study','all') {
        & $Python -B -u -m experiments.pipeline $Action $RunId
        if ($LASTEXITCODE) { throw "Gate or numerical run failed. Inspect $path\log." }
    }
    if ($Action -in 'report','all') {
        & $Python -B -u -m src.reporting.publish $path
        if ($LASTEXITCODE) { throw 'Presentation stage failed.' }
    }
    if ($Action -in 'verify','all') {
        & $Python -B -u scripts/verify.py $path
        if ($LASTEXITCODE) { throw 'Verification failed.' }
    }
    if ($Action -eq 'sample') {
        & $Python -B -u scripts/example.py $path
        if ($LASTEXITCODE) { throw 'Schema example failed.' }
    }
} finally {
    foreach ($k in $prior.Keys) { [Environment]::SetEnvironmentVariable($k,$prior[$k],'Process') }
    Pop-Location
}
