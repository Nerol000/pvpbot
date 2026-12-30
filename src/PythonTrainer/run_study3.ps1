<#
.SYNOPSIS
    Study 3 (memory test, study3_memory_plan.md): DQN-128 with a given replay memory size vs
    Evolved Champion / Mentor (main) or Randomizer (pilot), several runs in parallel.
.DESCRIPTION
    Runs train_study3.py; finished runs (a _final_eval.csv exists) are skipped and unfinished runs
    continue from their last checkpoint (_resume.pkl), so after a machine restart just run the
    script again. Main order: seed by seed, cycling through the memory x opponent groups.
.EXAMPLE
    ./run_study3.ps1 -Phase pilot
    ./run_study3.ps1 -Phase main            # memory sizes 100000, 5000, 2000 (plan section 2)
#>
param(
    [ValidateSet('pilot', 'main')]
    [string] $Phase       = 'main',
    [int[]]  $MainBuffers = @(100000, 5000, 2000),
    [int]    $Parallel    = 15,
    [string] $Python      = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot
$train = Join-Path $PSScriptRoot 'train_study3.py'

if ($Phase -eq 'pilot') {
    $OutDir = 'runs\study3\pilot'; $Episodes = 10000
    $Buffers = @(100000, 10000, 5000, 2000); $Roles = @('randomizer'); $Seeds = 900..902
} else {
    $OutDir = 'runs\study3\main'; $Episodes = 50000
    $Buffers = $MainBuffers; $Roles = @('evolved_champion', 'mentor'); $Seeds = 30..89
}
$logDir = Join-Path $OutDir 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

# Only one launcher per phase: if Study 3 runs for this folder are already training, do nothing.
$running = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
    Where-Object { $_.CommandLine -like '*train_study3.py*' -and $_.CommandLine -like "*$($OutDir.Replace('\','*'))*" })
if ($running.Count -gt 0) {
    Write-Host "=== Study 3 ${Phase}: $($running.Count) runs already training - not starting a second launcher ===" -ForegroundColor Yellow
    return
}

$jobs = @(
    foreach ($seed in $Seeds) { foreach ($b in $Buffers) { foreach ($r in $Roles) {
        $tag = "dqn128_b${b}_${r}_s${seed}_ep${Episodes}"
        if (-not (Test-Path (Join-Path $OutDir "${tag}_final_eval.csv"))) {
            [pscustomobject]@{ Tag = $tag; Args = @('--buffer', $b, '--role', $r, '--seed', $seed) }
        }
    } } }
)

Write-Host "=== Study 3 ${Phase}: $($jobs.Count) runs to do, $Parallel at a time, out=$OutDir ===" -ForegroundColor Cyan
$started = Get-Date

$jobs | ForEach-Object -ThrottleLimit $Parallel -Parallel {
    $j = $_
    $log = Join-Path $using:logDir "$($j.Tag).log"
    $a = @($using:train) + $j.Args + @('--episodes', $using:Episodes, '--out-dir', $using:OutDir)
    & $using:Python -u @a *>> $log
    $status = if ($LASTEXITCODE -eq 0) { 'done' } else { "FAILED (exit $LASTEXITCODE)" }
    Write-Host "$(Get-Date -Format 'MM-dd HH:mm:ss')  $($j.Tag)  $status"
}

$elapsed = (Get-Date) - $started
Write-Host "=== Finished in $([math]::Round($elapsed.TotalHours, 2)) h ===" -ForegroundColor Green
