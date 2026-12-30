<#
.SYNOPSIS
    DQN capacity sweep: hidden sizes x opponent arms x seeds, several runs in parallel.

.DESCRIPTION
    Same settings as the paper DQN runs (runs\study1\dqn_e250): --match-tabular, eval every 250 episodes
    with 50 games, 50,000 episodes. Only --hidden and the output folder differ. Files are named
    dqn_mt_h<N>_<arm>_s<seed>_ep<episodes>_* in -OutDir; console output goes to -OutDir\logs.
    Finished runs (metrics CSV has its last row) are skipped, so the sweep can be restarted.
    Runs are ordered seed by seed, so partial results always cover every size x arm.

.EXAMPLE
    ./run_capacity_sweep.ps1 -Parallel 12
    ./run_capacity_sweep.ps1 -Hidden 8 -Arms champion -Seeds 0 -Episodes 1000 -OutDir $env:TEMP\cap_test
#>

param(
    [int[]]    $Hidden    = @(8, 16, 32),
    [string[]] $Arms      = @('champion', 'teacher', 'improve'),
    [int[]]    $Seeds     = 0..14,
    [int]      $Episodes  = 50000,
    [int]      $Parallel  = 12,
    [string]   $OutDir    = 'runs\study1\dqn_capacity',
    [string]   $Python    = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot
$train = Join-Path $PSScriptRoot 'train_dqn.py'
$logDir = Join-Path $OutDir 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$jobs = foreach ($seed in $Seeds) { foreach ($h in $Hidden) { foreach ($arm in $Arms) {
    $tag = "dqn_mt_h${h}_${arm}_s${seed}_ep${Episodes}"
    $metrics = Join-Path $OutDir "${tag}_metrics.csv"
    if ((Test-Path $metrics) -and ((Get-Content $metrics -Tail 1) -like "$Episodes,*")) { continue }
    [pscustomobject]@{ Hidden = $h; Arm = $arm; Seed = $seed; Tag = $tag }
} } }

Write-Host "=== Capacity sweep: $($jobs.Count) runs to do, $Parallel at a time, out=$OutDir ===" -ForegroundColor Cyan
$started = Get-Date

$jobs | ForEach-Object -ThrottleLimit $Parallel -Parallel {
    $j = $_
    $log = Join-Path $using:logDir "$($j.Tag).log"
    & $using:Python -u $using:train --opponent $j.Arm --seed $j.Seed --episodes $using:Episodes `
        --eval-every 250 --eval-episodes 50 --match-tabular --hidden $j.Hidden `
        --out-dir $using:OutDir *> $log
    $status = if ($LASTEXITCODE -eq 0) { 'done' } else { "FAILED (exit $LASTEXITCODE)" }
    Write-Host "$(Get-Date -Format HH:mm:ss)  $($j.Tag)  $status"
}

$elapsed = (Get-Date) - $started
Write-Host "=== Finished in $([math]::Round($elapsed.TotalHours, 2)) h ===" -ForegroundColor Green
