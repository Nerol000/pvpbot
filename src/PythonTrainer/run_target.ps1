<#
.SYNOPSIS
    Follow-up #2 (target_plan.md): DQN-128 (memory 100,000) with target-network refresh every 1,000 steps
    (normal) or every step, vs Evolved Champion / Mentor (main) or Randomizer (pilot). Machine B only.
.DESCRIPTION
    Runs train_target.py (a wrapper around the unchanged train_study3.py). Finished runs (_final_eval.csv)
    are skipped and unfinished runs continue from their checkpoint, so after a restart just run it again.
    Output: runs\target\<phase>\ts<N>\ (one folder per refresh interval, because the run tags are the same).
.EXAMPLE
    ./run_target.ps1 -Phase pilot
    ./run_target.ps1 -Phase main -MainSync 1000,1
#>
param(
    [ValidateSet('pilot', 'main')]
    [string] $Phase    = 'pilot',
    [int[]]  $MainSync = @(1000, 1),
    [int[]]  $Seeds    = 90..149,
    [int]    $Parallel = 15,
    [string] $Python   = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot
$train = Join-Path $PSScriptRoot 'train_target.py'

if ($Phase -eq 'pilot') {
    $Root = 'runs\target\pilot'; $Episodes = 10000
    $Syncs = @(1000, 100, 10, 1); $Roles = @('randomizer'); $RunSeeds = 900..902
} else {
    $Root = 'runs\target\main'; $Episodes = 50000
    $Syncs = $MainSync; $Roles = @('evolved_champion', 'mentor'); $RunSeeds = $Seeds
}

$running = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
    Where-Object { $_.CommandLine -like '*train_target.py*' -and $_.CommandLine -like "*$($Root.Replace('\','*'))*" })
if ($running.Count -gt 0) {
    Write-Host "=== Follow-up #2 ${Phase}: $($running.Count) runs already training - not starting a second launcher ===" -ForegroundColor Yellow
    return
}

$jobs = @(
    foreach ($seed in $RunSeeds) { foreach ($t in $Syncs) { foreach ($r in $Roles) {
        $out = Join-Path $Root "ts$t"
        $tag = "dqn128_b100000_${r}_s${seed}_ep${Episodes}"
        if (-not (Test-Path (Join-Path $out "${tag}_final_eval.csv"))) {
            New-Item -ItemType Directory -Force -Path (Join-Path $out 'logs') | Out-Null
            [pscustomobject]@{ Tag = "ts${t}_$tag"; Out = $out
                               Args = @('--target-sync', $t, '--buffer', 100000, '--role', $r, '--seed', $seed) }
        }
    } } }
)

Write-Host "=== Follow-up #2 ${Phase}: $($jobs.Count) runs to do, $Parallel at a time, out=$Root ===" -ForegroundColor Cyan
$started = Get-Date

$jobs | ForEach-Object -ThrottleLimit $Parallel -Parallel {
    $j = $_
    $log = Join-Path $j.Out "logs\$($j.Tag).log"
    $a = @($using:train) + $j.Args + @('--episodes', $using:Episodes, '--out-dir', $j.Out)
    & $using:Python -u @a *>> $log
    $status = if ($LASTEXITCODE -eq 0) { 'done' } else { "FAILED (exit $LASTEXITCODE)" }
    Write-Host "$(Get-Date -Format 'MM-dd HH:mm:ss')  $($j.Tag)  $status"
}

$elapsed = (Get-Date) - $started
Write-Host "=== Finished in $([math]::Round($elapsed.TotalHours, 2)) h ===" -ForegroundColor Green
