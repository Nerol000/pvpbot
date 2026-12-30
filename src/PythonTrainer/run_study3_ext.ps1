<#
.SYNOPSIS
    Study 3 follow-up #1 (study3_ext_plan.md): Study 3 main seeds 30-89 re-run to 100,000 episodes,
    memory 100,000 and 5,000 x Evolved Champion / Mentor, 15 in parallel. The frozen run_study3.ps1 is not used.
.DESCRIPTION
    Same rules as run_study3.ps1: finished runs (a _final_eval.csv exists) are skipped, unfinished runs
    continue from their last checkpoint (_resume.pkl), so after a restart just run the script again.
    Order: seed by seed, cycling through the 4 groups.
.EXAMPLE
    ./run_study3_ext.ps1
#>
param(
    [int[]]  $Buffers  = @(100000, 5000),
    [int[]]  $Seeds    = 30..89,
    [int]    $Parallel = 15,
    [string] $Python   = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot
$train = Join-Path $PSScriptRoot 'train_study3.py'
$OutDir = 'runs\study3_ext\main'; $Episodes = 100000; $Snapshots = '10000,25000,50000,75000,100000'
$Roles = @('evolved_champion', 'mentor')
$logDir = Join-Path $OutDir 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$running = @(Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
    Where-Object { $_.CommandLine -like '*train_study3.py*' -and $_.CommandLine -like "*$($OutDir.Replace('\','*'))*" })
if ($running.Count -gt 0) {
    Write-Host "=== Follow-up #1: $($running.Count) runs already training - not starting a second launcher ===" -ForegroundColor Yellow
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

Write-Host "=== Follow-up #1: $($jobs.Count) runs to do, $Parallel at a time, out=$OutDir ===" -ForegroundColor Cyan
$started = Get-Date

$jobs | ForEach-Object -ThrottleLimit $Parallel -Parallel {
    $j = $_
    $log = Join-Path $using:logDir "$($j.Tag).log"
    $a = @($using:train) + $j.Args + @('--episodes', $using:Episodes, '--snapshots', $using:Snapshots,
                                       '--out-dir', $using:OutDir)
    & $using:Python -u @a *>> $log
    $status = if ($LASTEXITCODE -eq 0) { 'done' } else { "FAILED (exit $LASTEXITCODE)" }
    Write-Host "$(Get-Date -Format 'MM-dd HH:mm:ss')  $($j.Tag)  $status"
}

$elapsed = (Get-Date) - $started
Write-Host "=== Finished in $([math]::Round($elapsed.TotalHours, 2)) h ===" -ForegroundColor Green
