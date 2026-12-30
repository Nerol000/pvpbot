<#
.SYNOPSIS
    Study 2 sweep: learners x roles x seeds, several runs in parallel (train_study2.py).

.DESCRIPTION
    Learners: 'qtable', 'dqn<N>' or 'ppo<N>' (N = hidden units, e.g. dqn128, ppo128; add 'c' for
    the coarse 48-box input, e.g. dqn128c).
    'fixed_champion' runs for every learner. For DQN/PPO learners it is exploratory and queued after
    all their other runs (all seeds), so it never delays the confirmatory runs.
    Order: all Q-table runs first, then each DQN/PPO learner in the order given (all its seeds, seed by
    seed), so the first learner listed finishes before the next one starts. Finished runs
    (_final_eval.csv exists) are skipped, so the sweep can be stopped and restarted.
    Logs go to -OutDir\logs.

.EXAMPLE
    ./run_study2.ps1 -Learners qtable,dqn128,dqn128c -Parallel 12
    ./run_study2.ps1 -Learners qtable -Roles pacer -Seeds 900,901,902 -Episodes 10000 -PacerVariant A -OutDir runs\study2\pacer\A
#>

param(
    [string[]] $Learners     = @('qtable', 'dqn128'),
    [string[]] $Roles        = @('fixed_champion', 'evolved_champion', 'surpriser', 'mentor', 'pacer', 'randomizer'),
    [int[]]    $Seeds        = 0..29,
    [int]      $Episodes     = 50000,
    [int]      $Parallel     = 12,
    [string]   $OutDir       = 'runs\study2\main',
    [ValidateSet('A', 'B')]
    [string]   $PacerVariant = 'B',
    [double]   $PacerPenalty = 1.0,
    [string[]] $ExtraArgs    = @(),
    [string]   $Python       = 'python'
)

$ErrorActionPreference = 'Stop'
Set-Location -Path $PSScriptRoot
$train = Join-Path $PSScriptRoot 'train_study2.py'
$logDir = Join-Path $OutDir 'logs'
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

function Get-LearnerArgs([string] $l) {
    if ($l -eq 'qtable') { return @('--learner', 'qtable') }
    if ($l -match '^dqn(\d+)$') { return @('--learner', 'dqn', '--hidden', $Matches[1]) }
    if ($l -match '^dqn(\d+)c$') { return @('--learner', 'dqn', '--hidden', $Matches[1], '--input', 'coarse') }
    if ($l -match '^ppo(\d+)$') { return @('--learner', 'ppo', '--hidden', $Matches[1]) }
    if ($l -match '^ppo(\d+)c$') { return @('--learner', 'ppo', '--hidden', $Matches[1], '--input', 'coarse') }
    throw "Unknown learner '$l' (use qtable, dqn<N>[c] or ppo<N>[c])"
}

function New-Job([string] $l, [string] $role, [int] $seed) {
    $tag = "${l}_${role}_s${seed}_ep${Episodes}"
    if (Test-Path (Join-Path $OutDir "${tag}_final_eval.csv")) { return }
    [pscustomobject]@{ Tag = $tag; Args = @(Get-LearnerArgs $l) + @('--role', $role, '--seed', $seed) }
}

$qLearners = @($Learners | Where-Object { $_ -eq 'qtable' })
$nLearners = @($Learners | Where-Object { $_ -ne 'qtable' })
$nRoles = @($Roles | Where-Object { $_ -ne 'fixed_champion' })
$nLast = @($Roles | Where-Object { $_ -eq 'fixed_champion' })
$jobs = @(
    foreach ($seed in $Seeds) { foreach ($l in $qLearners) { foreach ($r in $Roles) { New-Job $l $r $seed } } }
    foreach ($l in $nLearners) {
        foreach ($seed in $Seeds) { foreach ($r in $nRoles) { New-Job $l $r $seed } }
        foreach ($seed in $Seeds) { foreach ($r in $nLast) { New-Job $l $r $seed } }
    }
)

Write-Host "=== Study 2: $($jobs.Count) runs to do, $Parallel at a time, out=$OutDir, pacer=$PacerVariant ===" -ForegroundColor Cyan
$started = Get-Date

$jobs | ForEach-Object -ThrottleLimit $Parallel -Parallel {
    $j = $_
    $log = Join-Path $using:logDir "$($j.Tag).log"
    $a = @($using:train) + $j.Args + @('--episodes', $using:Episodes, '--out-dir', $using:OutDir,
        '--pacer-variant', $using:PacerVariant, '--pacer-penalty', $using:PacerPenalty) + $using:ExtraArgs
    & $using:Python -u @a *> $log
    $status = if ($LASTEXITCODE -eq 0) { 'done' } else { "FAILED (exit $LASTEXITCODE)" }
    Write-Host "$(Get-Date -Format 'MM-dd HH:mm:ss')  $($j.Tag)  $status"
}

$elapsed = (Get-Date) - $started
Write-Host "=== Finished in $([math]::Round($elapsed.TotalHours, 2)) h ===" -ForegroundColor Green
