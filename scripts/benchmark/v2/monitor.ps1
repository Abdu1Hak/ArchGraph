# Append a progress line to update.md every N minutes while a benchmark v2 run is going.
#   .\scripts\benchmark\v2\monitor.ps1 -Tag r1 -Total 585 -StartNumber 6
param(
    [string]$Tag = "r1",
    [int]$Total = 585,
    [int]$StartNumber = 6,
    [int]$EveryMinutes = 20,
    [int]$GoalMinutes = 30,
    [int]$MaxHours = 6
)
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$t0 = Get-Date
$n = $StartNumber
while (((Get-Date) - $t0).TotalHours -lt $MaxHours) {
    Start-Sleep -Seconds ($EveryMinutes * 60)
    $done = 0
    $perSystem = @{}
    Get-ChildItem "data/benchmark/v2/logs/${Tag}_k*.log" | ForEach-Object {
        Get-Content $_.FullName | Where-Object { $_ -match '^\s+(S\d_\w+)\s+\[\d+/\d+\]' } | ForEach-Object {
            $done++
            $s = $Matches[1]
            $perSystem[$s] = 1 + [int]$perSystem[$s]
        }
    }
    $elapsed = [int]((Get-Date) - $t0).TotalMinutes
    $errs = (Get-ChildItem "data/benchmark/v2/logs/${Tag}_k*.err" | ForEach-Object { Get-Content $_.FullName -ErrorAction SilentlyContinue | Where-Object { $_ -match 'Error|exhausted|Traceback' } } | Measure-Object).Count
    $detail = ($perSystem.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Key) $($_.Value)" }) -join ", "
    $line = "Update #$n ($(Get-Date -Format 'HH:mm')): run $Tag $done of $Total queries done ($detail). Stage 7 at $elapsed of ~$GoalMinutes min target. Error lines: $errs."
    Add-Content "update.md" $line
    $n++
    if ($done -ge $Total) { Add-Content "update.md" "Run $Tag complete."; break }
}
