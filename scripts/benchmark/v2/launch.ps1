# Launch benchmark v2 shards in parallel, one process per API key.
#   .\scripts\benchmark\v2\launch.ps1 -Tag r1              # repetition 1, all buckets
#   .\scripts\benchmark\v2\launch.ps1 -Tag r2 -Bucket A    # repetition 2, multi-hop only
# Re-running the same command resumes from the saved checkpoints.
param(
    [string]$Tag = "r1",
    [string]$Bucket = "",
    [int]$Shards = 5,
    [int[]]$Only = @()            # relaunch only these shard indices (e.g. after a crash)
)
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$env:PYTHONPATH = $root
$py = Join-Path $root ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "data/benchmark/v2/logs" | Out-Null
$idx = if ($Only.Count) { $Only } else { 0..($Shards - 1) }
# Stagger starts: every process runs a schema check at startup and simultaneous starts can deadlock Postgres.
$idx | ForEach-Object {
    $a = @("-m", "scripts.benchmark.v2.run", "--key-index", $_, "--of", $Shards, "--tag", $Tag)
    if ($Bucket) { $a += @("--bucket", $Bucket) }
    Start-Process -FilePath $py -ArgumentList $a -WindowStyle Hidden `
        -RedirectStandardOutput "data/benchmark/v2/logs/${Tag}_k$_.log" `
        -RedirectStandardError "data/benchmark/v2/logs/${Tag}_k$_.err"
    Start-Sleep -Seconds 12
}
Write-Host "Launched $Shards shards for tag $Tag. Logs: data/benchmark/v2/logs/${Tag}_k*.log"
