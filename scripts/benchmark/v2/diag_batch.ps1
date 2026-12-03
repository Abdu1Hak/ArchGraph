# Run several retrieval-only diag configurations, 5 key-shards each, configurations back to back per key.
#   .\scripts\benchmark\v2\diag_batch.ps1 -Set chain_dev.json -Configs "cd_hyb|--hybrid --rerank-chars 700;;cd_arch|--unified"
# Configs: "<tag>|<diag_retrieval flags>" entries separated by ";;" (one string, so it survives powershell -File).
# Resumable (diag_retrieval skips finished questions).
param([string]$Set = "chain_dev.json", [string]$Configs)
$cfgList = $Configs -split ";;" | Where-Object { $_.Trim() }
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
Set-Location $root
$env:PYTHONPATH = $root
$py = Join-Path $root ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force "data/benchmark/v2/logs" | Out-Null
$procs = @()
foreach ($i in 0..4) {
    $lines = @()
    foreach ($c in $cfgList) {
        $tag, $flags = $c.Split("|", 2)
        $lines += "& `"$py`" -m scripts.benchmark.v2.diag_retrieval --key-index $i --of 5 --set $Set --tag $tag $flags *>> data/benchmark/v2/logs/diag_${tag}_k$i.log"
    }
    $script = Join-Path $env:TEMP "diag_batch_k$i.ps1"
    Set-Content $script (@("Set-Location `"$root`"", "`$env:PYTHONPATH = `"$root`"") + $lines)
    $procs += Start-Process -FilePath "powershell" -ArgumentList @("-NoProfile", "-File", $script) -WindowStyle Hidden -PassThru
    Start-Sleep -Seconds 15      # staggered: simultaneous starts deadlock Postgres' schema check
}
$procs | Wait-Process
Add-Content "update.md" "[$(Get-Date -Format 'HH:mm')] diag batch finished: $Configs"
