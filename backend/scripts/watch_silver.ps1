# Shows progress of the silver test-set job (scripts/make_silver.py) once a minute.
# Usage (from anywhere):  & D:\foia-grounded-agent\backend\scripts\watch_silver.ps1
$data = Join-Path $PSScriptRoot "..\eval\data"
$total = 2000
while ($true) {
    $kept = if (Test-Path "$data\silver_items.jsonl") { (Get-Content "$data\silver_items.jsonl").Count } else { 0 }
    $rej = if (Test-Path "$data\silver_rejected.jsonl") { (Get-Content "$data\silver_rejected.jsonl").Count } else { 0 }
    $done = $kept + $rej
    $last = Get-Content "$data\make_silver.log" -Tail 1 -ErrorAction SilentlyContinue
    $eta = if ($last -match "eta=(\d+)min") { [int]$Matches[1] } else { $null }
    $running = [bool](Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "make_silver" })
    $pct = [math]::Round(100 * $done / $total, 1)
    $bar = ("#" * [math]::Floor($pct / 5)).PadRight(20, ".")
    $c = "{0:N1}" -f ((Get-PSDrive C).Free / 1GB)
    Clear-Host
    "Provenance - silver test-set generation"
    ""
    "  [$bar] $pct%   ($done of $total passages)"
    "  kept: $kept   rejected: $rej"
    if ($running) {
        if ($null -ne $eta) { "  time left: about $([math]::Floor($eta / 60)) h $($eta % 60) min   (done around $((Get-Date).AddMinutes($eta).ToString('h:mm tt')))" }
        "  status: RUNNING"
    } elseif ($done -ge $total) {
        "  status: FINISHED - the evaluation runs next"; break
    } else {
        "  status: STOPPED (not running) - tell Claude; rerunning resumes where it stopped"
    }
    ""
    "  C: free: $c GB      updated $((Get-Date).ToString('h:mm tt'))   (Ctrl+C closes this view, not the job)"
    Start-Sleep -Seconds 60
}
