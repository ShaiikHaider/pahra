# Day 11 night (20-21 Dec): waits until 20:00 (arg "now" skips), then
#   1) save the soup checkpoint (CPU)
#   2) AI hacker vs the soup, same settings as Day 10b (threshold 0.5, 30 attacks per language), + meaning check
#   3) 30-min cooling rest
#   4) Pahra-Lite: multilingual-e5-small, same data and 4 heads, trained from scratch heads
# Keeps the laptop awake; stops on EMERGENCY_STOP or a step exiting with 3.
param([string]$when = "")
. env.ps1
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_OFFLINE = "1"
Set-Location .
$dir = "results\day11"; $log = "$dir\pipeline_night.log"
if ($when -ne "now") {
  "$(Get-Date -Format 'dd HH:mm:ss') WAITING for 20:00" | Add-Content $log
  while ((Get-Date).Hour -lt 20) { Start-Sleep -Seconds 30 }
}
$steps = @(
  @("save_soup", "scripts\save_soup.py"),
  @("rt_soup_t05", "scripts\redteam.py --target pahra_d9 --ckpt soup --thr 0.5 --per_lang 30 --tag _soup_t05"),
  @("validity", "scripts\rt_validity.py pahra_d9_soup_t05"),
  @("rest", ""),
  @("lite", "scripts\train_detector.py --run d11_lite --base me5-small --data day10 --task --cf --normalize --multitask --epochs 2 --lr 5e-5 --outdir day11 --save")
)
foreach ($s in $steps) {
  if (Test-Path "results\EMERGENCY_STOP") { "EMERGENCY_STOP present - stopping" | Add-Content $log; break }
  if ($s[0] -eq "rest") { "$(Get-Date -Format 'dd HH:mm:ss') REST 30 min" | Add-Content $log; Start-Sleep -Seconds 1800; continue }
  "$(Get-Date -Format 'dd HH:mm:ss') START $($s[0])" | Add-Content $log
  $p = Start-Process python -ArgumentList $s[1] -NoNewWindow -Wait -PassThru `
       -RedirectStandardOutput "$dir\stdout_$($s[0]).txt" -RedirectStandardError "$dir\stderr_$($s[0]).txt"
  "$(Get-Date -Format 'dd HH:mm:ss') END $($s[0]) exit=$($p.ExitCode)" | Add-Content $log
  if ($p.ExitCode -eq 3) { break }
}
"$(Get-Date -Format 'dd HH:mm:ss') DAY11 NIGHT FINISHED" | Add-Content $log
