# Day 9 (18 Dec): Pahra-Net = Day 8 model + instruction, locate and language heads, + user-request data. 0.5 epoch from Day 8 weights.
# Waits until 22:00 (user: run tonight), then trains 0.5 epoch, tests on all sets and saves the weights.
# Pass "now" as the first argument to skip the wait.
. env.ps1
$env:PYTHONIOENCODING = "utf-8"
Set-Location .
$dir = "results\day9"; $log = "$dir\pipeline.log"
New-Item -ItemType Directory -Force $dir | Out-Null
"$(Get-Date -Format 'dd HH:mm:ss') WAITING until 22:00" | Add-Content $log
if ($args -notcontains "now") { while ((Get-Date).Hour -lt 22) { Start-Sleep -Seconds 30 } }
if (Test-Path "results\EMERGENCY_STOP") { "EMERGENCY_STOP present - not starting" | Add-Content $log; exit 3 }
$r = "--run d9_pahra --data day9 --task --cf --normalize --multitask --init checkpoints/day8/d8_main/model.safetensors --epochs 0.5 --outdir day9 --save"
"$(Get-Date -Format 'dd HH:mm:ss') START $r" | Add-Content $log
$p = Start-Process python -ArgumentList ("scripts\train_detector.py " + $r) -NoNewWindow -Wait -PassThru `
     -RedirectStandardError "$dir\stderr_d9_pahra.txt"
"$(Get-Date -Format 'dd HH:mm:ss') END d9_pahra exit=$($p.ExitCode)" | Add-Content $log
"$(Get-Date -Format 'dd HH:mm:ss') DAY9 RUN FINISHED" | Add-Content $log
