# Day 13 night 2 (auto-continue): Pahra-Lite by DISTILLATION from the frozen soup, then red team + meaning check.
# Same recipe as d11_lite (me5-small, 2 epochs, lr 5e-5) + teacher soft targets on the attack head (alpha 0.5, T 2).
# Starts after the seed chain. Heat guard inside; 15-min rests; stops on EMERGENCY_STOP / failure.
. env.ps1
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_OFFLINE = "1"; $env:HF_HOME = "cache\hf"
Set-Location .
$dir = "results\day13"; $log = "$dir\pipeline_kd.log"
"$(Get-Date -Format 'dd HH:mm:ss') WAITING for SEEDS FINISHED" | Add-Content $log
while (-not ((Test-Path "$dir\pipeline_seeds.log") -and (Select-String -Path "$dir\pipeline_seeds.log" -Pattern "SEEDS FINISHED" -Quiet))) { Start-Sleep -Seconds 60 }
$steps = @(
  @("rest", ""),
  @("lite_kd", "scripts\train_detector.py --run d13_lite_kd --base me5-small --data day10 --task --cf --normalize --multitask --epochs 2 --lr 5e-5 --outdir day13 --teacher checkpoints/day10/soup/model.safetensors --kd_alpha 0.5 --kd_T 2 --save"),
  @("rest", ""),
  @("rt_lite_kd", "scripts\redteam.py --target pahra_d9 --ckpt checkpoints/day13/d13_lite_kd/model.safetensors --run_dir results/day13/d13_lite_kd --thr 0.5 --per_lang 30 --tag _litekd_t05"),
  @("validity_lite_kd", "scripts\rt_validity.py pahra_d9_litekd_t05")
)
foreach ($s in $steps) {
  if (Test-Path "results\EMERGENCY_STOP") { "EMERGENCY_STOP present - stopping" | Add-Content $log; break }
  if ($s[0] -eq "rest") { "$(Get-Date -Format 'dd HH:mm:ss') REST 15 min" | Add-Content $log; Start-Sleep -Seconds 900; continue }
  "$(Get-Date -Format 'dd HH:mm:ss') START $($s[0])" | Add-Content $log
  $p = Start-Process python -ArgumentList $s[1] -NoNewWindow -Wait -PassThru `
       -RedirectStandardOutput "$dir\stdout_$($s[0]).txt" -RedirectStandardError "$dir\stderr_$($s[0]).txt"
  "$(Get-Date -Format 'dd HH:mm:ss') END $($s[0]) exit=$($p.ExitCode)" | Add-Content $log
  if ($p.ExitCode -ne 0) { "step failed - stopping" | Add-Content $log; break }
}
"$(Get-Date -Format 'dd HH:mm:ss') KD FINISHED" | Add-Content $log
