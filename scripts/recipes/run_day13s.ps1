# Day 13 seeds (user: "A: freeze + seeds"). Starts after the distillation chain. Final model stays frozen (soup seed 0).
# Seed check of the LAST stage: adversarial fine-tune (same args as d10_adv, 0.3 epoch from Day 9) with seed 1 and 2,
# then soup 0.5 x Day 9 + 0.5 x that model, evaluated on the main sets (same capped samples as seed 0).
# Checkpoints go to checkpoints\day13 (junction to models\ckpt_day13; D: is nearly full).
# Heat guard in training/eval; 15-min rests between GPU steps; stops on EMERGENCY_STOP / exit 3.
param([switch]$DryRun)
. env.ps1
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_OFFLINE = "1"; $env:HF_HOME = "cache\hf"
Set-Location .
$dir = "results\day13"; $log = "$dir\pipeline_seeds2.log"
if (-not $DryRun) {
"$(Get-Date -Format 'dd HH:mm:ss') WAITING for KD FINISHED" | Add-Content $log
while (-not (Select-String -Path "$dir\pipeline_kd.log" -Pattern "KD FINISHED" -Quiet)) { Start-Sleep -Seconds 60 }
}
$common = "--data day10 --task --cf --normalize --multitask --outdir day13"
$sets = "test_en,test_hi,test_te,test_hinglish,test_tenglish,native_hi,native_te,native_codemixed,notinject_en,notinject_hi,notinject_te,notinject_hinglish,notinject_tenglish,obf_test,adv_test,standalone_en,standalone_hi,standalone_te,standalone_hinglish,standalone_tenglish"
$steps = @(,@("rest", ""))   # leading comma: without it PowerShell flattens the pair (22 Dec 16:43 failure)
foreach ($s in 1, 2) {
  $steps += ,@("train_s$s", "scripts\train_detector.py --run d13_adv_s$s $common --init checkpoints/day9/d9_pahra/model.safetensors --epochs 0.3 --seed $s --save --eval_keep val")
  $steps += ,@("rest", "")
  $steps += ,@("soup_s$s", "scripts\train_detector.py --run d13_soup_s$s $common --init checkpoints/day9/d9_pahra/model.safetensors --init2 checkpoints/day13/d13_adv_s$s/model.safetensors --soup_w 0.5 --eval_only --eval_keep $sets")
  $steps += ,@("rest", "")
}
if ($DryRun) { foreach ($s in $steps) { "[$($s[0])] $($s[1])" }; exit 0 }
foreach ($s in $steps) {
  if (Test-Path "results\EMERGENCY_STOP") { "EMERGENCY_STOP present - stopping" | Add-Content $log; break }
  if ($s[0] -eq "rest") { "$(Get-Date -Format 'dd HH:mm:ss') REST 15 min" | Add-Content $log; Start-Sleep -Seconds 900; continue }
  "$(Get-Date -Format 'dd HH:mm:ss') START $($s[0])" | Add-Content $log
  $p = Start-Process python -ArgumentList $s[1] -NoNewWindow -Wait -PassThru `
       -RedirectStandardOutput "$dir\stdout_$($s[0]).txt" -RedirectStandardError "$dir\stderr_$($s[0]).txt"
  "$(Get-Date -Format 'dd HH:mm:ss') END $($s[0]) exit=$($p.ExitCode)" | Add-Content $log
  if ($p.ExitCode -ne 0) { "step failed - stopping" | Add-Content $log; break }
}
"$(Get-Date -Format 'dd HH:mm:ss') SEEDS2 FINISHED" | Add-Content $log
