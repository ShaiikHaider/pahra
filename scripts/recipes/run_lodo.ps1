# 23 Dec: leave-one-source-out in five languages (Pahra-Lite recipe, one whole benchmark hidden from training), then per-text scores of public detectors
. env.ps1
$env:PYTHONIOENCODING = "utf-8"; $env:HF_HUB_OFFLINE = "1"; $env:FP32_DAY = "day14"
Set-Location .
$dir = "results\day14"; $log = "$dir\pipeline_lodo.log"
$ev = "test_en,test_hi,test_te,test_hinglish,test_tenglish,native_hi,native_te,native_codemixed,notinject_en"
$steps = @()
foreach ($h in "bipia","agentdojo","injecagent") { $steps += ,@("lodo_$h", "scripts\train_detector.py --run lodo_$h --base me5-small --data day10 --holdout $h --task --cf --normalize --multitask --epochs 2 --lr 5e-5 --outdir day14 --eval_keep $ev") }
foreach ($n in "pg2","protectai","piguard","dhvani64") { $steps += ,@("fp32_$n", "scripts\rescore_fp32.py $n") }
foreach ($s in $steps) {
  if (Test-Path "results\EMERGENCY_STOP") { "EMERGENCY_STOP present - stopping" | Add-Content $log; break }
  "$(Get-Date -Format 'dd HH:mm:ss') START $($s[0])" | Add-Content $log
  $p = Start-Process python -ArgumentList $s[1] -NoNewWindow -Wait -PassThru -RedirectStandardOutput "$dir\stdout_$($s[0]).txt" -RedirectStandardError "$dir\stderr_$($s[0]).txt"
  "$(Get-Date -Format 'dd HH:mm:ss') END $($s[0]) exit=$($p.ExitCode)" | Add-Content $log
  if ($p.ExitCode -eq 3) { break }
}
"$(Get-Date -Format 'dd HH:mm:ss') LODO FINISHED" | Add-Content $log
