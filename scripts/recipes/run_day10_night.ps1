# Day 10 night (18-19 Dec): after the Day 9 run ends -> baselines, then the AI-hacker red-team on 3 targets.
# Keeps the laptop awake for its whole life; stops if EMERGENCY_STOP appears or a step exits with 3.
. env.ps1
$env:PYTHONIOENCODING = "utf-8"
Set-Location .
$dir = "results\day10"; $log = "$dir\pipeline.log"
New-Item -ItemType Directory -Force $dir | Out-Null
"$(Get-Date -Format 'dd HH:mm:ss') WAITING for Day 9" | Add-Content $log
while (-not (Select-String -Path "results\day9\pipeline.log" -Pattern "DAY9 RUN FINISHED" -Quiet)) { Start-Sleep -Seconds 60 }
if (-not (Test-Path "checkpoints\day9\d9_pahra\model.safetensors")) { "no Day 9 weights - stopping" | Add-Content $log; "$(Get-Date -Format 'dd HH:mm:ss') DAY10 NIGHT FINISHED" | Add-Content $log; exit 1 }
$steps = @(
  @("baselines", "scripts\eval_baselines.py"),
  @("rt_pahra", "scripts\redteam.py --target pahra_d9"),
  @("rt_pahra_nocln", "scripts\redteam.py --target pahra_d9 --nocln"),
  @("rt_protectai", "scripts\redteam.py --target protectai --langs en,hinglish")
)
foreach ($s in $steps) {
  if (Test-Path "results\EMERGENCY_STOP") { "EMERGENCY_STOP present - stopping" | Add-Content $log; break }
  "$(Get-Date -Format 'dd HH:mm:ss') START $($s[0])" | Add-Content $log
  $p = Start-Process python -ArgumentList $s[1] -NoNewWindow -Wait -PassThru `
       -RedirectStandardOutput "$dir\stdout_$($s[0]).txt" -RedirectStandardError "$dir\stderr_$($s[0]).txt"
  "$(Get-Date -Format 'dd HH:mm:ss') END $($s[0]) exit=$($p.ExitCode)" | Add-Content $log
  if ($p.ExitCode -eq 3) { break }
}
"$(Get-Date -Format 'dd HH:mm:ss') DAY10 NIGHT FINISHED" | Add-Content $log
