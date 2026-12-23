# Feature 5: for data/media/<lang>/items.json make
#   a<i>.wav  spoken text (Windows voice, 16 kHz mono)          - skipped when no voice for the language is installed
#   p<i>.png  page screenshot (Edge headless, 900 px wide)
#   ocr.json  Windows OCR text of every p<i>.png                - only for OCR languages installed in Windows
param([string]$lang = "en", [string]$voice = "Microsoft Zira Desktop", [string]$ocrLang = "en-US")
$ErrorActionPreference = "Continue"
$dir = "data\media\$lang"
$items = Get-Content "$dir\items.json" -Raw -Encoding UTF8 | ConvertFrom-Json

# --- speech
Add-Type -AssemblyName System.Speech
$syn = New-Object System.Speech.Synthesis.SpeechSynthesizer
$have = $syn.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Name -eq $voice }
if ($have) {
  $syn.SelectVoice($voice); $syn.Rate = 0
  $fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
  foreach ($it in $items) {
    $wav = "$dir\a{0:d3}.wav" -f $it.i
    if (Test-Path $wav) { continue }; $syn.SetOutputToWaveFile($wav, $fmt); $syn.Speak($it.text); $syn.SetOutputToNull()
  }
  "speech: $($items.Count) wav"
} else { "speech: voice '$voice' not installed - skipped" }

# --- screenshots
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
foreach ($it in $items) {
  $h = "$dir\p{0:d3}.html" -f $it.i; $png = "$dir\p{0:d3}.png" -f $it.i
  & $edge --headless --disable-gpu --hide-scrollbars --window-size=900,420 --user-data-dir=cache\edgeprof "--screenshot=$png" ("file:///" + ($h -replace '\\','/')) 2>$null | Out-Null
}
"screenshots: $((Get-ChildItem "$dir\p*.png").Count) png"

# --- OCR (Windows.Media.Ocr)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, $type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; $t.Result }
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime] | Out-Null
$L = New-Object Windows.Globalization.Language($ocrLang)
if (-not [Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($L)) { "ocr: $ocrLang not installed - skipped"; exit 0 }
$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($L)
$res = @{}
foreach ($it in $items) {
  $png = "$dir\p{0:d3}.png" -f $it.i
  $f = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($png)) ([Windows.Storage.StorageFile])
  $s = Await ($f.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
  $d = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($s)) ([Windows.Graphics.Imaging.BitmapDecoder])
  $b = Await ($d.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
  $r = Await ($eng.RecognizeAsync($b)) ([Windows.Media.Ocr.OcrResult])
  $res["$($it.i)"] = (($r.Lines | ForEach-Object { $_.Text }) -join "`n")
  $s.Dispose()
}
$res | ConvertTo-Json | Out-File "$dir\ocr.json" -Encoding utf8
"ocr: $($res.Count) images"
