# Growth queue: one RealityScan alignment step per shot, then a second pass over shots that added nothing.
Set-Location C:\Projects\Turva-Photogrammetry
$py = ".venv\Scripts\python.exe"
$grow = "work-rs-data2\gcp_grow"
$queue = @(
  # same helicopter flight as the locked frames, whole ship
  "pohjantahden_full_s001", "pohjantahden_full_s054", "pohjantahden_full_s299",
  "pohjantahden_full_s489", "pohjantahden_full_s497", "pohjantahden_full_s493",
  # sailing / harbour videos, whole ship
  "2wvUV9YMxco_s005", "2wvUV9YMxco_s001", "2wvUV9YMxco_s006", "2wvUV9YMxco_s004", "2wvUV9YMxco_s003",
  "g4bAEaRdmnA_s004", "g4bAEaRdmnA_s029", "g4bAEaRdmnA_s000", "g4bAEaRdmnA_s002", "g4bAEaRdmnA_s005",
  "C-kt0kA8Kuw_s000", "7Zu2H4cpkBQ_s000",
  # close-ups at the quay
  "K2n2bKFGdoY_s000", "Gnhy2iix_HU_s004", "Gnhy2iix_HU_s003", "_s09kXATX3o_s015", "_s09kXATX3o_s016",
  "eXJ6greXrks_s007", "eXJ6greXrks_s008", "g4bAEaRdmnA_s001", "g4bAEaRdmnA_s003", "g4bAEaRdmnA_s026", "g4bAEaRdmnA_s028",
  # on deck
  "pohjantahden_full_s057", "pohjantahden_full_s311", "pohjantahden_full_s323", "pohjantahden_full_s324",
  "pohjantahden_full_s069", "pohjantahden_full_s055", "pohjantahden_full_s567", "pohjantahden_full_s074", "pohjantahden_full_s341"
)
foreach ($s in $queue) { & $py -u tools_rs_grow.py $grow work-rs-data2\gcp_deckcam $s }
# second pass: shots that added nothing the first time
$log = Import-Csv "$grow\log.csv"
$retry = $queue | Where-Object { $s = $_; -not ($log | Where-Object { $_.shot -eq $s -and [int]$_.accepted -gt 0 }) }
"second pass: $($retry -join ', ')"
foreach ($s in $retry) { & $py -u tools_rs_grow.py $grow work-rs-data2\gcp_deckcam $s }
"queue done"
