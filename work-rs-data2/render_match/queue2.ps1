# ECC render-and-match, two passes (pass 2 starts from pass 1's similarity-moved cameras).
Set-Location C:\Projects\Turva-Photogrammetry
$py = ".venv\Scripts\python.exe"
$ref = "work-rs-data2\gcp_deckcam\run1\retex\turva_deckcam_v7_mm.obj"
$tex = "work-rs-data2\gcp_deckcam\run1\retex\turva_deckcam_v7_diffuse.png"
$shots = @("2wvUV9YMxco_s005", "pohjantahden_full_s489", "pohjantahden_full_s299", "2wvUV9YMxco_s006", "7Zu2H4cpkBQ_s000",
           "_s09kXATX3o_s016", "Gnhy2iix_HU_s004", "g4bAEaRdmnA_s004")
$env:RM_STEP = "3"
foreach ($s in $shots) {
  & $py -u tools_render_match.py $ref $tex work-rs-data2\shot_fit work-rs-data2\render_match\p1 $s
  if (Test-Path "work-rs-data2\render_match\p1\$s\priors\*.xmp") {
    & $py -u tools_render_match.py $ref $tex work-rs-data2\render_match\p1 work-rs-data2\render_match\p2 $s
  }
}
"queue done"
