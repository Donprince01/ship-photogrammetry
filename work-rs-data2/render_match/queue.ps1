# Render-and-match placement: rough pose (RealityScan shot solve + silhouette fit), then match against v7.
Set-Location C:\Projects\Turva-Photogrammetry
$py = ".venv\Scripts\python.exe"
$ref = "work-rs-data2\gcp_deckcam\run1\retex\turva_deckcam_v7_mm.obj"
$tex = "work-rs-data2\gcp_deckcam\run1\retex\turva_deckcam_v7_diffuse.png"
$new = @("2wvUV9YMxco_s004", "g4bAEaRdmnA_s004", "Gnhy2iix_HU_s004", "pohjantahden_full_s299", "pohjantahden_full_s489")
& $py -u tools_render_match.py $ref $tex work-rs-data2\shot_fit work-rs-data2\render_match 2wvUV9YMxco_s005 2wvUV9YMxco_s006 7Zu2H4cpkBQ_s000 _s09kXATX3o_s016
& $py -u tools_rs_shot_fit.py work-rs-data2\shot_fit @new
& $py -u tools_render_match.py $ref $tex work-rs-data2\shot_fit work-rs-data2\render_match @new
"queue done"
