set -e
cd /c/Projects/Turva-Photogrammetry
export PYTHONPATH=.
PY=.venv/Scripts/python.exe
echo "$(date +%T) mesh sdf_recess7"
$PY tools_shipsdf_carve.py mesh work-rs-data2/control-mesh-ba12 work-rs-data2/shipsdf/run31 --carve work-rs-data2/shipsdf/recess/recess_run31_rg_cd4_ab.npz --step 0.12 --name sdf_recess7 --cp-clicks work-rs-data2/shipsdf/clicks_sight_20261219.csv
echo "$(date +%T) parts"
$PY work-rs-data2/shipsdf/recess/stowed_objects.py run31 --mesh sdf_recess7 --out sdf_recess7_obj --rope-guides --compass-frame --aft-bay
echo "$(date +%T) texture run31_aftbay_tex_20261220_2103"
$PY tools_shipsdf_texture.py work-rs-data2/control-mesh-ba12 work-rs-data2/shipsdf/run31 --mesh sdf_recess7_obj --page-h 9600 --trust work-rs-data2/shipsdf/photo_trust_ba12_v4.txt --prefix run31_aftbay_tex_20261220_2103 --align work-rs-data2/shipsdf/click_align_run31.json --tex-exclude work-rs-data2/shipsdf/tex_exclude_pins_20261220.json --wpow 4
echo "$(date +%T) rhino files"
$PY tools_shipsdf_tex_rhino.py work-rs-data2/shipsdf/run31 run31_aftbay_tex_20261220_2103 --layer "ShipSDF::run31_aftbay_photo_texture" --name "run31 aft bay v1 (DREGGEN crane, BSL-269, cradle) photo texture" --no-send
echo "$(date +%T) all done"
