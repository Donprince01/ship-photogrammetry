"""Peak GPU memory of model.sdf on a chunk of points (no grad) for run30's model with all levels active."""
import sys, torch, numpy as np
sys.path.insert(0, ".")
import tools_shipsdf as T
torch.cuda.set_per_process_memory_fraction(0.3)
ck = torch.load("work-rs-data2/shipsdf/run30/model.pt", map_location="cuda", weights_only=False)
m = T.ShipSDF(ck["n_img"], ck["box_lo"], ck["box_hi"]).to("cuda")
ck["model"].setdefault("bend", torch.zeros(3, device="cuda")); ck["model"].setdefault("cam_rot", torch.zeros(ck["n_img"], 3, device="cuda"))
m.load_state_dict(ck["model"]); m.eval()
print("levels", m.grid.n_active)
for n in (200_000, 100_000, 50_000):
    p = (torch.rand(n, 3, device="cuda") - 0.5) * 0.8
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
    with torch.no_grad():
        s = m.sdf(p)
    torch.cuda.synchronize()
    print(f"chunk {n}: peak +{(torch.cuda.max_memory_allocated() - base) / 2**30:.2f} GB")
