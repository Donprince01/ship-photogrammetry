"""x position of the superstructure front wall (first solid when marching aft from the helideck side) across y,
at a few heights, for runs given. usage: front_wall.py run..."""
import sys, numpy as np, torch
import tools_shipsdf as T
torch.cuda.set_per_process_memory_fraction(0.06)
for run in sys.argv[1:]:
    ck = torch.load(f"work-rs-data2/shipsdf/{run}/model.pt", weights_only=False, map_location='cuda')
    ck['model'].setdefault('bend', torch.zeros(3, device='cuda')); ck['model'].setdefault('cam_rot', torch.zeros(ck['n_img'], 3, device='cuda'))
    m = T.ShipSDF(ck['n_img'], ck['box_lo'], ck['box_hi']).cuda(); m.load_state_dict(ck['model']); m.eval()
    ys = np.array([-4, -3, -2, -1, -0.5, -0.2, 0, 0.2, 0.5, 1, 2, 3, 4.0]); xs = np.arange(80.0, 60.0, -0.01)
    print(f"{run}: wall x (first solid marching aft from x 80) at y = " + " ".join(f"{y:+.1f}" for y in ys))
    for z in (17.0, 17.6, 18.2):
        P = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1).reshape(-1, 2)
        Q = torch.tensor(np.c_[P, np.full(len(P), z)], dtype=torch.float32, device='cuda')
        with torch.no_grad():
            s = (m.sdf((Q - T.CENTER.cuda()) / T.SCALE) * T.SCALE).cpu().numpy().reshape(len(xs), len(ys))
        first = [xs[np.argmax(s[:, j] < 0)] if (s[:, j] < 0).any() else np.nan for j in range(len(ys))]
        print(f"   z {z:4.1f}: " + " ".join(f"{x:6.2f}" for x in first))
