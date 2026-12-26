import sys, torch, numpy as np
sys.path.insert(0, 'C:/Projects/Turva-Photogrammetry')
import tools_shipsdf as T
ck = torch.load('C:/Projects/Turva-Photogrammetry/work-rs-data2/shipsdf/run1_it2000/model.pt', weights_only=False)
P, sig, op, oc = T.load_ties('C:/Projects/Turva-Photogrammetry/work-rs-data2/control-mesh-ba12', ck['names'], [0.0, -13.0, 4.6], [104.0, 13.0, 40.0])
print(len(P), 'ties', len(op), 'obs; sigma p10/50/90 (cm):', (np.percentile(sig, [10, 50, 90]) * 100).round(1), ' within 10 cm:', (sig <= 0.1).mean().round(3))
w = np.clip((0.1 / sig) ** 2, None, 1); print('effective weight share', w.mean().round(3))
