import torch
q = torch.tensor([[68.91, -8.18, 18.69]], device="cuda")
p = q + torch.tensor([[0.0, 0.0, 0.003]], device="cuda")
P = torch.cat([p, torch.randn(100, 3, device="cuda") * 30 + 50])
Q = q.repeat(40, 1)
print("mm  ", torch.cdist(Q, P).min(1).values[0].item() * 100, "cm")
print("exact", torch.cdist(Q, P, compute_mode="donot_use_mm_for_euclid_dist").min(1).values[0].item() * 100, "cm (true 0.3)")
