import math, time, torch, torch.nn as nn, sys
sys.path.insert(0, 'C:/Projects/Turva-Photogrammetry')
import tools_shipsdf as S
dev='cuda'
OFF8 = torch.tensor([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], device=dev)

class FusedGrid(nn.Module):
    def __init__(self, L=16, F=2, log2T=19, base=16, finest=2048):
        super().__init__()
        b = math.exp(math.log(finest / base) / max(L - 1, 1))
        self.res = [int(math.floor(base * b ** l)) for l in range(L)]
        self.L, self.F, self.T = L, F, 2 ** log2T
        self.emb = nn.Parameter(torch.empty(L * self.T, F, device=dev).uniform_(-1e-4, 1e-4))
        self.register_buffer('r', torch.tensor(self.res, device=dev, dtype=torch.float32))
        self.register_buffer('dense', torch.tensor([(r + 1) ** 3 <= self.T for r in self.res], device=dev))
        self.register_buffer('lvl_off', torch.arange(L, device=dev) * self.T)
        self.register_buffer('rp1', torch.tensor([r + 1 for r in self.res], device=dev))
        self.n_active = L
    def forward(self, x):
        x = x.clamp(0, 1 - 1e-6)
        xs = x[:, None, :] * self.r[None, :, None]           # N,L,3
        x0 = torch.floor(xs); w = xs - x0
        c = x0.long()[:, :, None, :] + OFF8[None, None]      # N,L,8,3
        rp1 = self.rp1[None, :, None]
        dense_idx = c[..., 0] + c[..., 1] * rp1 + c[..., 2] * rp1 * rp1
        hash_idx = (c[..., 0] ^ (c[..., 1] * 2654435761) ^ (c[..., 2] * 805459861)) & (self.T - 1)
        idx = torch.where(self.dense[None, :, None], dense_idx, hash_idx) + self.lvl_off[None, :, None]
        f = self.emb.index_select(0, idx.reshape(-1)).view(x.shape[0], self.L, 8, self.F)
        ww = torch.where(OFF8[None, None].bool(), w[:, :, None, :], 1 - w[:, :, None, :])
        wt = ww[..., 0] * ww[..., 1] * ww[..., 2]
        out = (f * wt[..., None]).sum(2)                     # N,L,F
        if self.n_active < self.L:
            out = out * (torch.arange(self.L, device=dev) < self.n_active)[None, :, None]
        return out.reshape(x.shape[0], -1)

def bench(grid, N, create_graph, reps=5):
    net = nn.Sequential(nn.Linear(grid.L*2+3, 64), nn.Softplus(beta=100), nn.Linear(64, 64), nn.Softplus(beta=100), nn.Linear(64, 16)).to(dev)
    torch.cuda.synchronize(); ts=[]
    for k in range(reps):
        x = torch.rand(N, 3, device=dev).requires_grad_(True)
        t=time.time()
        o = net(torch.cat([grid(x), x], -1))[:, 0]
        g = torch.autograd.grad(o, x, torch.ones_like(o), create_graph=create_graph, retain_graph=True)[0]
        loss = o.mean() + (((g.norm(dim=-1) - 1) ** 2).mean() if create_graph else 0)
        loss.backward()
        torch.cuda.synchronize(); ts.append(time.time()-t)
    return min(ts[1:])

N = 200_000
g1 = FusedGrid().to(dev)
print('fused index_select, create_graph ', round(bench(g1, N, True), 3))
print('fused index_select, no graph     ', round(bench(g1, N, False), 3))
with torch.no_grad():
    x = torch.rand(N,3,device=dev); torch.cuda.synchronize(); t=time.time(); g1(x); torch.cuda.synchronize(); print('fused fwd no_grad', round(time.time()-t,3))
