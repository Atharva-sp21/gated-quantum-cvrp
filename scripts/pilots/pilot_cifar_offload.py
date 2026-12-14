"""Pilot B3 (CIFAR-10): offloading a conv block to a noisy analog co-processor.

Network: digital stem (conv 3->32, BN, ReLU, 2x2 pool -> 16x16) -> offloaded block (conv 32->64, BN, ReLU,
conv 64->32, BN; analog MVM noise on both convs) -> combine with the stem output -> digital head (conv 32->64 stride 2,
BN, ReLU, global pool, linear). The block holds most of the FLOPs.

Analog noise (per forward, eval and NAT): weights w + sigma * max|w| * eps (programming noise relative to the layer's
weight range, as in analog in-memory computing models) and output y + sigma * std(y) * eps (read/ADC noise).
NAT: sigma ~ U(0, 0.1) per batch.

Combinations: chain (no skip), residual (s*h + blk, s fixed), normres (h + a*|h|*blk/|blk|, a fixed).
Reliance on the noisy block = knockout accuracy (block output zeroed). Lower = more reliance.

Pre-stated success criterion (written before any CIFAR run): averaged over 3 seeds, at matched reliance
(knockout accuracy within 10 pp), normres+NAT beats residual+NAT by >= 1 pp at sigma = 0.05 and at sigma = 0.1,
with clean accuracy no more than 1 pp lower.
"""
import json, os, pickle, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = "/tmp/claude-0/s/916723451527/scratchpad/cifar/cifar-10-batches-py"
CACHE = "/tmp/claude-0/s/916723451527/scratchpad/cifar/cifar.npz"

def load():
    if not os.path.exists(CACHE):
        xs, ys = [], []
        for f in [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch"]:
            d = pickle.load(open(f"{ROOT}/{f}", "rb"), encoding="bytes")
            xs.append(d[b"data"]); ys.append(np.array(d[b"labels"]))
        np.savez(CACHE, x=np.concatenate(xs), y=np.concatenate(ys))
    d = np.load(CACHE)
    x = torch.tensor(d["x"], dtype=torch.float32).reshape(-1, 3, 32, 32) / 255.
    mean, std = x[:50000].mean((0, 2, 3), keepdim=True), x[:50000].std((0, 2, 3), keepdim=True)
    x = (x - mean) / std
    y = torch.tensor(d["y"])
    return x[:50000], y[:50000], x[50000:], y[50000:]

class NoisyConv(nn.Conv2d):
    def forward(self, x, s=0.):
        w = self.weight
        if s:
            w = w + s * w.detach().abs().max() * torch.randn_like(w)
        y = F.conv2d(x, w, self.bias, self.stride, self.padding)
        if s:
            y = y + s * y.detach().std() * torch.randn_like(y)
        return y

class Net(nn.Module):
    def __init__(self, mode, scale):
        super().__init__()
        self.mode, self.scale = mode, scale
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.c1, self.n1 = NoisyConv(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64)
        self.c2, self.n2 = NoisyConv(64, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32)
        self.head = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))
    def forward(self, x, s=0., knock=False):
        h = self.stem(x)
        blk = self.n2(self.c2(F.relu(self.n1(self.c1(h, s))), s))
        if knock:
            blk = torch.zeros_like(blk)
        if self.mode == "chain":
            z = blk
        elif self.mode == "residual":
            z = self.scale * h + blk
        else:
            hn = h.flatten(1).norm(dim=1)[:, None, None, None]
            bn = blk.flatten(1).norm(dim=1)[:, None, None, None].clamp_min(1e-6)
            z = h + self.scale * hn * blk / bn
        return self.head(F.relu(z))

def run(mode, scale, nat, seed, epochs, data):
    xtr, ytr, xte, yte = data
    torch.manual_seed(seed)
    net = Net(mode, scale)
    opt = torch.optim.SGD(net.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = epochs * (len(xtr) // 128)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.1, total_steps=steps)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr), generator=g)
        for i in range(len(xtr) // 128):
            idx = perm[i*128:(i+1)*128]
            xb = xtr[idx]
            if True:  # flip + 4px crop
                flip = torch.rand(len(xb), generator=g) < 0.5
                xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
                pad = F.pad(xb, (4, 4, 4, 4), mode="reflect")
                dx, dy = torch.randint(0, 9, (2,), generator=g)
                xb = pad[:, :, dy:dy+32, dx:dx+32]
            s = float(torch.rand(1, generator=g)) * 0.1 if nat else 0.
            loss = F.cross_entropy(net(xb, s), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval()
    out = {"train_s": time.time() - t0}
    with torch.no_grad():
        def acc(s, knock=False, reps=1):
            vals = []
            for r in range(reps):
                torch.manual_seed(1000 + r)
                correct = 0
                for i in range(0, len(xte), 1000):
                    correct += (net(xte[i:i+1000], s, knock).argmax(1) == yte[i:i+1000]).sum().item()
                vals.append(correct / len(xte) * 100)
            return float(np.mean(vals))
        for s in [0., 0.025, 0.05, 0.1, 0.15]:
            out[str(s)] = acc(s, reps=1 if s == 0 else 3)
        out["knockout"] = acc(0., knock=True)
    return out

if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", "1")))
    mode, scale, nat, seed, epochs = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    data = load()
    if len(sys.argv) > 6:  # timing probe
        data = (data[0][:5000], data[1][:5000], data[2][:1000], data[3][:1000])
    res = run(mode, scale, nat, seed, epochs, data)
    res.update(mode=mode, scale=scale, nat=nat, seed=seed, epochs=epochs)
    os.makedirs("reports/pilots/cifar", exist_ok=True)
    tag = f"{mode}_s{scale}_nat{nat}_seed{seed}"
    if len(sys.argv) <= 6:
        json.dump(res, open(f"reports/pilots/cifar/{tag}.json", "w"), indent=1)
    print(tag, res, flush=True)
