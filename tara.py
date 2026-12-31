"""TARA (Tail-Aware Reference Anchoring): from clean training images and test images to anomaly
maps and image scores.

    model = TARA("mvtec", "bottle", dinov3="dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth")
    model.fit(train_files)
    maps, scores = model.score(test_files)      # [n, 256, 256] and [n]

The score is S = A * f + C_add. Names follow the paper: base map G, lifted map Y, lifted top
mean T, excess length U, body A, multiplier B, factor f, additive terms C_add.
"""
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from timm.models.eva import checkpoint_filter_fn
from torchvision.transforms.functional import normalize, to_tensor

LAYERS = (-3, -6, -8, -9)                  # DINOv2 ViT-B/14 blocks
VIEWS = ((0, 0), (7, 0), (0, 7), (7, 7))   # shifts (x, y) of the four 896-pixel windows
K = 655                                    # 1% of the 65,536 pixels of a map
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def resized(path, side):
    with Image.open(path) as im:
        return im.convert("RGB").resize((side, side), Image.Resampling.BILINEAR)


def others_max(x):
    """For every reference (axis 0), the elementwise maximum over all other references."""
    second, top = np.partition(x, -2, axis=0)[-2:]
    return np.where(x == top, second, top)


def divide(a, b):
    """a / b, and 0 where b is 0."""
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def tf32(on):
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = on


# ------------------------------------------------------- DINOv2 residuals to a small memory
class Residuals:
    """Distance of each DINOv2 token to its soft projection on a 1% memory of clean tokens."""

    def __init__(self, dataset, category, repo, seed, device):
        # `repo` is a local clone of facebookresearch/dinov2, None downloads it.
        self.net = torch.hub.load(repo or "facebookresearch/dinov2", "dinov2_vitb14",
                                  source="local" if repo else "github").eval().to(device)
        w = np.random.RandomState(42).randn(512, 768).astype(np.float32) / np.float32(np.sqrt(768))
        self.project = torch.from_numpy(w).to(device)
        self.dataset, self.category, self.seed, self.device = dataset, category, seed, device

    def tokens(self, files, views, batch):
        """Yields [images * views, 4 layers, 4096, 512] for consecutive batches."""
        def load(path):
            im = resized(path, 1024)
            crops = [im.crop((64 + x, 64 + y, 960 + x, 960 + y)) for x, y in views]
            return torch.stack([normalize(to_tensor(c), MEAN, STD) for c in crops])
        with ThreadPoolExecutor(8) as pool:
            for i in range(0, len(files), batch):
                x = torch.cat(list(pool.map(load, files[i:i + batch]))).to(self.device)
                blocks = self.net.get_intermediate_layers(x, n=sorted(12 + l for l in LAYERS), norm=False)
                yield torch.stack([F.linear(F.normalize(b, dim=-1), self.project)
                                   for b in blocks[::-1]], 1).half()

    def coreset(self, x):
        """Greedy k-center choice of 1% of the tokens in a random 192-dimensional projection.
        Adapted from ApproximateGreedyCoresetSampler of PatchCore (amazon-science/patchcore-inspection)."""
        torch.manual_seed(self.seed)
        mapper = torch.nn.Linear(512, 192, bias=False).to(self.device)
        z = torch.cat([mapper(p.to(self.device).float()) for p in x.split(131072)])
        sq = (z * z).sum(1)
        parts = [slice(i, i + 174762) for i in range(0, len(z), 174762)]
        start = z[np.random.default_rng(self.seed).choice(len(z), 10, replace=False).tolist()]
        dist = torch.cat([(sq[p, None] + (start * start).sum(1) - 2 * (z[p] @ start.t()))
                          .clamp_min(0).add(1e-12).sqrt().mean(1) for p in parts])
        chosen = []
        for _ in range(int(len(z) * 0.01)):
            chosen.append(int(dist.argmax()))
            center, center_sq = z[chosen[-1]], sq[chosen[-1]]
            for p in parts:
                dist[p] = torch.minimum(dist[p], (sq[p] + center_sq - 2 * (z[p] @ center)).clamp_min(0).sqrt())
        return torch.tensor(chosen)

    def positions(self, category, image, layer):
        """512 of the 4096 locations, used to set the temperature of one image and layer."""
        key = f"d1a3c37724d6bb10|{self.seed}|{self.dataset}|{category}|{image}|{layer}|0|independent"
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") & (1 << 63) - 1
        return torch.randperm(4096, generator=torch.Generator(self.device).manual_seed(seed),
                              device=self.device)[:512]

    def residual(self, q, bank, positions, skip=None):
        d = torch.cdist(q[None], bank[None]).square()[0]
        if skip is not None:
            d[:, skip] = torch.inf
        near, index = d.topk(5, dim=1, largest=False)
        weight = (-near / near[positions].median().clamp_min(1e-8)).softmax(1)
        return (q - (weight[..., None] * bank[index]).sum(1)).norm(dim=1)

    def fit(self, files):
        """Builds the memory. Returns [n, 4 layers, 4096] residuals of the clean images, each
        without the memory tokens that come from the image itself."""
        tf32(True)
        x = torch.empty(len(files), 4, 4096, 512, dtype=torch.half)
        for b, t in enumerate(self.tokens(files, VIEWS[:1], 8)):
            x[8 * b:8 * b + len(t)] = t
        out = torch.empty(len(files), 4, 4096)
        self.bank = []
        for j, layer in enumerate(LAYERS):
            flat = x[:, j].reshape(-1, 512)
            chosen = self.coreset(flat)
            bank, source = flat[chosen].to(self.device).float(), (chosen // 4096).to(self.device)
            for i in range(len(files)):
                at = self.positions(self.category + "_train", i, layer)
                out[i, j] = self.residual(x[i, j].to(self.device).float(), bank, at, source == i).cpu()
            self.bank.append(bank)
        return out

    def __call__(self, files):
        """[n, 4 windows, 4 layers, 4096] residuals of the test images."""
        tf32(True)
        out = torch.empty(len(files), 4, 4, 4096)
        for b, x in enumerate(self.tokens(files, VIEWS, 4)):
            for i, tokens in enumerate(x.float().unflatten(0, (-1, 4)), 4 * b):
                for j, layer in enumerate(LAYERS):
                    at = self.positions(self.category, i, layer)
                    for v in range(4):
                        out[i, v, j] = self.residual(tokens[v, j], self.bank[j], at).cpu()
        return out


# --------------------------------------------------------------------- DINOv3 tokens
class Tokens:
    """Normalised DINOv3 ViT-B/16 tokens of block 10 at 512 pixels, [n, 1024, 768]."""

    def __init__(self, weights, device):
        net = timm.create_model("vit_base_patch16_dinov3_qkvb", num_classes=0, global_pool="token")
        net.load_state_dict(checkpoint_filter_fn(torch.load(weights, map_location="cpu", weights_only=True), net))
        self.net, self.device = net.eval().to(device), device

    def __call__(self, files):
        tf32(False)
        out = []
        with ThreadPoolExecutor(8) as pool:
            for i in range(0, len(files), 8):
                x = np.stack(list(pool.map(lambda f: np.asarray(resized(f, 512)), files[i:i + 8])))
                x = normalize(torch.from_numpy(x).to(self.device).float().permute(0, 3, 1, 2) / 255, MEAN, STD)
                with torch.autocast("cuda", dtype=torch.float16):
                    x = self.net.forward_intermediates(x, indices=[9], norm=False, stop_early=True,
                                                       intermediates_only=True)[0]
                out.append(F.normalize(x.float().flatten(2).transpose(1, 2), dim=-1).half())
        return torch.cat(out)


def nearest(q, bank, skip=None):
    """Index of and distance to the nearest row of `bank`. Row i ignores the image skip[i]."""
    best = torch.full((len(q),), torch.inf, device=q.device)
    index = torch.zeros(len(q), dtype=torch.long, device=q.device)
    for start in range(0, len(bank), 65536):
        b = bank[start:start + 65536].float()
        d = (q @ b.T).mul_(-2).add_(b.square().sum(1)).add_(q.square().sum(1)[:, None])
        if skip is not None:
            own = skip - start // 1024
            use = ((own >= 0) & (own < len(b) // 1024)).nonzero()[:, 0]
            d.view(len(q), -1, 1024)[use, own[use]] = torch.inf
        value, i = d.min(1)
        index = torch.where(value < best, i + start, index)
        best = torch.minimum(value, best)
    return index, (q - bank[index].float()).norm(dim=1)


# --------------------------------------------------------------------- maps
def smooth(x):
    """[n, side, side] -> 392 -> 256 pixels, then a 5 x 5 Gaussian with sigma 4."""
    a = (torch.arange(5.0) - 2) ** 2
    w = torch.exp(-(a[:, None] + a) / 32)
    for side in (392, 256):
        x = F.interpolate(x.reshape(-1, 1, *x.shape[-2:]), size=(side, side), mode="bilinear")
    return F.conv2d(x, (w / w.sum())[None, None], padding=2)[:, 0]


def merge(views, side):
    """Upsample the [4, 64, 64] grids of the shifted windows, move them back and average them.
    Strips that a shifted window does not cover are taken from the first window."""
    up = F.interpolate(views[:, None], size=(side, side), mode="bilinear")[:, 0]
    moved = up[:1].repeat(4, 1, 1)
    for v, (x, y) in enumerate(VIEWS):
        x, y = x * side // 896, y * side // 896
        moved[v, y:, x:] = up[v, :side - y, :side - x]
    return moved.mean(0)


def log_mean(residuals):
    """Log of the geometric mean over the layers, [..., 4, 4096] -> [..., 64, 64]."""
    return residuals.clamp_min(1e-12).log().mean(-2).unflatten(-1, (64, 64))


def lift(g):
    """Y(g) = g + E max(g - Z, 0) and T = E max(X, Z) for X, Z drawn from the K largest values."""
    y = g.astype(float).ravel()
    top = np.argsort(y, kind="stable")[-K:]
    v = y[top]
    y[top] += (np.arange(1, K + 1) * v - np.cumsum(v)) / K
    return y.reshape(g.shape), (np.arange(1, 2 * K, 2) * v).sum() / K ** 2


# --------------------------------------------------------------------- image signals
def edge_energy(im):
    """Edge strength per 14-pixel token: harmonic mean of the gradient energies of the token and
    its eight neighbours, as a length."""
    a = np.pad(np.asarray(im.crop((64, 64, 960, 960)).convert("L"), np.float32), 1, mode="reflect")
    e = (a[1:-1, 2:] - a[1:-1, :-2]) ** 2 + (a[2:, 1:-1] - a[:-2, 1:-1]) ** 2
    e = e.reshape(64, 14, 64, 14).sum((1, 3), dtype=float) / 196
    p = np.pad(e, 1, mode="reflect")
    ring = (sum(p[i:i + 64, j:j + 64] for i in range(3) for j in range(3)) - e) / 8
    return np.sqrt(divide(2 * e * ring, e + ring))


def chroma(rgb):
    """The distinct chroma values of an image, [n, 2]."""
    r, g, b = rgb.transpose(2, 0, 1)
    code = np.flatnonzero(np.bincount(((r - b + 255) * 1021 + r - 2 * g + b + 510).ravel()))
    return np.stack([(code // 1021 - 255) / np.sqrt(2), (code % 1021 - 510) / np.sqrt(6)], 1)


def color_lines(rgb):
    """Six components (each channel above or below the middle one), summed along rows, columns
    and both diagonals and divided by the root of the line length. Four arrays [6, lines]."""
    x = rgb.transpose(2, 0, 1)
    d = x - np.median(x, 0).astype(int)
    six = np.concatenate([d.clip(0), (-d).clip(0)]).reshape(6, -1)
    i, j = np.divmod(np.arange(512 * 512), 512)
    return [np.stack([np.bincount(line, v) for v in six]) / np.sqrt(np.bincount(line))
            for line in (i, j, i + j, i + 511 - j)]


def appearance(path):
    rgb = np.asarray(resized(path, 512), int)
    return edge_energy(resized(path, 1024)), chroma(rgb), color_lines(rgb)


def outside(points, low, high):
    """Largest distance of the points to the box [low, high]."""
    return np.linalg.norm(np.maximum(np.maximum(low - points, points - high), 0), axis=1).max()


# --------------------------------------------------------------------- factors of U
def edge_agreement(x, edges, scale):
    """eta: how far the squared excess coincides with luminance edges beyond chance."""
    a = (x ** 2).reshape(64, 4, 64, 4).sum((1, 3))
    b = edges ** 2
    norm = np.sqrt((a ** 2).sum() * ((b ** 2).sum() + scale ** 4))
    return np.clip(((a * b).sum() - a.sum() * b.mean()) / norm, 0, 1) if norm else 0.0


def shift_agreement(logs, x):
    """kappa: do successive changes of the log residual between shifted windows agree in sign?"""
    z = np.empty((128, 128))
    for v, (dx, dy) in enumerate(VIEWS):
        z[dy // 7::2, dx // 7::2] = logs[v]
    m = z[1:-1, 1:-1]
    a, b, c, d = m - z[1:-1, :-2], z[1:-1, 2:] - m, m - z[:-2, 1:-1], z[2:, 1:-1] - m
    cos = divide(2 * (a * b + c * d), a * a + b * b + c * c + d * d)
    weight = (x[3:255, 3:255] ** 2).reshape(126, 2, 126, 2).sum((1, 3))
    return np.clip((cos * weight).sum() / max((x ** 2).sum(), 1e-300), -1, 1)


# --------------------------------------------------------------------- body
class Body:
    """A: mean over all pairs (i, j) of clean references of sqrt(m_i^2 + a_i b_j), divided by
    its largest value on a reference that is left out."""

    def __init__(self, ref):
        self.ref = ref                                      # [n, 2] with the rows (U_i, T_i)
        self.scale = ref.max(0) - ref.mean(0)
        self.largest = max(self.pairs(np.delete(ref, i, 0), q) for i, q in enumerate(ref))

    def pairs(self, ref, q):
        x, y = ((q - ref) / self.scale).T
        m, a, b = np.maximum(np.maximum(x, y), 0), x.clip(0), (-y).clip(0)
        return np.sqrt(m[:, None] ** 2 + a[:, None] * b).mean()

    def __call__(self, q):
        return self.pairs(self.ref, q) / self.largest


# --------------------------------------------------------------------- multiplier and penalties
def top_pixels(g):
    """Pixels that can attain max(X, Z), their probabilities mu, and their DINOv3 token."""
    v = g.ravel()
    p = np.flatnonzero(v >= np.partition(v, -K)[-K])
    _, level, count = np.unique(v[p], return_inverse=True, return_counts=True)
    high = (np.cumsum(count) - len(p) + K).clip(0)
    low = (high - count).clip(0)
    y, x = np.divmod(p, 256)
    token = ((2 * y + 1) * 28 // 512 + 2) * 32 + (2 * x + 1) * 28 // 512 + 2
    return p, ((high ** 2 - low ** 2) / (count * K ** 2))[level], token


def multiplier(energy, mass):
    """B: fourth root of the energy per mass left when one token is removed in proportion to its energy."""
    total, rest = energy.sum(), 1 - mass
    if total == 0:
        return 0.0
    left = np.divide((total - energy).clip(0), rest, out=np.zeros_like(rest), where=rest > 1e-13)
    return (energy @ left / total) ** 0.25


def spatial_penalty(token, mass):
    """u = 1 / max(1, r), r the smallest radius of a square of tokens that holds most of the mass."""
    grid = np.bincount(token, mass, 1024).reshape(32, 32)
    s = np.pad(grid, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    at = np.arange(32)
    for r in range(32):
        a, b = (at - r).clip(0), (at + r + 1).clip(max=32)
        if (s[b][:, b] - s[b][:, a] - s[a][:, b] + s[a][:, a]).max() > mass.sum() * (0.5 + 1e-13):
            return 1 / max(1, r)


def optical_penalty(im, token):
    """v = (1 - C) / C if C > 1/2: C is the squared correlation of brightness and color ratios
    inside the cell of the token, close to 1 under a mere change of illumination."""
    y, x = divmod(int(token), 32)
    cell = np.asarray(im.crop((32 * x, 32 * y, 32 * x + 32, 32 * y + 32)), float)
    s = cell.reshape(8, 4, 8, 4, 3).mean((1, 3)).reshape(-1, 3) + 0.5
    w = 3 / (1 / s).sum(1)
    light, ratio = np.log(s).mean(1), np.log(s) - np.roll(np.log(s), -1, 1)
    if np.ptp(light) == 0 or not np.ptp(ratio, 0).any():
        return 1.0
    light = light - w @ light / w.sum()
    ratio = ratio - w @ ratio / w.sum()
    C = ((w * light @ ratio) ** 2).sum() / ((w * light ** 2).sum() * (w @ ratio ** 2).sum())
    return (1 - C) / C if C > 0.5 else 1.0


# --------------------------------------------------------------------- detector
class TARA:
    def __init__(self, dataset, category, dinov3, dinov2=None, seed=0, device="cuda"):
        self.residuals = Residuals(dataset, category, dinov2, seed, device)
        self.tokens = Tokens(dinov3, device)

    @torch.inference_mode()
    def fit(self, files):
        # Normal maps, their maximum H, and the references (U_i, T_i) of the body.
        r = self.residuals.fit(files)
        self.peaks = r.amax(2)                                                    # [n, 4 layers]
        normal = torch.cat([smooth(x.exp()) for x in log_mean(r).split(16)]).numpy()
        self.H = normal.max(0)
        excess = (normal - others_max(normal)).clip(0).astype(float)
        self.ref = np.stack([np.sqrt((excess ** 2).sum((1, 2))), [lift(g)[1] for g in normal]], 1)
        self.body = Body(self.ref)
        # DINOv3 bank and the template for absent parts.
        self.bank = self.tokens(files)
        mean = torch.cat([x.float().mean(1) for x in self.bank.split(16)])
        medoid = int((mean - mean.mean(0)).square().sum(1).argmin())
        self.template = self.bank[medoid].float()
        d = np.stack([self.to_template(x) for i, x in enumerate(self.bank) if i != medoid])
        self.absent = d.max(0), (d - others_max(d)).max()
        # Edges and colors.
        with ThreadPoolExecutor(8) as pool:
            edges, colors, lines = zip(*pool.map(appearance, files))
        edges = np.stack(edges)
        self.edge_scale = (edges - others_max(edges)).max()
        low, high = np.stack([c.min(0) for c in colors]), np.stack([c.max(0) for c in colors])
        scale = max(outside(c, a, b) for c, a, b in zip(colors, -others_max(-low), others_max(high)))
        self.box = low.min(0), high.max(0), scale if scale > 1e-12 else 1.0
        self.lines = []
        for x in map(np.stack, zip(*lines)):                                      # [n, 6, lines]
            slack = np.sqrt(((x - others_max(x)).clip(0) ** 2).sum(2)).max(0)
            self.lines.append((x.max(0), slack, (x > 0).mean(0)))

    def to_template(self, tokens):
        """Distance of every template token to its nearest token of one image."""
        return nearest(self.template, tokens)[1].cpu().numpy()

    @torch.inference_mode()
    def score(self, files):
        residuals, tokens = self.residuals(files), self.tokens(files)
        out = [self.one(*x) for x in zip(files, residuals, tokens)]
        return np.stack([y for y, _ in out]).astype(np.float32), np.array([s for _, s in out])

    def one(self, path, residuals, tokens):
        logs = log_mean(residuals)
        G = smooth(merge(logs, 896).exp()[None])[0].numpy()
        Y, T = lift(G)
        x = (G - self.H).clip(0).astype(float)
        edges, colors, lines = appearance(path)
        eta, kappa = edge_agreement(x, edges, self.edge_scale), shift_agreement(log_mean(residuals.double()), x)
        U = np.sqrt((x ** 2).sum() * (1 + eta) * (1 + kappa))
        A = self.body(np.array([U, T]))

        # Token energies: distance ratios H_t of DINOv3, layer agreement alpha of DINOv2.
        pixel, mu, token = top_pixels(G)
        at, token = np.unique(token, return_inverse=True)
        k, d = nearest(tokens[at].float(), self.bank.flatten(0, 1))
        r = nearest(self.bank.flatten(0, 1)[k].float(), self.bank.flatten(0, 1), k // 1024)[1]
        rho = nearest(self.bank.flatten(0, 1)[k].float(), tokens)[1]
        d, r, rho = (v.double().cpu().numpy() for v in (d, r, rho))
        r, rho = (np.where(v == 0, 2.0 ** -11, v) for v in (r, rho))
        ratio = np.maximum(d / r, d / rho) ** 2                                   # H_t^2
        above = (residuals[:, :, :, None] > self.peaks.T[:, None]).all(1).double().mean(2)
        alpha = merge(above.reshape(4, 64, 64), 256).numpy().ravel()[pixel]
        h = ratio[token]
        energy = np.bincount(token, mu * ((1 - alpha) * (h - 1).clip(0) ** 2 + alpha * h ** 2))
        mass = np.bincount(token, mu)
        B = multiplier(energy, mass)

        # Factor f from the two votes.
        f = B
        if 2 * (self.ref < [U, T]).all(1).sum() > len(self.ref):
            if B > 1:
                f = B * B
            else:
                worst = at[np.argmax(mass * (ratio - 1).clip(0) ** 2)]
                f = B * max(spatial_penalty(at, mass), optical_penalty(resized(path, 1024), worst))
        return Y, A * f + self.additive(tokens, colors, lines)

    def additive(self, tokens, colors, lines):
        """C_add: absent parts + color range + color along lines."""
        absent = (self.to_template(tokens) - self.absent[0]).max() / self.absent[1]
        low, high, scale = self.box
        color = outside(colors, low, high) / scale
        line = 0.0
        for x, (top, slack, frequency) in zip(lines, self.lines):
            e = (x - top).clip(0) ** 2
            height = divide((np.sqrt(e.sum(1)) - slack).clip(0), np.sqrt((top ** 2).sum(1)))
            line = max(line, (height * divide((e * frequency).sum(1), e.sum(1))).max())
        return max(absent - 1, 0) + max(color - 1, 0) + line
