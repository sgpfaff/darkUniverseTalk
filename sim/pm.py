"""Minimal GPU particle-mesh N-body code for the outreach movies (torch).

Units: comoving positions x in Mpc/h, time in 1/H0, momentum p = a^2 dx/dt.
Equations (flat matter + Lambda, no radiation after the start):
    dx/dt = p / a^2,    dp/dt = -grad(phi),    lap(phi) = 1.5 Om delta / a
Kick-drift-kick in the scale factor a with exact time integrals
    kick  = ∫ da / (a E(a)),      drift = ∫ da / (a^3 E(a)).
Initial conditions: Zel'dovich displacements from a Gaussian field with a given linear P(k).
Force: CIC deposit on an Ng^3 mesh, CIC-window deconvolution, spectral gradient, CIC interpolation.
"""
import numpy as np
import torch
from scipy.integrate import quad, solve_ivp


class Cosmo:
    def __init__(self, Om, OL=None):
        self.Om = Om
        self.OL = 1.0 - Om if OL is None else OL

    def E(self, a):
        return np.sqrt(self.Om / a**3 + self.OL + (1 - self.Om - self.OL) / a**2)

    def kick(self, a0, a1):
        return quad(lambda a: 1.0 / (a * self.E(a)), a0, a1)[0]

    def drift(self, a0, a1):
        return quad(lambda a: 1.0 / (a**3 * self.E(a)), a0, a1)[0]

    def time(self, a):   # cosmic time in 1/H0
        return quad(lambda x: 1.0 / (x * self.E(x)), 1e-8, a)[0]

    def growth(self, a_out, a_init=None):
        """Linear growing mode D(a) (matter era D=a at early times) and f = dlnD/dlna."""
        def rhs(lna, y):
            a = np.exp(lna); D, dD = y   # derivatives wrt ln a
            E2 = self.E(a)**2
            dlnE = 0.5 * (-3 * self.Om / a**3 - 2 * (1 - self.Om - self.OL) / a**2) / E2
            return [dD, -(2 + dlnE) * dD + 1.5 * self.Om / (a**3 * E2) * D]
        a_out = np.atleast_1d(np.asarray(a_out, dtype=float))
        if a_init is None: a_init = min(1e-4, a_out.min() / 10)
        sol = solve_ivp(rhs, [np.log(a_init), np.log(max(a_out.max(), a_init * 1.0001))], [a_init, a_init],
                        t_eval=np.log(np.sort(a_out)), rtol=1e-8, atol=1e-12)
        order = np.argsort(a_out)
        D = np.empty_like(a_out, dtype=float); f = np.empty_like(D)
        D[order] = sol.y[0]; f[order] = sol.y[1] / sol.y[0]
        return D, f


def kgrid(n, L, device, rfft=True):
    """Broadcastable wave-vector components (no full 3D copies: saves GPU memory on big meshes)."""
    k1 = 2 * np.pi * torch.fft.fftfreq(n, d=L / n, device=device)
    kz = 2 * np.pi * torch.fft.rfftfreq(n, d=L / n, device=device) if rfft else k1
    return k1[:, None, None], k1[None, :, None], kz[None, None, :]


def gaussian_ic(n, L, pk_fn, seed, device, a_start, cosmo, delta_scale_fn=None):
    """Zel'dovich particles on an n^3 lattice. pk_fn(k [h/Mpc]) -> P [(Mpc/h)^3] at a_start.
    delta_scale_fn(k) optionally rescales the same white-noise realisation (matched phases)."""
    g = torch.Generator(device=device).manual_seed(seed)
    w = torch.randn((n, n, n), generator=g, device=device, dtype=torch.float32)
    wk = torch.fft.rfftn(w)
    kx, ky, kz = kgrid(n, L, device)
    k2 = kx**2 + ky**2 + kz**2
    k = torch.sqrt(k2)
    kk = k.clamp(min=1e-12).cpu().numpy()
    amp = np.sqrt(pk_fn(kk) * n**3 / L**3)
    if delta_scale_fn is not None:
        amp = amp * delta_scale_fn(kk)
    dk = wk * torch.as_tensor(amp, device=device, dtype=torch.float32)
    dk[0, 0, 0] = 0
    k2[0, 0, 0] = 1
    psi = [torch.fft.irfftn(1j * kc * dk / k2, s=(n, n, n)) for kc in (kx, ky, kz)]
    q = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) * (L / n)
    qx, qy, qz = torch.meshgrid(q, q, q, indexing='ij')
    disp = torch.stack([p.reshape(-1) for p in psi], 1)
    x = torch.stack([qx.reshape(-1), qy.reshape(-1), qz.reshape(-1)], 1) + disp
    D, f = cosmo.growth([a_start])
    p = disp * float(a_start**2 * f[0] * cosmo.E(a_start))
    return torch.remainder(x, L), p


def cic_paint(x, ng, L):
    """Mass-assignment (cloud in cell) of unit-mass particles -> density contrast on ng^3."""
    h = L / ng
    u = x / h - 0.5
    i0 = torch.floor(u)
    d = u - i0
    i0 = i0.long()
    rho = torch.zeros(ng**3, device=x.device, dtype=torch.float32)
    for ox in (0, 1):
        wx = d[:, 0] if ox else 1 - d[:, 0]
        ix = (i0[:, 0] + ox) % ng
        for oy in (0, 1):
            wy = d[:, 1] if oy else 1 - d[:, 1]
            iy = (i0[:, 1] + oy) % ng
            for oz in (0, 1):
                wz = d[:, 2] if oz else 1 - d[:, 2]
                iz = (i0[:, 2] + oz) % ng
                rho.index_add_(0, (ix * ng + iy) * ng + iz, wx * wy * wz)
    rho = rho.view(ng, ng, ng)
    return rho / (x.shape[0] / ng**3) - 1.0


def cic_read(field, x, L):
    ng = field.shape[0]; h = L / ng
    u = x / h - 0.5
    i0 = torch.floor(u); d = u - i0; i0 = i0.long()
    flat = field.reshape(-1)
    out = torch.zeros(x.shape[0], device=x.device, dtype=torch.float32)
    for ox in (0, 1):
        wx = d[:, 0] if ox else 1 - d[:, 0]
        ix = (i0[:, 0] + ox) % ng
        for oy in (0, 1):
            wy = d[:, 1] if oy else 1 - d[:, 1]
            iy = (i0[:, 1] + oy) % ng
            for oz in (0, 1):
                wz = d[:, 2] if oz else 1 - d[:, 2]
                iz = (i0[:, 2] + oz) % ng
                out += wx * wy * wz * flat[(ix * ng + iy) * ng + iz]
    return out


class PM:
    def __init__(self, ng, L, cosmo, device):
        self.ng, self.L, self.cosmo, self.dev = ng, L, cosmo, device
        kx, ky, kz = kgrid(ng, L, device)
        k2 = kx**2 + ky**2 + kz**2
        h = L / ng
        sinc = lambda t: torch.where(t.abs() < 1e-6, torch.ones_like(t), torch.sin(t) / t)
        w = (sinc(kx * h / 2) * sinc(ky * h / 2) * sinc(kz * h / 2))**2   # CIC window
        k2[0, 0, 0] = 1
        self.kvec = (kx, ky, kz)
        # no CIC-window deconvolution: it boosts mesh-scale modes by up to ~200x and seeds spurious growth
        # of discreteness noise, which matters for the tiny-amplitude no-dark-matter run
        self.green = 1.0 / k2
        self.green[0, 0, 0] = 0
        del k2, w

    def accel(self, x, a):
        delta = cic_paint(x, self.ng, self.L)
        dk = torch.fft.rfftn(delta)
        dk.mul_(self.green).mul_(1.5 * self.cosmo.Om / a)   # in place: big meshes are close to the GPU memory limit
        acc = []
        for kc in self.kvec:   # g = -grad(phi), phi_k = -pref dk / k^2  ->  g_k = i k pref dk / k^2
            gx = torch.fft.irfftn(dk * (1j * kc), s=(self.ng,) * 3)
            acc.append(cic_read(gx, x, self.L)); del gx
        del dk
        return torch.stack(acc, 1), delta

    def run(self, x, p, a_steps, callback=None):
        """KDK through the scale-factor grid a_steps; callback(i, a, x, delta) after each step."""
        c = self.cosmo
        g, delta = self.accel(x, a_steps[0])
        if callback: callback(0, a_steps[0], x, delta)
        for i in range(len(a_steps) - 1):
            a0, a1 = a_steps[i], a_steps[i + 1]; am = np.sqrt(a0 * a1)
            p += g * c.kick(a0, am)
            x = torch.remainder(x + p * c.drift(a0, a1), self.L)
            g, delta = self.accel(x, a1)
            p += g * c.kick(am, a1)
            if callback: callback(i + 1, a1, x, delta)
        return x, p


def power_spectrum(delta, L, nbins=30):
    ng = delta.shape[0]
    dk = torch.fft.rfftn(delta)
    kx, ky, kz = kgrid(ng, L, delta.device)
    k = torch.sqrt(kx**2 + ky**2 + kz**2).reshape(-1)
    pk = (dk.abs()**2).reshape(-1) * L**3 / ng**6
    edges = np.geomspace(2 * np.pi / L, np.pi * ng / L, nbins + 1)
    kb, pb = [], []
    kn, pn = k.cpu().numpy(), pk.cpu().numpy()
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (kn >= lo) & (kn < hi)
        if m.sum():
            kb.append(kn[m].mean()); pb.append(pn[m].mean())
    return np.array(kb), np.array(pb)
