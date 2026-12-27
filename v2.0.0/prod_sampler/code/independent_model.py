"""Independent normalized model and t density, from the independent implementation. No pilot output code."""
from env import *
import math,hashlib
from scipy.special import gammaln, logsumexp, softmax
from scipy.stats import dirichlet, lognorm, norm
from scipy.optimize import minimize
SAMPLES_DIR=D/'realdata_k1_samples'
LOG2PI = math.log(2.0 * math.pi)
SRC_MU0 = np.array([130.0, 280.0, 1900.0], dtype=np.float64)
SRC_SG0 = np.array([15.0, 30.0, 100.0], dtype=np.float64)

def load_sample_ages(short_name: str) -> tuple[str, np.ndarray]:
    matches = sorted(SAMPLES_DIR.glob(f"*__{short_name}.csv"))
    assert len(matches) == 1, f"Expected 1 match for {short_name}, got {matches}"
    p = matches[0]
    ages = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or not s[0].isdigit():
            continue
        try:
            ages.append(float(s.split(",")[0]))
        except ValueError:
            pass
    return p.stem, np.asarray(ages, dtype=np.float64)


def get_boot_ages(short_name: str, b: int) -> np.ndarray:
    full_name, raw = load_sample_ages(short_name)
    if b < 0:
        return raw
    seed = int(hashlib.sha1(f"{full_name}:{b}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng(seed).choice(raw, size=len(raw), replace=True)


class ExactNormalizedPosterior:
    """Independent formulation in z = [alr1, alr2, z_mu1..3, z_sig1..3] in R^8."""

    def __init__(self, ages: np.ndarray, u: float, v: float):
        self.uniq_ages, counts = np.unique(ages, return_counts=True)
        self.counts = counts.astype(np.float64)
        self.n = len(ages)
        self.mu_c = SRC_MU0 * (1.0 + u)
        self.mu_s = SRC_MU0 * 0.10
        sg_c = SRC_SG0 * (1.0 + v)
        sg_s = SRC_SG0 * 0.20
        log_var = np.log1p((sg_s / sg_c) ** 2)
        self.ln_tau = np.sqrt(log_var)
        self.ln_loc = np.log(sg_c) - 0.5 * log_var
        self.z_cut_mu1 = (170.0 - self.mu_c[0]) / self.mu_s[0]
        self.z_cut_mu3 = (900.0 - self.mu_c[2]) / self.mu_s[2]

    def to_z(self, w, mu, sig) -> np.ndarray:
        w = np.asarray(w, dtype=np.float64)
        mu = np.asarray(mu, dtype=np.float64)
        sig = np.asarray(sig, dtype=np.float64)
        return np.concatenate([
            np.log(w[:2] / w[2]),
            (mu - self.mu_c) / self.mu_s,
            (np.log(sig) - self.ln_loc) / self.ln_tau,
        ])

    def to_phys(self, z: np.ndarray):
        z = np.atleast_2d(z)
        logits = np.column_stack([z[:, :2], np.zeros(len(z))])
        w = softmax(logits, axis=1)
        mu = self.mu_c + z[:, 2:5] * self.mu_s
        sig = np.exp(self.ln_loc + z[:, 5:8] * self.ln_tau)
        return w, mu, sig

    def log_prior_and_lik(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = np.atleast_2d(z)
        logits = np.column_stack([z[:, :2], np.zeros(len(z))])
        log_w = logits - logsumexp(logits, axis=1, keepdims=True)
        # Normalized prior on R^8: Dirichlet(1,1,1) * Jacobian(w1*w2*w3) * N(0,I_6)
        lp = math.log(2.0) - 3.0 * LOG2PI + log_w.sum(axis=1) - 0.5 * np.sum(z[:, 2:] ** 2, axis=1)
        mu = self.mu_c + z[:, 2:5] * self.mu_s
        log_sig = self.ln_loc + z[:, 5:8] * self.ln_tau
        inv_sig = np.exp(-log_sig)
        # (M, 3, U)
        diff = (self.uniq_ages[None, None, :] - mu[:, :, None]) * inv_sig[:, :, None]
        comp = (log_w - log_sig - 0.5 * LOG2PI)[:, :, None] - 0.5 * (diff ** 2)
        ll_per_uniq = logsumexp(comp, axis=1)  # (M, U)
        ll = ll_per_uniq @ self.counts
        ll = np.where(np.isfinite(ll), ll, -np.inf)
        return lp, ll

    def neg_log_post_and_grad(self, z1d: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.array([z1d[0], z1d[1], 0.0], dtype=np.float64)
        log_w = logits - logsumexp(logits)
        w = np.exp(log_w)
        mu = self.mu_c + z1d[2:5] * self.mu_s
        log_sig = self.ln_loc + z1d[5:8] * self.ln_tau
        inv_sig = np.exp(-log_sig)
        lp = math.log(2.0) - 3.0 * LOG2PI + log_w.sum() - 0.5 * float(np.dot(z1d[2:], z1d[2:]))
        diff = (self.uniq_ages[None, :] - mu[:, None]) * inv_sig[:, None]
        comp = (log_w - log_sig - 0.5 * LOG2PI)[:, None] - 0.5 * (diff ** 2)
        ll_u = logsumexp(comp, axis=0)
        ll = float(np.dot(ll_u, self.counts))
        resp = np.exp(comp - ll_u[None, :]) * self.counts[None, :]  # (3, U)
        grad = np.empty(8, dtype=np.float64)
        grad[:2] = resp[:2].sum(axis=1) + 1.0 - (self.n + 3.0) * w[:2]
        grad[2:5] = -z1d[2:5] + self.mu_s * inv_sig * np.sum(diff * resp, axis=1)
        grad[5:8] = -z1d[5:8] + self.ln_tau * np.sum((diff ** 2 - 1.0) * resp, axis=1)
        return -(lp + ll), -grad

    def verify_against_scipy(self):
        rng = np.random.default_rng(20261225)
        z = rng.normal(size=(10, 8))
        w, mu, sig = self.to_phys(z)
        lp, ll = self.log_prior_and_lik(z)
        for i in range(10):
            # Physical prior * Jacobian to z
            lp_phys = (
                dirichlet.logpdf(w[i], [1.0, 1.0, 1.0])
                + norm.logpdf(mu[i], loc=self.mu_c, scale=self.mu_s).sum()
                + lognorm.logpdf(sig[i], s=self.ln_tau, scale=np.exp(self.ln_loc)).sum()
            )
            jac = np.log(w[i]).sum() + np.log(self.mu_s).sum() + np.log(sig[i] * self.ln_tau).sum()
            assert abs(lp[i] - (lp_phys + jac)) < 1e-12
            # Physical mixture likelihood
            mix = (
                w[i, 0] * norm.pdf(self.uniq_ages, mu[i, 0], sig[i, 0])
                + w[i, 1] * norm.pdf(self.uniq_ages, mu[i, 1], sig[i, 1])
                + w[i, 2] * norm.pdf(self.uniq_ages, mu[i, 2], sig[i, 2])
            )
            ll_ref = float(np.dot(np.log(mix), self.counts))
            assert abs(ll[i] - ll_ref) < 1e-11


def region_bounds_and_mask(post: ExactNormalizedPosterior, reg: str):
    """Regions: A (mu1<170, mu3<900), B (mu1>=170, mu3>=900), C (mu1<170, mu3>=900), D (mu1>=170, mu3<900)."""
    c1, c3 = post.z_cut_mu1, post.z_cut_mu3
    eps = 1e-7
    bnds = [(-14.0, 14.0)] * 2 + [(-15.0, 15.0)] * 3 + [(-8.0, 8.0)] * 3
    if reg in ("A", "C"):
        bnds[2] = (-15.0, c1 - eps)
    else:
        bnds[2] = (c1 + eps, 15.0)
    if reg in ("A", "D"):
        bnds[4] = (-15.0, c3 - eps)
    else:
        bnds[4] = (c3 + eps, 15.0)

    def mask_fn(z: np.ndarray) -> np.ndarray:
        m1 = (z[:, 2] < c1) if reg in ("A", "C") else (z[:, 2] >= c1)
        m3 = (z[:, 4] < c3) if reg in ("A", "D") else (z[:, 4] >= c3)
        return m1 & m3

    return bnds, mask_fn


def student_t_mixture_draw_and_logpdf(
    rng: np.random.Generator,
    n: int,
    locs: np.ndarray,
    chol_list: np.ndarray,
    inv_chol_list: np.ndarray,
    log_det_list: np.ndarray,
    weights: np.ndarray,
    dfs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    K_comp, d = locs.shape
    comp_idx = rng.choice(K_comp, size=n, p=weights)
    z = np.empty((n, d), dtype=np.float64)
    for k in range(K_comp):
        sel = comp_idx == k
        m = int(sel.sum())
        if m == 0:
            continue
        df = dfs[k]
        g = rng.standard_normal((m, d))
        chi = rng.chisquare(df, size=(m, 1))
        z[sel] = locs[k] + (g / np.sqrt(chi / df)) @ chol_list[k].T

    log_parts = np.empty((K_comp, n), dtype=np.float64)
    for k in range(K_comp):
        df = dfs[k]
        const = (
            math.log(weights[k])
            + gammaln(0.5 * (df + d))
            - gammaln(0.5 * df)
            - 0.5 * d * math.log(df * math.pi)
            - log_det_list[k]
        )
        u = (z - locs[k]) @ inv_chol_list[k].T
        r2 = np.sum(u * u, axis=1)
        log_parts[k] = const - 0.5 * (df + d) * np.log1p(r2 / df)
    return z, logsumexp(log_parts, axis=0)


