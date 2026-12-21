import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture


class PrototypeBank:
    """Class-wise prototype bank supporting KMeans and adaptive GMM fitting.

    For each class, prototypes are estimated from the semantic representations
    of training images whose label for that class is *known positive*.
    GMM mode additionally stores the fitted covariance and mixing weights,
    and uses an adaptive fitting strategy to avoid singular covariance
    matrices under high-dimensional sparse supervision:
      1) component degradation: n_components <= n_samples / MIN_SAMPLES_PER_COMP
      2) adaptive regularization: reg_covar scaled by the feature variance
      3) iterative retry with stronger regularization / fewer components
      4) fallback to sample mean when the fit still fails
    """

    MIN_SAMPLES_PER_COMP = 8

    def __init__(self, num_classes, feat_dim, num_protos=3, method="kmeans", seed=42):
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.num_protos = num_protos
        self.method = method
        self.seed = seed
        self.means = np.zeros((num_classes, num_protos, feat_dim), dtype=np.float32)
        self.valid = np.zeros(num_classes, dtype=bool)
        self.n_samples = np.zeros(num_classes, dtype=np.int64)
        self.eff_components = np.zeros(num_classes, dtype=np.int64)
        self.covariances = {}
        self.weights = {}
        self.reg_values = {}

    def fit(self, class_features):
        """class_features: list (len C) of numpy arrays [n_c, d] (known positives)."""
        means = np.zeros_like(self.means)
        valid = np.zeros(self.num_classes, dtype=bool)
        eff = np.zeros(self.num_classes, dtype=np.int64)
        self.covariances, self.weights, self.reg_values = {}, {}, {}

        for c, X in enumerate(class_features):
            X = np.asarray(X, dtype=np.float32)
            self.n_samples[c] = len(X)
            if len(X) == 0:
                continue
            if self.method == "gmm":
                means[c], eff[c], info = self._fit_adaptive_gmm(X)
                valid[c] = True
                self.covariances[c] = info.get("covariances")
                self.weights[c] = info.get("weights")
                self.reg_values[c] = info.get("reg_covar", 0.0)
                eff[c] = info.get("n_components", 1)
            else:
                means[c], eff[c] = self._fit_kmeans(X)
                valid[c] = True
        self.means = means
        self.valid = valid
        self.eff_components = eff
        return self

    def _fit_kmeans(self, X):
        n = len(X)
        k = int(min(self.num_protos, max(1, n // self.MIN_SAMPLES_PER_COMP)))
        if k <= 1 or n <= 1:
            m = np.mean(X, axis=0, keepdims=True)
            out = np.zeros((self.num_protos, self.feat_dim), dtype=np.float32)
            out[:] = m
            return out, 1
        km = KMeans(n_clusters=k, n_init=10, random_state=self.seed)
        km.fit(X.astype(np.float64))
        centers = km.cluster_centers_.astype(np.float32)
        out = np.zeros((self.num_protos, self.feat_dim), dtype=np.float32)
        out[:k] = centers
        # fill unused slots with the global mean to avoid invalid prototypes
        out[k:] = np.mean(X, axis=0, keepdims=True)
        return out, k

    def _fit_adaptive_gmm(self, X):
        n, d = X.shape
        out = np.zeros((self.num_protos, d), dtype=np.float32)
        if n < 2:
            out[:] = np.mean(X, axis=0, keepdims=True)
            return out, 1, {"n_components": 1, "reg_covar": 0.0}

        mean = X.mean(axis=0, keepdims=True)
        mean_var = float(((X - mean) ** 2).sum(axis=1).mean() / d)
        k = int(min(self.num_protos, max(1, n // self.MIN_SAMPLES_PER_COMP)))
        reg = max(1e-3, 1e-2 * mean_var)
        last_err = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _attempt in range(4):
                try:
                    gmm = GaussianMixture(
                        n_components=k,
                        covariance_type="full",
                        reg_covar=reg,
                        max_iter=100,
                        n_init=1,
                        tol=1e-3,
                        random_state=self.seed,
                    )
                    gmm.fit(X.astype(np.float64))
                    if not np.isfinite(gmm.means_).all():
                        raise ValueError("non-finite means")
                    centers = gmm.means_.astype(np.float32)
                    out[:k] = centers
                    out[k:] = mean
                    info = {
                        "n_components": k,
                        "reg_covar": float(reg),
                        "weights": gmm.weights_.astype(np.float32),
                        "covariances": gmm.covariances_.astype(np.float32),
                        "converged": bool(gmm.converged_),
                        "n_iter": int(gmm.n_iter_),
                    }
                    return out, k, info
                except Exception as e:  # singular covariance / numerical issues
                    last_err = e
                    if k > 1:
                        k -= 1
                    reg *= 10.0
        # final fallback: replicate class mean
        out[:] = mean
        return out, 1, {"n_components": 1, "reg_covar": float(reg), "fallback": True, "err": str(last_err)}

    def save(self, path):
        payload = {
            "means": self.means,
            "valid": self.valid,
            "n_samples": self.n_samples,
            "eff_components": self.eff_components,
            "reg_values": np.array([self.reg_values.get(c, 0.0) for c in range(self.num_classes)]),
            "method": np.array(self.method),
            "num_protos": self.num_protos,
        }
        np.savez_compressed(path, **payload)

    @staticmethod
    def load(path):
        data = np.load(path, allow_pickle=True)
        bank = PrototypeBank(
            num_classes=data["means"].shape[0],
            feat_dim=data["means"].shape[2],
            num_protos=int(data["num_protos"]),
            method=str(data["method"]),
        )
        bank.means = data["means"]
        bank.valid = data["valid"]
        bank.n_samples = data["n_samples"]
        bank.eff_components = data["eff_components"]
        bank.reg_values = {i: float(v) for i, v in enumerate(data["reg_values"])}
        return bank
