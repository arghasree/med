import torch


class CBAsymLoss:
    """Per-sample class-balanced asymmetric loss around tau (days).

    ASSUMED DEFINITION -- if the project's Stage A loss differs, replace __init__/__call__
    with it; everything else only needs `loss(yhat [N], y [N]) -> [N]`.

        L_i = w(y_i) * |yhat_i - y_i| * (omega if yhat_i is on the wrong side of tau else 1)
        w   = inverse class frequency (preterm = y < tau), preterm additionally x R,
              rescaled so the mean weight over the fitting set is 1.
    """

    def __init__(self, y_fit, tau=259.0, omega=1.5, R=1.5):
        y = torch.as_tensor(y_fit).detach().cpu().double()
        pre = y < tau
        n = len(y)
        n_pre = max(int(pre.sum()), 1)
        n_term = max(n - int(pre.sum()), 1)
        w_pre = R * n / (2 * n_pre)
        w_term = n / (2 * n_term)
        mean_w = (w_pre * n_pre + w_term * n_term) / (n_pre + n_term)
        self.w_pre, self.w_term = w_pre / mean_w, w_term / mean_w
        self.tau, self.omega = float(tau), float(omega)

    def __call__(self, yhat, y):
        pre = y < self.tau
        w = self.w_term + (self.w_pre - self.w_term) * pre.to(yhat.dtype)
        cross = ((yhat < self.tau) != pre).to(yhat.dtype)
        return w * (1 + (self.omega - 1) * cross) * (yhat - y).abs()
