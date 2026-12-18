"""Actor-critic match judge: same inputs as cascade_router.models.SwitchPolicy, shared trunk, two heads."""
import torch
import torch.nn as nn

from cascade_router.models import SwitchPolicy


class ActorCritic(nn.Module):
    """features(s_t) -> trunk (ac_depth x [Linear(ac_width), ReLU]) -> actor: logit P(switch), critic: V(s_t).

    s_t = (context c, champion, challenger, scaled predictions, match index t, previous decision) -- exactly the
    features SwitchPolicy builds, including the router_state / router_state_fill options.
    forward() returns only the logit, so every cascade_router evaluation function (greedy_route, enumerate_paths,
    route_eval, ...) works on this model unchanged.
    """

    STATES, FILLS = SwitchPolicy.STATES, SwitchPolicy.FILLS

    def __init__(self, ctx_dim, n_heads=3, emb_dim=8, width=64, depth=2, n_steps=2, state="t_prev",
                 state_fill="real"):
        super().__init__()
        if state not in self.STATES:
            raise ValueError(f"unknown router_state {state!r}; expected one of {self.STATES}")
        if state_fill not in self.FILLS:
            raise ValueError(f"unknown router_state_fill {state_fill!r}; expected one of {self.FILLS}")
        if state_fill != "real" and state == "none":
            raise ValueError("router_state_fill needs a state to replace; router_state is 'none'")
        if depth < 1 or width < 1:
            raise ValueError(f"ac_depth and ac_width must be >= 1, got depth={depth} width={width}")
        self.state, self.state_fill = state, state_fill
        self.depth, self.width = depth, width
        self.id_emb = nn.Embedding(n_heads, emb_dim)
        extra = 0
        if state in ("t", "t_prev"):
            self.t_emb = nn.Embedding(n_steps, emb_dim)
            extra += emb_dim
        if state == "t_prev":
            self.prev_emb = nn.Embedding(3, emb_dim)
            extra += emb_dim
        layers, d = [], ctx_dim + 4 + 2 * emb_dim + extra
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        self.trunk = nn.Sequential(*layers)
        self.actor = nn.Linear(width, 1)
        self.critic = nn.Linear(width, 1)
        # small actor init -> p starts near 0.5 (as SwitchPolicy); critic starts at 0
        nn.init.normal_(self.actor.weight, std=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)

    def features(self, c, champ, chal, yhs, t, prev):
        yc = yhs.gather(1, champ[:, None])
        yx = yhs.gather(1, chal[:, None])
        f = [c, yc, yx, yx - yc, (yx - yc).abs(), self.id_emb(champ), self.id_emb(chal)]
        s = []
        if self.state in ("t", "t_prev"):
            s.append(self.t_emb(torch.full_like(champ, t - 1)))
        if self.state == "t_prev":
            s.append(self.prev_emb(prev))
        if s:
            s = torch.cat(s, 1)
            if self.state_fill == "zeros":
                s = torch.zeros_like(s)
            elif self.state_fill == "random":
                s = torch.randn_like(s)
            f.append(s)
        return torch.cat(f, 1)

    def forward_ac(self, c, champ, chal, yhs, t, prev):
        """-> (logit [N], value [N])"""
        h = self.trunk(self.features(c, champ, chal, yhs, t, prev))
        return self.actor(h).squeeze(1), self.critic(h).squeeze(1)

    def forward(self, c, champ, chal, yhs, t, prev):
        return self.forward_ac(c, champ, chal, yhs, t, prev)[0]
