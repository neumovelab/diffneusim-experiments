"""A1all: arm A's PPO (g1_ppo.PPO, A1c's code unchanged) with the speed switches B1all
had, so that "SAPO all-in = PPO all-in" can be read on equal terms. NOT bitwise with A1c: torch.compile and TF32 change the float
rounding, so the seeds are new draws, labelled all-in. Same task, config, clip, worlds (2,048 x 6), criterion and clock as A1c.
  ENV FUSION (C's F1 pattern, as B1all): the no-grad rollout step is cut around the engine's StepFn and the FK call (both eager) into
      torch.compile regions (fullgraph, dynamic=False; inductor's own cudagraphs off, our capture records the kernels):
        _act    the observer standardiser, the policy net, the action sample (its N(0, 1) drawn eagerly before, in A1c's order), its
                log-probability, the de-standardised value, the residual setpoint and the actuator gather
        _post   the time step, reward, terminations, the early-termination timer, the non-finite mask, the time-out, obs_phc of the
                reached state, the net's value there and the time-out bootstrap
        _reset_part / _obs_part   the masked reset (its joint noise and start frames drawn eagerly before, in A1c's order) and the
                re-observation of the reset worlds
        _vlast, _gae_core          the last value and GAE
  COMPILED NETS: the minibatch loss (the net's forward and PPO's loss, with the minibatch gather) is one compiled region; its backward
      is AOTAutograd's. The rollout's net calls are inside the regions above.
  COMPILED NS: Muon's Newton-Schulz (bf16) through torch.compile, as InstantMimic's own (rl/optimizers.py compiles it on CUDA).
  TF32: set by the runner (arm_a --all), process-wide.
Random draws stay eager and in A1c's order (per step: the action's N(0, 1), the reset noise, the start frames; per epoch the shuffle),
so no compiled region holds a random op. The captured iteration (PPO.capture) is used unchanged."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from . import g1_ppo as P
from . import g1_soft_env as G


class CompiledNSMuon(P.CapturableMuon):
    """CapturableMuon with its Newton-Schulz compiled (fullgraph, dynamic=False: one graph per matrix shape)."""

    def __init__(self, params, ns, **kw):
        super().__init__(params, **kw)
        self._ns = ns

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            lr, mom = g["lr"], g["momentum"]
            decay = 1.0 - lr * g["weight_decay"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                buf = st["momentum_buffer"]
                buf.lerp_(p.grad, 1.0 - mom)
                upd = p.grad.lerp(buf, mom) if g["nesterov"] else buf
                upd = self._ns(upd, g["ns_steps"], g["eps"])
                adj = lr * (0.2 * math.sqrt(max(p.shape[0], p.shape[1])))
                p.mul_(decay)
                p.add_(upd * (-adj))


class PPOAll(P.PPO):
    def __init__(self, env, cfg=P.CFG, seed=0, compile_env=True, compile_nets=True, compile_ns=True):
        super().__init__(env, cfg, seed)
        import torch._inductor.config as IC
        IC.fallback_random = True
        IC.triton.cudagraphs = False
        cc = lambda f: torch.compile(f, fullgraph=True, dynamic=False)  # noqa: E731
        ce = cc if compile_env else (lambda f: f)
        self._act_c, self._post_c, self._reset_c, self._obs_c = ce(self._act), ce(self._post), ce(self._reset_part), ce(self._obs_part)
        self._vlast_c, self._gae_c = ce(self._vlast), ce(self._gae_core)
        self._loss_c = cc(self._loss) if compile_nets else self._loss
        self._ns_c = cc(P.newton_schulz_bf16) if compile_ns else P.newton_schulz_bf16
        # the Muon is rebuilt over the same matrices before any step (its state is empty): only Newton-Schulz's call differs
        mu = self.opts[0]
        self.opts[0] = CompiledNSMuon(mu.param_groups[0]["params"], self._ns_c, lr=self.lr_t, **self.cfg["muon"])

    # ---- the rollout's regions (no grad)
    def _act(self, obs_raw, eps, t):
        e = self.env
        o = self.obs_rms(obs_raw)
        mean, log_std, v = self.model(o)
        a = mean + log_std.exp() * eps
        logp = P.gaussian_logp(a, mean, log_std)
        val = self.val_rms(v.unsqueeze(-1), inverse=True).squeeze(-1)
        ad = a.to(e.dt)
        t1 = (t + 1).clamp_max(e.m.T - 1)
        sp = torch.minimum(torch.maximum(e.m.joint_pos[t1].to(e.dt) + e.half * ad, e.lo), e.hi)
        return o, a, logp, val, ad, e.lm.ctrl(sp).to(e.dt).contiguous()

    def _post(self, xp, xq, xv, xa, q1, v1, ad, t, et):
        e, cfg = self.env, self.cfg
        t = (t + 1).clamp_max(e.m.T - 1)
        fr = dict(xpos=xp, xquat=xq, xvel=xv, xangvel=xa)
        r, _ = e.reward(fr, t)
        az, ao, ee = e.fails(fr, t)
        term = az | ao | ee
        if e.early:
            et = torch.where(r < G.ET_REWARD, et + 1, torch.zeros_like(et))
            term = term | (et >= G.ET_STEPS)
        tout = t >= e.m.T - 1
        nonfinite = ~torch.isfinite(q1).all(1) | ~torch.isfinite(v1).all(1)
        term = term | nonfinite
        toutf = (tout & ~term).float()
        nxt_obs = G.obs_phc(e.lm, e.tr, xp, xq, xv, xa, q1, v1, ad, e.ref((t + 1).clamp_max(e.m.T - 1))).float()
        _, _, v_next = self.model(self.obs_rms(nxt_obs))
        rew = r.float() + cfg["gamma"] * self.val_rms(v_next.unsqueeze(-1), inverse=True).squeeze(-1) * toutf
        return rew, term.float(), toutf, term | tout, nxt_obs, t, et

    def _reset_part(self, done, starts, noise, qpos, qvel, warm, a_prev, t, et):
        e = self.env
        qp, qv = e.m.state(starts)
        if noise is not None:
            qp = torch.cat([qp[:, :7], qp[:, 7:] + noise], -1)
        mk = done.view(-1, 1)
        return (torch.where(mk, qp.to(e.dt), qpos), torch.where(mk, qv.to(e.dt), qvel), torch.where(mk, torch.zeros_like(warm), warm),
                torch.where(mk, torch.zeros_like(a_prev), a_prev), torch.where(done, starts, t), torch.where(done, torch.zeros_like(et), et))

    def _obs_part(self, xp, xq, xv, xa, qpos, qvel, a_prev, t, done, nxt_obs):
        e = self.env
        o = G.obs_phc(e.lm, e.tr, xp, xq, xv, xa, qpos, qvel, a_prev, e.ref((t + 1).clamp_max(e.m.T - 1))).float()
        return torch.where(done.view(-1, 1), o, nxt_obs)

    def _vlast(self, obs):
        _, _, v = self.model(self.obs_rms(obs))
        return self.val_rms(v.unsqueeze(-1), inverse=True).squeeze(-1)

    def _gae_core(self, rew, term, tout, val, v_last):
        g, lam, R = self.cfg["gamma"], self.cfg["lam"], self.cfg["rollouts"]
        adv = []
        last = torch.zeros_like(v_last)
        for k in reversed(range(R)):
            nv = v_last if k == R - 1 else val[k + 1]
            nd = 1.0 - torch.maximum(term[k], tout[k])
            delta = rew[k] + g * nv * nd - val[k]
            last = delta + g * lam * nd * last
            adv.append(last)
        adv = torch.stack(adv[::-1])
        return adv, adv + val

    @torch.no_grad()
    def rollout(self):
        env, b, n, cfg = self.env, self.buf, self.env.n, self.cfg
        self.obs_rms.update(self.obs)
        for k in range(cfg["rollouts"]):
            eps = torch.randn(n, G.NU, generator=self.gen, device=self.dev)
            o, a, logp, val, ad, ctrl = self._act_c(self.obs, eps, env.t)
            b["obs"][k], b["act"][k], b["logp"][k], b["val"][k] = o, a, logp, val
            st = env.be.step(0, env.qpos, env.qvel, env.warm, ctrl, env.foot)
            rew, termf, toutf, done, nxt_obs, t, et = self._post_c(st["xpos"], st["xquat"], st["xvel"], st["xangvel"], st["qpos"],
                                                                   st["qvel"], ad, env.t, env.et_timer)
            b["rew"][k], b["term"][k], b["tout"][k] = rew, termf, toutf
            noise = cfg["reset_noise"] * torch.randn(n, G.NU, generator=self.gen, device=self.dev).to(env.dt) \
                if cfg["reset_noise"] > 0 else None
            starts = self._starts(n)
            env.qpos, env.qvel, env.warm, env.a_prev, env.t, env.et_timer = self._reset_c(done, starts, noise, st["qpos"], st["qvel"],
                                                                                         st["warm"], ad, t, et)
            env.frames = None
            fr = env.be.frames(env.qpos, env.qvel)
            self.obs = self._obs_c(fr["xpos"], fr["xquat"], fr["xvel"], fr["xangvel"], env.qpos, env.qvel, env.a_prev, env.t, done,
                                   nxt_obs)
        return self._vlast_c(self.obs)

    @torch.no_grad()
    def gae(self, v_last):
        b = self.buf
        return self._gae_c(b["rew"], b["term"], b["tout"], b["val"], v_last)

    # ---- the update: the minibatch loss compiled (forward + AOTAutograd backward)
    def _loss(self, obs, act, logp_old, adv, old_v, ret, i):
        cfg = self.cfg
        mean, log_std, v = self.model(obs[i])
        logp = P.gaussian_logp(act[i], mean, log_std)
        log_ratio = logp - logp_old[i]
        ratio = log_ratio.exp()
        kl = ((ratio - 1) - log_ratio).mean().detach()
        a = adv[i]
        pol = -torch.min(a * ratio, a * ratio.clamp(1 - cfg["ratio_clip"], 1 + cfg["ratio_clip"])).mean()
        ov = old_v[i]
        v_c = ov + (v - ov).clamp(-cfg["value_clip"], cfg["value_clip"])
        val = (ret[i] - v_c).square().mean()
        ent = (log_std + 0.5 * math.log(2 * math.pi * math.e)).sum(-1).mean()
        loss = pol + cfg["value_scale"] * val - cfg["entropy"] * ent
        return loss, kl, pol.detach(), val.detach()

    def update(self, adv, ret):
        cfg, b = self.cfg, self.buf
        self.val_rms.update(ret.reshape(-1, 1))
        N = adv.numel()
        flat = {k: v.reshape(N, *v.shape[2:]) for k, v in b.items()}
        adv_f, ret_n = adv.reshape(N), self.val_rms(ret.reshape(N, 1)).squeeze(-1)
        old_v_n = self.val_rms(flat["val"].reshape(N, 1)).squeeze(-1)
        mb = N // cfg["minibatches"]
        kls = []
        for ep in range(cfg["epochs"]):
            perm = torch.argsort(torch.rand(N, generator=self.gen, device=self.dev))
            ep_kl = []
            for j in range(cfg["minibatches"]):
                i = perm[j * mb:(j + 1) * mb]
                loss, kl, pol, val = self._loss_c(flat["obs"], flat["act"], flat["logp"], adv_f, old_v_n, ret_n, i)
                ep_kl.append(kl)
                for o in self.opts:
                    o.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg["grad_clip"])
                for o in self.opts:
                    o.step()
            kl = torch.stack(ep_kl).mean()
            kls.append(kl)
            lo, hi = cfg["lr_bounds"]
            th, fac = cfg["kl_threshold"], cfg["kl_factor"]
            new = torch.where(kl > 2.0 * th, (self.lr_t / fac).clamp_min(lo),
                              torch.where(kl < 0.5 * th, (self.lr_t * fac).clamp_max(hi), self.lr_t))
            self.lr_t.copy_(new)
            if self.lr_t.device.type != "cuda":                       # the CPU AdamW holds a float lr (tests only), as PPO.update
                for gr in self.opts[1].param_groups:
                    gr["lr"] = float(self.lr_t)
        self.stat_t = torch.stack([torch.stack(kls).mean(), self.lr_t, pol, val, self.model.log_std.detach().mean(),
                                   self.buf["rew"].mean(), self.buf["term"].mean()])
