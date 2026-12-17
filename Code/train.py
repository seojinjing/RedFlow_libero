"""RedFlow offline post-training (Quality-Guided Action Redirection) for pi0 on LIBERO — PyTorch / RLinf.

논문 Sec 3.3, Eq. (11)-(18), Algorithm 1, Table 7. chunk 단위 (K=5) 데이터는 04 단계의 checkpoint/<suite>/chunks.npz.

  x_n = (1-n) a + n x1,  u_n = x1 - a,  n ~ U(0,1)              (openpi 규약: x_t = t*noise + (1-t)*a)
  x0_hat = x_n - n v_theta(x_n, n, o, l)
  w_t   = sigmoid(A_hat_t / T_w)                                  (11)
  L_att = w_t ||v - u||^2                                         (12)
  e_t   = ||x0_hat - a_t||^2                                      (13)
  L_sup = 1[A_hat<0] lambda_sup (1-w_t) max(0, m - e_t)           (14)
  m_{k+1} = (1-rho) m_k + rho s_m mean_{B_k} stopgrad(e_t)        (15)  optimizer step마다 1번 갱신
  L_cor = c_t lambda_cor (1-w_t) ||x0_hat - a*_t||^2              (16)
  L = L_att + L_sup + L_cor                                       (18)

구현 메모
  - action chunk a_t 는 K=5 step (RLinf가 실행하는 chunk). pi0 action horizon(50) 중 앞 K step에만 loss 적용.
    (a_t, a*_t 는 openpi 입력 변환(delta + 정규화)을 거친 모델 action 공간에서 계산, 실제 7차원만 사용)
  - ||.||^2 는 K x 7 원소 평균 (L_att, e_t, L_cor 모두 같은 스케일)
  - 학습 파라미터: action expert (gemma_300m + action/state/time projection). VLM(PaliGemma)은 고정.
    (piRL/RLinf PPO 설정의 train_expert_only=True 와 동일. 24GB A5000 1장에 맞춤)
    trainable 파라미터는 fp32 master copy로 AdamW 업데이트 후 bf16 모델에 복사.
  - 논문에 값이 없는 것: rho(margin 이동평균 계수)=0.1, m_0 = s_m * (첫 optimizer step의 e 평균)

사용 예 (컨테이너, GPU 1장)
  CUDA_VISIBLE_DEVICES=0 python train.py --suite goal
  CUDA_VISIBLE_DEVICES=0 python train.py --suite goal --max-steps 5 --dry-run   # 동작 확인
"""
import os
import argparse
import json
import math
import shutil
import time
from pathlib import Path

import sys
sys.path.insert(0, "/workspace/RLinf")
import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = Path(os.environ.get("REDFLOW_ROOT", "/workspace/Re_implementation"))
MODELS = Path("/workspace/ckpt/Basepolicy")
SFT = {"spatial": "RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT", "object": "RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT",
       "goal": "RLinf-Pi0-LIBERO-Spatial-Object-Goal-SFT", "long": "RLinf-Pi0-LIBERO-Long-SFT"}
LAMBDA = {"spatial": 0.3, "object": 0.3, "goal": 0.3, "long": 0.1}          # lambda_sup = lambda_cor (Table 7)
K, D = 5, 7


def build_model(model_path):
    from rlinf.models.embodiment.openpi import get_model
    cfg = OmegaConf.load("/workspace/RLinf/examples/embodiment/config/model/pi0.yaml")
    cfg.model_path = str(model_path)
    cfg.num_action_chunks = K
    cfg.openpi.task = "eval"
    return get_model(cfg)


class ChunkData:
    """chunks.npz + episode npz -> (env_obs batch, action chunk, target chunk, A_hat, correctable)."""

    def __init__(self, suite):
        z = np.load(ROOT / "checkpoint" / suite / "chunks.npz")
        self.ep, self.frame = z["ep"], z["frame"]
        self.A_hat = z["A_hat"].astype(np.float32)
        self.corr = z["correctable"].astype(bool)
        self.action, self.target = z["action"], z["target"]
        tail = ROOT / "checkpoint" / suite / "base_tail.npy"                         # 05b 결과 (없으면 None: 05b 실행용)
        self.tail = np.load(tail).astype(np.float32) if tail.exists() else None
        self.eps = {}
        self.fidx = np.zeros(len(self.ep), np.int64)                           # chunk -> episode 내 저장 frame 위치
        for ep in np.unique(self.ep):
            e = np.load(ROOT / "Data" / suite / "episodes" / f"{ep}.npz")
            rows = np.where(self.ep == ep)[0]
            fr = np.unique(self.frame[rows])                                      # chunk 시작 frame만 메모리에 (1,536개 대응)
            self.fidx[rows] = np.searchsorted(fr, self.frame[rows])
            self.eps[ep] = dict(main=e["main"][fr], wrist=e["wrist"][fr], state=e["state"][fr], task=str(e["task"]),
                                action=e["action"].astype(np.float32))
        self.n = len(self.ep)

    def future(self, i, H):
        """episode에 기록된 실제 action a[f:f+H] (끝에서 넘치면 마지막 action 반복) -> (H,7)"""
        acts = self.eps[self.ep[i]]["action"]
        f = int(self.frame[i])
        seg = acts[f:f + H]
        return np.concatenate([seg, np.repeat(seg[-1:], H - len(seg), 0)], 0)

    def batch(self, idx, H):
        main, wrist, state, task = [], [], [], []
        for i in idx:
            e = self.eps[self.ep[i]]
            f = int(self.fidx[i])
            main.append(e["main"][f]), wrist.append(e["wrist"][f]), state.append(e["state"][f]), task.append(e["task"])
        env_obs = dict(main_images=torch.from_numpy(np.stack(main)), wrist_images=torch.from_numpy(np.stack(wrist)),
                       states=torch.from_numpy(np.stack(state)), task_descriptions=task)
        full = np.stack([self.future(i, H) for i in idx])                    # (B,H,7) 기록된 전체 horizon
        full[:, :K] = self.action[idx]
        full_tgt = full.copy()
        full_tgt[:, :K] = self.target[idx]                                     # 앞 K step만 corrective target
        self.last_idx = idx
        return env_obs, full, full_tgt, self.A_hat[idx], self.corr[idx]


def to_model_inputs(model, env_obs, chunks_list, H):
    """env obs + env-space action chunks -> Observation, [model-space action (B,H,32) for each chunk set]."""
    from rlinf.models.embodiment.openpi.transforms.env import repack_env_obs
    rep = repack_env_obs(model.config_name, env_obs, select_state=model._select_configured_state)
    outs = []
    processed = None
    for full in chunks_list:                                                  # (B,H,7) env-space
        r = dict(rep)
        r["actions"] = torch.from_numpy(full.astype(np.float32))
        processed = model.input_transform(r, transpose=False)
        outs.append(processed.pop("actions").float())
    obs = model._observation_dict_to_device(processed)
    return obs, outs


def redflow_losses(model, obs, a, a_star, A_hat, corr, margin, args):
    """Returns total loss (mean over batch), stats, detached e_t."""
    from rlinf.models.embodiment.openpi.modules import model as om
    dev = a.device
    B, H = a.shape[:2]
    observation = om.preprocess_observation(obs, train=False)
    observation = om._observation_to_dtype(observation, model.embed_dtype)
    noise = torch.randn_like(a)
    if args.loss == "author":                                                     # 저자 코드: openpi 기본 Beta(1.5,1)
        n = torch.distributions.Beta(1.5, 1.0).sample((B,)).to(dev) * 0.999 + 0.001
    else:
        n = (torch.rand(B, device=dev) * 0.999 + 0.001)                           # n ~ U(0,1)
    nn_ = n[:, None, None]
    x_n = nn_ * noise + (1 - nn_) * a
    u = noise - a

    # VLM(prefix)은 고정이므로 KV cache를 no_grad로 만들고 action expert(suffix)만 그래프에 둠
    # (RLinf Pi0RL._build_prefix_cache_for_actor 와 같은 방식, 메모리 절약)
    with torch.no_grad():
        _, prefix_mask, kv_cache = model.build_prefix_cache(observation)
    suffix_out = model.run_suffix(observation, x_n, n, kv_cache, prefix_mask)
    v = model.velocity_from_suffix(suffix_out).float()

    if args.loss == "author":
        # RedFlow 공개 코드 (src/openpi/models/pi0_redflow.py _redflow_loss_components) 그대로:
        #   err = mean_dim (x0_hat - a)^2  [B,H] (50 step x 32 dim 전체), r = sigmoid(A/T)
        #   pos = r*err, neg = gamma*(1-r)*relu(margin - err) (모든 chunk, 1[A<0] 없음, 고정 margin),
        #   pull = lambda*c*(1-r)*mean_dim (x0_hat - a*)^2, loss = mean_{B,H}
        x0 = x_n - nn_ * v
        err = ((x0 - a) ** 2).mean(-1)
        r = torch.sigmoid(A_hat / args.T_w)[:, None]
        pos = r * err
        negl = args.lam_sup * (1 - r) * torch.clamp(margin - err, min=0)
        pull = args.lam_cor * corr.float()[:, None] * (1 - r) * ((x0 - a_star) ** 2).mean(-1)
        loss = (pos + negl + pull).mean()
        e = err.mean(1)
        stats = dict(L_att=pos.mean().item(), L_sup=negl.mean().item(), L_cor=pull.mean().item(),
                     fm=((v - u) ** 2).mean().item(), e=e.mean().item(),
                     e_K7=((x0 - a)[:, :K, :D] ** 2).mean().item())
        return loss, stats, e.detach()

    sl =(slice(None), slice(0, K), slice(0, D))                                  # 앞 K step, 실제 7차원
    # L_att: base SFT와 같은 전체 horizon x 32차원 flow matching (target: 앞 K step=기록 action, 이후=base 예측 tail. 05b 참고)
    fm = ((v - u) ** 2).mean((1, 2))
    x0 = x_n - nn_ * v
    e = ((x0 - a)[sl] ** 2).mean((1, 2))
    w = torch.sigmoid(A_hat / args.T_w)
    neg = (A_hat < 0).float()
    L_att = args.att_coef * w * fm
    L_sup = neg * args.lam_sup * (1 - w) * torch.clamp(margin - e, min=0)
    L_cor = corr.float() * args.lam_cor * (1 - w) * ((x0 - a_star)[sl] ** 2).mean((1, 2))
    loss = (L_att + L_sup + L_cor).mean()
    stats = dict(L_att=L_att.mean().item(), L_sup=L_sup.mean().item(), L_cor=L_cor.mean().item(),
                 fm=fm.mean().item(), e=e.mean().item())
    return loss, stats, e.detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True, choices=list(SFT))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--global-batch", type=int, default=128)
    ap.add_argument("--micro-batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1, help="linear warmup (전체 step 비율, >=1이면 step 수). 없으면 첫 Adam step이 정책을 망가뜨림")
    ap.add_argument("--min-lr-ratio", type=float, default=0.1, help="warmup 후 cosine decay 최종 lr 비율")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--T-w", dest="T_w", type=float, default=3.0)
    ap.add_argument("--att-coef", type=float, default=1.0)
    ap.add_argument("--lam-sup", type=float, default=None)
    ap.add_argument("--lam-cor", type=float, default=None)
    ap.add_argument("--s-m", dest="s_m", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=0.1)
    ap.add_argument("--loss", choices=["paper", "author"], default="paper",
                    help="paper: 논문 식 (11)-(16) 구현 (v4). author: 공개 코드 loss (고정 margin, 50 step x 32 dim, 모든 chunk, "
                         "tail anchoring 없음, n~Beta(1.5,1))")
    ap.add_argument("--fixed-margin", type=float, default=1.0, help="--loss author 의 margin_scale (공개 코드 기본 1.0)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=0, help="N epoch마다 중간 가중치 저장 (out/epochN), 0=끔")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="저장 없이 몇 step만 실행")
    args = ap.parse_args()
    args.lam_sup = LAMBDA[args.suite] if args.lam_sup is None else args.lam_sup
    args.lam_cor = LAMBDA[args.suite] if args.lam_cor is None else args.lam_cor
    out = Path(args.out or ROOT / "checkpoint" / args.suite)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")

    data = ChunkData(args.suite)
    sft_path = MODELS / SFT[args.suite]
    model = build_model(sft_path).to(dev)
    model.freeze_vlm()                                                          # SigLIP + gemma expert-0 고정
    model.train()
    model.img.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    master = [p.detach().float().clone().requires_grad_(True) for p in params]
    opt = torch.optim.AdamW(master, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
    H = model.action_horizon
    accum = args.global_batch // args.micro_batch
    steps_per_epoch = max(1, data.n // args.global_batch)
    total = steps_per_epoch * args.epochs if args.max_steps is None else args.max_steps
    print(f"[{args.suite}] chunks={data.n} trainable={sum(p.numel() for p in params) / 1e6:.1f}M "
          f"global_batch={args.global_batch} (micro {args.micro_batch} x {accum}) steps/epoch={steps_per_epoch} "
          f"total_steps={total} lam_sup={args.lam_sup} lam_cor={args.lam_cor}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    wu = int(args.warmup if args.warmup >= 1 else round(args.warmup * total))
    def lr_lambda(i):
        if i < wu:
            return (i + 1) / (wu + 1)
        prog = (i - wu) / max(1, total - wu)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    print(f"[{args.suite}] lr schedule: warmup {wu} steps -> cosine to {args.min_lr_ratio}x", flush=True)
    log = open(out / "train_log.jsonl", "w") if not args.dry_run else None
    json.dump(vars(args) | dict(chunks=data.n, steps_per_epoch=steps_per_epoch, total_steps=total,
                                sft=str(sft_path)), open(out / "train_args.json", "w"), indent=1) \
        if not args.dry_run else None

    margin = args.fixed_margin if args.loss == "author" else None
    step, t0 = 0, time.time()
    rng = np.random.default_rng(args.seed)
    while step < total:
        perm = rng.permutation(data.n)
        for s in range(steps_per_epoch):
            if step >= total:
                break
            gidx = perm[s * args.global_batch:(s + 1) * args.global_batch]
            for p in params:
                p.grad = None
            agg, es = {}, []
            m_now = margin if margin is not None else float("inf")
            for mi in range(accum):
                idx = gidx[mi * args.micro_batch:(mi + 1) * args.micro_batch]
                env_obs, act, tgt, A_hat, corr = data.batch(idx, H)
                obs, (a, a_star) = to_model_inputs(model, env_obs, [act, tgt], H)
                if args.loss == "paper":                                        # author: 기록된 50 step 그대로 (pad 차원 0)
                    tail = torch.from_numpy(data.tail[idx])                      # step K 이후 + padding 차원: base 예측으로 고정
                    a[:, K:], a_star[:, K:] = tail, tail
                A_t = torch.from_numpy(A_hat).to(dev)
                c_t = torch.from_numpy(corr).to(dev)
                if margin is None:                                              # m_0: 첫 step은 e 통계만 수집
                    with torch.no_grad():
                        _, _, e0 = redflow_losses(model, obs, a.to(dev), a_star.to(dev), A_t, c_t, 0.0, args)
                    es.append(e0)
                    continue
                loss, st, e = redflow_losses(model, obs, a.to(dev), a_star.to(dev), A_t, c_t, m_now, args)
                (loss / accum).backward()
                es.append(e)
                for k, v in st.items():
                    agg[k] = agg.get(k, 0.0) + v / accum
            e_bar = torch.cat(es).mean().item()
            if margin is None:
                margin = args.s_m * e_bar
                print(f"[{args.suite}] init margin m0 = {margin:.4f}", flush=True)
                continue
            for p, mp in zip(params, master):
                mp.grad = p.grad.float() if p.grad is not None else torch.zeros_like(mp)
            gn = torch.nn.utils.clip_grad_norm_(master, args.clip).item()
            opt.step()
            sched.step()
            with torch.no_grad():
                for p, mp in zip(params, master):
                    p.copy_(mp.to(p.dtype))
            if args.loss == "paper":
                margin = (1 - args.rho) * margin + args.rho * args.s_m * e_bar       # (15)
            step += 1
            rec = dict(step=step, epoch=step / steps_per_epoch, margin_used=m_now, margin_next=margin,
                       grad_norm=gn, lr=sched.get_last_lr()[0], sec=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 1e9, **agg)
            if log:
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if step % 10 == 0 or step == 1 or args.dry_run:
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()),
                      flush=True)
        ep = step // steps_per_epoch
        if args.save_every and not args.dry_run and step < total and ep % args.save_every == 0:
            mid = out / f"epoch{ep}"
            mid.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, mid / "full_weights.pt")
            shutil.copytree(sft_path / "physical-intelligence", mid / "physical-intelligence", dirs_exist_ok=True)
            print(f"[{args.suite}] saved -> {mid}", flush=True)

    if args.dry_run:
        print("dry-run done", flush=True)
        return
    final = out / "final"
    final.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, final / "full_weights.pt")
    shutil.copytree(sft_path / "physical-intelligence", final / "physical-intelligence", dirs_exist_ok=True)
    print(f"[{args.suite}] saved -> {final}  ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
