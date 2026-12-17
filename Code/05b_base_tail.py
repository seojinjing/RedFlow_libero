"""base policy가 각 학습 chunk 관측에서 예측한 50-step action (model space)을 미리 계산.

RedFlow loss는 redirect 대상인 앞 K step에만 정의된다. 그런데 π0 action expert는 50-step horizon x 32차원을 한꺼번에 생성하므로
 - 앞 K x 7만 loss를 걸면 나머지 출력이 표류하고 (v1: 성공률 ~0),
 - 나머지를 기록된 '실제 미래'(5 step마다 재계획된 action을 이어 붙인 것)로 맞추면 앞 K step 정확도가 무너진다 (v2 quick test).
그래서 step K 이후 + padding 차원의 target은 base 자신의 예측으로 고정한다 (tail anchoring). 출력: checkpoint/<s>/base_tail.npy (N,H-K,32) fp16

사용 예 (container):  CUDA_VISIBLE_DEVICES=0 python 05b_base_tail.py --suite spatial
"""
import argparse, importlib.util, sys
import numpy as np, torch
sys.path.insert(0, "/workspace/RLinf")
spec = importlib.util.spec_from_file_location("t", "/workspace/Re_implementation/Code/train.py")
t = importlib.util.module_from_spec(spec); spec.loader.exec_module(t)

ap = argparse.ArgumentParser(); ap.add_argument("--suite", required=True); ap.add_argument("--batch", type=int, default=32)
args = ap.parse_args()
data = t.ChunkData(args.suite)
model = t.build_model(t.MODELS / t.SFT[args.suite]).cuda().eval()
H = model.action_horizon
out = np.zeros((data.n, H - t.K, model.action_dim), np.float16)
g = torch.Generator(device="cuda").manual_seed(0)
for s in range(0, data.n, args.batch):
    idx = np.arange(s, min(s + args.batch, data.n))
    env_obs, full, _, _, _ = data.batch(idx, H)
    obs, _ = t.to_model_inputs(model, env_obs, [full], H)
    with torch.no_grad():
        x = model.sample_actions(obs, num_steps=10, rng=g).float()
    out[idx] = x[:, t.K:].cpu().numpy().astype(np.float16)
    if s % (args.batch * 20) == 0:
        print(f"[{args.suite}] {s}/{data.n}", flush=True)
np.save(t.ROOT / "checkpoint" / args.suite / "base_tail.npy", out)
print(f"[{args.suite}] saved base_tail {out.shape}", flush=True)
