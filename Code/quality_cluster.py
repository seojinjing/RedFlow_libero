"""Execution context + action quality estimation + HDBSCAN clustering + corrective target.

논문 (RedFlow, Sec 3.2-3.3, Algorithm 1, Table 7/8). t 는 action chunk 인덱스 (chunk = K=5 env step).
  (7)  p_bar_t = mean_{j in [max(0,t-W), min(N-1,t+W)]} p_j                   (GRM progress box filter, W 단위 = chunk)
  (8)  f_t = [ q_t_norm ; beta * p_bar_t_norm ]                                (StandardScaler 후 progress 열에 beta 곱)
  (9)  A_hat_t = p_bar_{min(t+W,N-1)} - p_bar_{max(t-W,0)} + b * (2*1[y=1] - 1)
       label: A_hat > 0 positive, < 0 negative, = 0 neutral
  HDBSCAN: task별로 모든 chunk의 f_t 를 clustering (min_cluster_size=15, min_samples=5), -1 = outlier
  (10) C+_c = {i in C_c : A_hat_i > 0},  alpha_i = softmax(A_hat_i / kappa),  a*_t = sum alpha_i a_i
       negative chunk 이고 outlier 아님 & C+_c 비어있지 않음 -> correctable (c_t = 1), 아니면 suppression만

proprioception q_t: LIBERO state 8차원 = eef pos(3) + axis-angle(3) + gripper(2).
  논문 Table 8 state_dim=7 (gripper 제외) 에 맞춰 eef pos(3) + quaternion(4, w>=0 정규화) 로 7차원 구성.

하이퍼파라미터: Spatial/Object/Goal W=10 b=0.15, Long W=20 b=0.25, K=5, beta=5.0, kappa=1.0

입력 : Re_implementation/Data/<suite>/selected.json, episodes/<ep>.npz, Result/<suite>/Progress/<ep>.json
출력 : Re_implementation/Result/<suite>/Quality/<ep>.csv       chunk별 progress, A_hat, label, cluster, correctable
       Re_implementation/Result/<suite>/Clusters/task_XX.png   논문 Fig.3 형식 (context 3D PCA / 선택 cluster / action-space corrective target)
       Re_implementation/Result/<suite>/summary.json           label/cluster/coverage 통계
       Re_implementation/checkpoint/<suite>/chunks.npz              학습 테이블 (06 단계 입력)

사용 예 (host, CPU만 사용)
  python quality_cluster.py --suites spatial object goal long
"""
import os
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("REDFLOW_ROOT", Path.home() / "Desktop/RedFlow/Re_implementation"))
K = 5
HP = {"spatial": (10, 0.15), "object": (10, 0.15), "goal": (10, 0.15), "long": (20, 0.25),
      "90": (10, 0.15)}  # (W, b); "90" = LIBERO-Recovery libero_90 (논문 값 없음, S/O/G 값 사용)


def box_mean(p, W):
    cs = np.concatenate([[0.0], np.cumsum(p)])
    t = np.arange(len(p))
    lo, hi = np.maximum(0, t - W), np.minimum(len(p) - 1, t + W) + 1
    return (cs[hi] - cs[lo]) / (hi - lo)


def axis_angle_to_quat(r):
    ang = np.linalg.norm(r, axis=-1, keepdims=True)
    axis = np.where(ang > 1e-8, r / np.maximum(ang, 1e-8), np.array([1.0, 0, 0]))
    q = np.concatenate([np.cos(ang / 2), axis * np.sin(ang / 2)], -1)        # (w, x, y, z)
    return np.where(q[..., :1] < 0, -q, q)


def episode_chunks(ep, z, prog, W, b):
    act, st = z["action"], z["state"]
    T = len(act)
    N = (T + K - 1) // K
    p = np.asarray(prog["progress"][:N], dtype=np.float64)                    # chunk 시작 관측의 progress
    pb = box_mean(p, W)
    t = np.arange(N)
    y = bool(z["success"])
    delta = pb[np.minimum(t + W, N - 1)] - pb[np.maximum(t - W, 0)]
    A = delta + b * (1.0 if y else -1.0)
    chunks = np.stack([np.concatenate([act[K * i:K * i + K], np.repeat(act[-1:], max(0, K * i + K - T), 0)])
                       for i in t]).astype(np.float32)                        # (N, K, 7), 마지막 chunk 부족분은 마지막 action 반복
    s = st[K * t]                                                              # chunk 시작 관측의 state
    q7 = np.concatenate([s[:, :3], axis_angle_to_quat(s[:, 3:6])], -1)
    return pd.DataFrame(dict(ep=ep, chunk=t, frame=K * t, frame_end=np.minimum(K * t + K, T) - 1,
                             p_raw=p, p_bar=pb, delta=delta, outcome=b * (1 if y else -1), A_hat=A,
                             label=np.where(A > 0, "positive", np.where(A < 0, "negative", "neutral")),
                             success=y)), chunks, q7


def _cluster_colors(n):
    import matplotlib.pyplot as plt
    base = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors) + list(plt.get_cmap("tab20c").colors)
    if n <= len(base):
        return base[:n]
    return [plt.get_cmap("hsv")(i / n) for i in range(n)]


def plot_task(path, X, df, acts, targets, title, kappa=1.0):
    """논문 Fig.3 형식.
    (a) execution context (q~, beta*p_bar) 3D PCA, cluster별 색, positive ○ / negative × / outlier 회색
    (b) 선택 cluster (positive와 correctable negative가 모두 많은 cluster) 의 context 2D PCA
    (c) 같은 cluster의 action chunk (K x 7 펼침) 2D PCA: positive ○ (크기 ∝ softmax(A_hat/kappa) 가중치), negative ×,
        corrective target a* ⊙ (과녁), 대표 negative -> a* 점선 화살표"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    POS, NEG, TGT = "#1f77b4", "#d62728", "#ff7f0e"
    cl, A_hat = df.cluster.values, df.A_hat.values
    pos, neg, corr = A_hat > 0, A_hat < 0, df.correctable.values
    fig = plt.figure(figsize=(17, 5.6))

    # (a) 3D PCA of execution context
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    Z3 = PCA(3).fit_transform(X) if len(X) > 3 else np.zeros((len(X), 3))
    ids = [c for c in np.unique(cl) if c >= 0]
    cols = dict(zip(ids, _cluster_colors(len(ids))))
    o = cl < 0
    ax.scatter(*Z3[o & pos].T, s=10, marker="o", facecolors="none", edgecolors="0.7", lw=0.5)
    ax.scatter(*Z3[o & neg].T, s=10, marker="x", c="0.7", lw=0.6)
    for c in ids:
        m = cl == c
        ax.scatter(*Z3[m & pos].T, s=12, marker="o", facecolors="none", edgecolors=[cols[c]], lw=0.8)
        ax.scatter(*Z3[m & neg].T, s=14, marker="x", c=[cols[c]], lw=0.9)
    ax.set_title("(a) Execution-context clusters (3D PCA)\ncolor = cluster, gray = outlier", fontsize=9)
    ax.set_xlabel("PC1"), ax.set_ylabel("PC2"), ax.set_zlabel("PC3")
    ax.tick_params(labelsize=6)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], ls="", marker="o", mfc="none", mec="k", label=f"positive ({pos.sum()})"),
                       Line2D([], [], ls="", marker="x", c="k", label=f"negative ({neg.sum()})"),
                       Line2D([], [], ls="", marker="o", mfc="none", mec="0.7", label=f"outlier ({o.sum()})")],
              fontsize=7, loc="upper left")

    # 선택 cluster: positive와 correctable negative가 모두 많은 cluster (min(#pos, #corr) 최대, 동률이면 합)
    cand = [(min(int((pos & (cl == c)).sum()), int((corr & (cl == c)).sum())), int((cl == c).sum()), c) for c in ids]
    cand = [x for x in cand if x[0] > 0]
    ax2, ax3 = fig.add_subplot(1, 3, 2), fig.add_subplot(1, 3, 3)
    if not cand:
        for a_ in (ax2, ax3):
            a_.text(0.5, 0.5, "correctable negative 없음", ha="center", va="center", transform=a_.transAxes)
    else:
        c = max(cand)[2]
        m = cl == c
        mp, mn = m & pos, m & neg
        # (b) context 2D PCA (선택 cluster 중심 보기: 전체는 연하게)
        Z2 = PCA(2).fit_transform(X)
        ax2.scatter(*Z2[~m].T, s=5, c="0.88")
        ax2.scatter(*Z2[mp].T, s=26, marker="o", facecolors="none", edgecolors=POS, lw=1.0, label=f"positive ({mp.sum()})")
        ax2.scatter(*Z2[mn].T, s=30, marker="x", c=NEG, lw=1.2, label=f"negative ({mn.sum()})")
        pad = 0.15 * (np.ptp(Z2[m], 0) + 1e-3)
        ax2.set_xlim(Z2[m, 0].min() - pad[0], Z2[m, 0].max() + pad[0])
        ax2.set_ylim(Z2[m, 1].min() - pad[1], Z2[m, 1].max() + pad[1])
        pb = df.p_bar.values[m]
        ax2.set_title(f"(b) Selected cluster C{c} in context space\n(progress {pb.min():.2f}~{pb.max():.2f}, gray = other chunks)",
                      fontsize=9)
        ax2.set_xlabel("context PC1"), ax2.set_ylabel("context PC2"), ax2.legend(fontsize=7)

        # (c) action space PCA: positive, negative, corrective target
        F = acts[m].reshape(m.sum(), -1)
        tgt = targets[mn][0].reshape(1, -1)
        pca = PCA(2).fit(np.concatenate([F, tgt]))
        Fa, Ta = pca.transform(F), pca.transform(tgt)[0]
        pp, nn = pos[m], neg[m]
        al = np.exp((A_hat[mp] - A_hat[mp].max()) / kappa)
        al = al / al.sum()
        ax3.scatter(*Fa[pp].T, s=20 + 400 * al / al.max() * 0.5, marker="o", facecolors="none", edgecolors=POS, lw=1.0,
                    label="positive chunk (size ∝ weight α)")
        ax3.scatter(*Fa[nn].T, s=34, marker="x", c=NEG, lw=1.3, label="negative chunk")
        ax3.scatter(*Ta, s=260, marker="o", facecolors="none", edgecolors=TGT, lw=2.0, zorder=5)
        ax3.scatter(*Ta, s=30, marker="o", c=TGT, zorder=6, label="corrective target a*")
        j = np.argmin(A_hat[mn])                                              # 가장 나쁜 negative 예시
        ax3.annotate("", xy=Ta, xytext=Fa[nn][j], arrowprops=dict(arrowstyle="->", ls="--", color="0.3", lw=1.0))
        ax3.set_title(f"(c) Corrective-target construction (action space, C{c})\n"
                      f"a* = Σ softmax(Â/κ)·a over {mp.sum()} positives, applied to {mn.sum()} negatives", fontsize=9)
        ax3.set_xlabel("action PC1"), ax3.set_ylabel("action PC2"), ax3.legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=["spatial", "object", "goal", "long"])
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--min-cluster-size", type=int, default=15)
    ap.add_argument("--min-samples", type=int, default=5)
    args = ap.parse_args()

    for suite in args.suites:
        W, b = HP[suite]
        data, res = ROOT / "Data" / suite, ROOT / "Result" / suite
        (res / "Quality").mkdir(parents=True, exist_ok=True)
        (res / "Clusters").mkdir(parents=True, exist_ok=True)
        sel = json.load(open(data / "selected.json"))

        dfs, acts, q7s = [], [], []
        for e in sel["episodes"]:
            pp = res / "Progress" / f"{e['ep']}.json"
            if not pp.exists():
                print(f"[{suite}] {e['ep']}: progress 없음 -> 건너뜀")
                continue
            z = np.load(data / "episodes" / f"{e['ep']}.npz")
            df, ch, q7 = episode_chunks(e["ep"], z, json.load(open(pp)), W, b)
            df["task_id"] = e["task_id"]
            dfs.append(df), acts.append(ch), q7s.append(q7)
        df = pd.concat(dfs, ignore_index=True)
        A = np.concatenate(acts)
        Q = np.concatenate(q7s)
        df["cluster"] = -1
        df["correctable"] = False
        target = np.zeros_like(A)

        stats = {}
        for tid in sorted(df.task_id.unique()):
            idx = np.where(df.task_id.values == tid)[0]
            X = StandardScaler().fit_transform(np.concatenate([Q[idx], df.p_bar.values[idx, None]], 1))
            X[:, -1] *= args.beta
            cl = HDBSCAN(min_cluster_size=args.min_cluster_size, min_samples=args.min_samples).fit_predict(X)
            df.loc[idx, "cluster"] = cl
            Ah = df.A_hat.values
            for c in np.unique(cl[cl >= 0]):
                mem = idx[cl == c]
                pos = mem[Ah[mem] > 0]
                neg = mem[Ah[mem] < 0]
                if len(pos) == 0 or len(neg) == 0:
                    continue
                a = np.exp((Ah[pos] - Ah[pos].max()) / args.kappa)
                alpha = a / a.sum()
                target[neg] = np.tensordot(alpha, A[pos], axes=1)          # quality-weighted centroid
                df.loc[neg, "correctable"] = True
            sub = df.iloc[idx]
            nneg = (sub.label == "negative").sum()
            stats[int(tid)] = dict(task=sel["tasks"][tid], chunks=len(idx), n_clusters=int(cl.max() + 1),
                                   outlier=float((cl < 0).mean()), positive=int((sub.label == "positive").sum()),
                                   negative=int(nneg), correctable=int(sub.correctable.sum()),
                                   coverage=float(sub.correctable.sum() / max(nneg, 1)))
            plot_task(res / "Clusters" / f"task_{tid:02d}.png", X, sub, A[idx], target[idx],
                      f"{suite} task {tid}: {sel['tasks'][tid]} | clusters={cl.max() + 1}, "
                      f"outlier={np.mean(cl < 0):.0%}, W={W}, b={b}", kappa=args.kappa)

        df["w"] = 1.0 / (1.0 + np.exp(-df.A_hat.values / 3.0))                # w_t = sigmoid(A_hat / T_w), T_w=3 (참고용)
        for ep, g in df.groupby("ep"):
            g.drop(columns=["ep"]).assign(W=W, b=b, K=K).to_csv(res / "Quality" / f"{ep}.csv", index=False)

        out = ROOT / "checkpoint" / suite
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "chunks.npz", ep=df.ep.values.astype(str), chunk=df.chunk.values, frame=df.frame.values,
                 task_id=df.task_id.values, A_hat=df.A_hat.values.astype(np.float32),
                 cluster=df.cluster.values, correctable=df.correctable.values,
                 action=A, target=target.astype(np.float32))
        lab = df.label.value_counts().to_dict()
        summary = dict(suite=suite, W=W, b=b, K=K, beta=args.beta, kappa=args.kappa,
                       min_cluster_size=args.min_cluster_size, min_samples=args.min_samples,
                       episodes=int(df.ep.nunique()), chunks=len(df), labels=lab,
                       correctable=int(df.correctable.sum()),
                       coverage=float(df.correctable.sum() / max(lab.get("negative", 0), 1)),
                       outlier=float((df.cluster < 0).mean()), per_task=stats)
        json.dump(summary, open(res / "summary.json", "w"), indent=1, ensure_ascii=False)
        print(f"[{suite}] chunks={len(df)} labels={lab} correctable={summary['correctable']} "
              f"coverage={summary['coverage']:.2f} outlier={summary['outlier']:.2f}", flush=True)


if __name__ == "__main__":
    main()
