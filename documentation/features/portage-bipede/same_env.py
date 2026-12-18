"""Same states, same actions, trained policy + noise: do both environments answer the same?

Usage: same_env.py WEIGHTS.npz. Needs RSL-RL's tensordict.
"""
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(R / "lessons/02-biped-walking"), str(R / "documentation/features/choix-pile/b")]
import torch, ppo, biped_env as be, biped_warp as bw, warp as wp
N=1024
be.start_gpu(); L=be.BipedEnv(N,seed=1); 
P=bw.WarpBiped(N,2); wp.set_stream(P.stream)
pol=ppo.load_policy(Path(sys.argv[1]),17,6).cuda()
import mujoco_warp as mjw
gap=[];ends=0;bad=0;fin=0
Lw,Pw=wp.to_torch(L.data.qacc_warmstart),wp.to_torch(P.d.qacc_warmstart)
obs=L.reset()
for t in range(1500):
    P.qpos.copy_(L.positions);P.qvel.copy_(L.speeds);Pw.copy_(Lw);P.fall_counter.copy_(L.falling_steps);P.episode_length_buf.copy_(L.steps)
    with torch.no_grad(): a=pol.noisy_action(obs)[0]
    o2,r2,d2,_=P.step(a); obs,r,f,to,fo=L.step(a)
    e=f|to; ends+=int(e.sum()); bad+=int((e!=d2.bool()).sum()); gap.append((r-r2).abs().max().item())
    k=~e&~d2.bool(); fin=max(fin,(fo[k]-obs[k]).abs().max().item()); 
g=torch.tensor(gap); print(f"{1500*N:,} actions, {ends} ends, different ends {bad}, reward gap: median of the largest {g.median():.1e}, largest {g.max():.1e}; final_obs-obs {fin}")
print(L.take_counts())
