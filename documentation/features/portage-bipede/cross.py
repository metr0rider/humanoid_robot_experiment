"""Swap the parts: which of the environment and the PPO explains the gap? Needs RSL-RL.

Usage: cross.py rsl|ours proto|lesson SEED OUTPUT_FOLDER

A measurement script of step 4 (2026-12-17, see ../portage-bipede.md), kept as
it was run; not part of the lessons, nor maintained. It trains for 20 M steps,
1 024 robots, with the settings used with RSL-RL:
- rsl: the PPO of RSL-RL; ours: the PPO of lessons/02-biped-walking/ppo.py;
- proto: the environment of the prototype, choix-pile/b/biped_warp.py;
  lesson: lessons/02-biped-walking/biped_env.py, as it was at step 4 (the time
  limit counted as a failure).
It writes OUTPUT_FOLDER/<rsl|ours>_<proto|lesson>_<SEED>.csv, one line per
update, without a header: steps done, mean reward per action, mean noise of
the actions. The table of step 4 is the mean of the second column over the
last 10 lines.
"""
import sys, types, contextlib, io
from pathlib import Path
R = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(R / "lessons/02-biped-walking"), str(R / "documentation/features/choix-pile/b")]
import torch, ppo, biped_env as be, biped_warp as bw
from tensordict import TensorDict
algo, envname, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); N=1024
torch.manual_seed(seed)
if envname=="lesson":
    be.start_gpu(); env=be.BipedEnv(N,seed=seed)
else: env=bw.WarpBiped(N,seed)
out=open(f"{sys.argv[4]}/{algo}_{envname}_{seed}.csv","w",buffering=1)
acc=[]
if algo=="ours":
    if envname=="proto":
        class W:
            num_envs,obs_dim,action_dim=N,17,6
            def reset(s): return env.get_observations()["policy"]
            def step(s,a):
                o,r,d,_=env.step(a); d=d.bool(); o=o["policy"]
                return o,r,d,torch.zeros_like(d),o   # value after an end is ignored: failed
        e=W()
    else: e=env
    st=ppo.Settings(gamma=.99,entropy_weight=.005,reward_scale=1.,max_change=float("inf"))
    ppo.train(e,st,20_000_000,seed,lambda n: out.write(f"{n['steps']},{n['mean_reward']:.4f},{n['noise']:.3f}\n"))
else:
    from rsl_rl.runners import OnPolicyRunner
    if envname=="lesson":
        class V:
            num_envs,num_actions,device,max_episode_length,cfg=N,6,"cuda:0",800,{}
            episode_length_buf=env.steps
            def __init__(s): s.o=env.reset()
            def get_observations(s): return TensorDict({"policy":s.o},batch_size=[N])
            def step(s,a):
                s.o,r,f,t,_=env.step(a); return s.get_observations(),r,(f|t).long(),{}
        v=V()
    else: v=env
    base=v.step
    def step(a):
        x=base(a); acc.append(x[1].mean()); return x
    v.step=step
    a=types.SimpleNamespace(rollout=64,epochs=5,num_envs=N,minibatch=8192,gamma=.99,gae_lambda=.95,learning_rate=3e-4)
    run=OnPolicyRunner(v,bw.train_cfg(a),log_dir=None,device="cuda:0")
    for u in range(305):
        acc.clear()
        with contextlib.redirect_stdout(io.StringIO()): run.learn(num_learning_iterations=1)
        sd=run.alg.get_policy().state_dict(); ls=[v2 for k,v2 in sd.items() if "std" in k]
        out.write(f"{(u+1)*65536},{torch.stack(acc).mean().item():.4f},{ls[0].exp().mean().item():.3f}\n")
