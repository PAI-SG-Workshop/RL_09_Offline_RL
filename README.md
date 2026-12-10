# WG-RL-09 Offline_RL

> Reinforcement-learning working group (Statera-Workshop) · Book:  · Environments: FrozenLake, HalfCheetah, MountainCar, MountainCarContinuous

Model-free and model-based offline RL.

Model information in this README is generated from the working-group model list (Excel); each pseudocode block is copied from the header of its code file.

## Models

| ID | Algorithm | Parent → change | Code (one file per environment) | Status | WikiDocs | Book |
|---|---|---|---|---|---|---|
| J01 | BCQ | F10 → generative model keeps actions near the data | [HalfCheetah](HalfCheetah/J01_BCQ.py)<br>[MountainCarContinuous](MountainCarContinuous/J01_BCQ.py) | Planned | J-01 | V30 06_08 |
| J02 | Discrete BCQ | J01 → action-probability threshold | [FrozenLake](FrozenLake/J02_Discrete_BCQ.py)<br>[MountainCar](MountainCar/J02_Discrete_BCQ.py) | Planned | J-02 | V30 06_08 |
| J03 | CQL | F12 → conservative penalty on out-of-data actions | [HalfCheetah](HalfCheetah/J03_CQL.py)<br>[MountainCarContinuous](MountainCarContinuous/J03_CQL.py) | Planned | J-03 | V30 06_08 |
| J04 | CRR | F09 → advantage-weighted policy regression | [HalfCheetah](HalfCheetah/J04_CRR.py)<br>[MountainCarContinuous](MountainCarContinuous/J04_CRR.py) | Planned | J-04 | V30 06_08 |
| J05 | EDAC | F12 → Q ensemble with diversification | [HalfCheetah](HalfCheetah/J05_EDAC.py)<br>[MountainCarContinuous](MountainCarContinuous/J05_EDAC.py) | Planned | J-05 | V30 06_08 |
| J06 | MCQ | F12 → pseudo targets for out-of-distribution actions | [HalfCheetah](HalfCheetah/J06_MCQ.py)<br>[MountainCarContinuous](MountainCarContinuous/J06_MCQ.py) | Planned | J-06 | V30 06_08 |
| J07 | PLAS | J01 → policy in a VAE latent action space | [HalfCheetah](HalfCheetah/J07_PLAS.py)<br>[MountainCarContinuous](MountainCarContinuous/J07_PLAS.py) | Planned | J-07 | V30 06_08 |
| J08 | PRDC | F10 → distance-to-dataset regularization | [HalfCheetah](HalfCheetah/J08_PRDC.py)<br>[MountainCarContinuous](MountainCarContinuous/J08_PRDC.py) | Planned | J-08 | V30 06_08 |
| J09 | IQL (Implicit Q-Learning) | F12 → expectile regression inside the data | [HalfCheetah](HalfCheetah/J09_IQL.py)<br>[MountainCarContinuous](MountainCarContinuous/J09_IQL.py) | Planned | N-09 | V30 06_08 |
| K01 | BREMEN | W01 → model ensemble + behavior-regularized TRPO | planned: MountainCarCont, HalfCheetah | Planned | K-09 | V30 06_09 |
| K02 | COMBO | J03 → model rollouts + conservative regularization | planned: MountainCarCont, HalfCheetah | Planned | K-10 | V30 06_09 |
| K03 | MAPLE | K06 → adaptive policy with a context encoder | planned: MountainCarCont, HalfCheetah | Planned | K-11 | V30 06_09 |
| K04 | MOBILE | K06 → penalize model-Bellman inconsistency | planned: MountainCarCont, HalfCheetah | Planned | K-12 | V30 06_09 |
| K05 | MOOSE | J01 → VAE reconstruction error for OOD detection | planned: MountainCarCont, HalfCheetah | Planned | K-13 | V30 06_09 |
| K06 | MOPO | W01 + F12 → uncertainty-penalized reward + SAC | planned: MountainCarCont, HalfCheetah | Planned | K-14 | V30 06_09 |
| K07 | RAMBO | K06 → adversarially trained model | planned: MountainCarCont, HalfCheetah | Planned | K-15 | V30 06_09 |
| K08 | LQR-FLM | - → local linear models + LQR | planned: MountainCarCont, InvertedPendulum | Planned | K-F_3 | V30 06_09 |

9 of 17 models have code.

## Results (report seeds 10-14)

No report-seed (10-14) results yet. The test procedure is in WG-RL-13 docs/PROCESS.md.

## How to run (Windows 10, Anaconda Prompt)

```
conda activate rl
cd WG-RL-09_Offline_RL
python <Environment>\<ID>_<Algorithm>.py --seed 10
```

Each run writes `runs/<Algorithm>_<Environment>/seed<k>/` (`summary.json`, a CSV log, `curve.png`). A finished run is skipped when started again.

## Code conventions

- One file per algorithm and environment; no imports from other project modules.
- `# [PC] ...` comments inside `train()` are the matching pseudocode lines, in pseudocode order.
- Only `terminated` ends the bootstrap target; time-limit truncation (`truncated`) bootstraps. The seed is given at the first reset only.
- Judgment: 100-episode moving average of training returns >= the Gymnasium `reward_threshold` (FrozenLake uses `is_slippery=False`).
- The files are generated from shared blocks by `tools/build_single.py` in WG-RL-13; edit the generator, not the files.
- Offline RL files: each run first collects a fixed dataset (random, rule and noisy-rule episodes, one third each) and then learns from it only; the environment is used for evaluation only, `--steps` counts gradient steps, and the judgment uses the final evaluation episodes. A behavior-cloning baseline on the same dataset is stored with every run.

## Pseudocode

One indentation level = 4 spaces; ◀ marks a line changed relative to the parent algorithm.

### J01 BCQ

Parent: F10 · Change: generative model keeps actions near the data

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : conditional VAE G_ω(a | s), perturbation ξ_θ(s, a, Φ) ∈ [−Φ, Φ], critics Q_1, Q_2   ◀
Target : ξ(s, a; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i
Parameters : α, τ, γ, |B|, perturbation limit Φ, sampled actions n, soft clipped double-Q weight λ   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    Update the VAE on ‖G_ω(s, a) − a‖² + ½ KL(N(μ, σ) ‖ N(0, I))   ◀
    Decode n actions a'_k ~ G_ω(s'),  ã_k ← a'_k + ξ(s', a'_k; θ_targ)   ◀
        y ← r + γ (1 − d) max_k [λ min_i Q_i(s', ã_k; φ_targ,i) + (1 − λ) max_i Q_i(s', ã_k; φ_targ,i)]
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    Update ξ by gradient ascent on (1/|B|) Σ Q_1(s, a_G + ξ(s, a_G; θ)),  a_G ~ G_ω(s)   ◀
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ
    Policy: decode n actions from G_ω(s), perturb them, take argmax_k Q_1(s, ã_k)   ◀
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J02 Discrete BCQ

Parent: J01 · Change: action-probability threshold

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : Q-network Q(s, a; θ), behavior classifier G_ω(a | s)   ◀
Target : Q(s, a; θ_targ),  θ_targ ← θ   (hard update every C steps)   ◀
Parameters : α, γ, |B|, threshold τ, target period C   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    Update G_ω on the cross-entropy − log G_ω(a | s)   (behavior cloning of the dataset actions)   ◀
    Allowed actions A(s') = {a' : G_ω(a' | s') / max_â G_ω(â | s') > τ}   ◀
    y ← r + γ (1 − d) Q(s', argmax_{a' ∈ A(s')} Q(s', a'; θ); θ_targ)   ◀
    Update Q on the Huber loss of Q(s, a; θ) − y   ◀
    every C steps: θ_targ ← θ   ◀
    Policy: a = argmax_{a ∈ A(s)} Q(s, a; θ)   ◀
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J03 CQL

Parent: F12 · Change: conservative penalty on out-of-data actions

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1, Q_2
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters (α_θ, α_φ, τ, γ, |B|, learned α) + conservative weight α_CQL, sampled actions n   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    R_i ← log Σ_{a ∈ {uniform, π(s), π(s')}} exp(Q_i(s, a; φ_i) − log q(a)) − Q_i(s, a_D; φ_i)   ◀
        (n actions from each proposal q, importance-corrected; a_D = dataset action)
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)² + α_CQL R_i,  i = 1, 2   ◀
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J04 CRR

Parent: F09 · Change: advantage-weighted policy regression

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ) (tanh-Gaussian), critic Q(s, a; φ)   ◀
Target : Q(s, a; φ_targ),  φ_targ ← φ   ◀
Parameters : α_θ, α_φ, τ, γ, |B|, sampled actions m, temperature β, weight clip w_max   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    y ← r + γ (1 − d) (1/m) Σ_k Q(s', a'_k; φ_targ),  a'_k ~ π(· | s')   ◀
    Update the critic by one gradient descent step on (1/|B|) Σ (Q(s, a; φ) − y)²
    A(s, a) ← Q(s, a; φ) − (1/m) Σ_k Q(s, a_k; φ),  a_k ~ π(· | s)   ◀
    Update the actor on − (1/|B|) Σ min(exp(A(s, a) / β), w_max) log π(a | s; θ)   (a = dataset action)   ◀
    φ_targ ← τ φ + (1 − τ) φ_targ   ◀
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J05 EDAC

Parent: F12 · Change: Q ensemble with diversification

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1 … Q_N   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters + ensemble size N, diversity weight η   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_{i ≤ N} Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]   ◀
    g_i ← ∇_a Q_i(s, a; φ_i) at the dataset action;  ES ← (1/(N − 1)) Σ_{i ≠ j} cos(g_i, g_j)   ◀
    Update all critics on (1/|B|) Σ_i (Q_i(s, a; φ_i) − y)² + η ES   ◀
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_{i ≤ N} Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)   ◀
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J06 MCQ

Parent: F12 · Change: pseudo targets for out-of-distribution actions

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : stochastic policy π(a | s; θ),  a = tanh(u),  u ~ N(μ_θ(s), σ_θ(s));  critics Q_1, Q_2
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : SAC parameters + behavior CVAE μ_ω, in-distribution weight λ, sampled actions n   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    Update the CVAE μ_ω on ‖μ_ω(s, a) − a‖² + ½ KL   (behavior model of D)   ◀
    ã' ~ π(· | s'; θ),   y ← r + γ (1 − d) [min_i Q_i(s', ã'; φ_targ,i) − α log π(ã' | s'; θ)]
    OOD actions a_o ~ π(· | x) for x ∈ {s, s'};  pseudo target q_o ← max_{k ≤ n} min_i Q_i(x, â_k; φ_i),  â_k ~ μ_ω(x)   ◀
    Update both critics on λ (Q_i(s, a; φ_i) − y)² + (1 − λ) (Q_i(x, a_o; φ_i) − q_o)²,  i = 1, 2   ◀
    Update the actor on (1/|B|) Σ [α log π(ã | s; θ) − min_i Q_i(s, ã; φ_i)],  ã ~ π(· | s; θ)
    Update the temperature on − log α · (log π(ã | s) + H_target)
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J07 PLAS

Parent: J01 · Change: policy in a VAE latent action space

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : conditional VAE (encoder E_ω, decoder D_ω), latent policy z = z_max tanh(π_θ(s)), critics Q_1, Q_2   ◀
Target : π(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i
Parameters : α, τ, γ, |B|, latent limit z_max, VAE pre-training steps V, double-Q weight λ, policy_update_freq d   ◀
Train the VAE on D for V steps, then keep it fixed   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    a' ← D_ω(s', π(s'; θ_targ)),   y ← r + γ (1 − d) [λ min_i Q_i(s', a'; φ_targ,i) + (1 − λ) max_i Q_i(s', a'; φ_targ,i)]   ◀
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    if g mod d = 0 then   ◀
        Update the latent policy by gradient ascent on (1/|B|) Σ Q_1(s, D_ω(s, π(s; θ)))   ◀
        φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ   ◀
    end if   ◀
    Policy: a = D_ω(s, π(s; θ))   (actions stay on the support of the VAE decoder)   ◀
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J08 PRDC

Parent: F10 · Change: distance-to-dataset regularization

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : actor μ(s; θ), critics Q_1(s, a; φ_1), Q_2(s, a; φ_2)
Target : μ(s; θ_targ), Q_i(s, a; φ_targ,i),  θ_targ ← θ,  φ_targ,i ← φ_i
Parameters : TD3 parameters (α_θ, α_φ, τ, γ, |B|, σ, c, d) + state weight β, actor weight α_Q   ◀
K ← {(β s_D, a_D)} for every dataset pair   (nearest-neighbour index)   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    ã ← clip(μ(s'; θ_targ) + clip(ε, −c, c), a_low, a_high),   y ← r + γ (1 − d) min_i Q_i(s', ã; φ_targ,i)
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    if g mod d = 0 then   ◀
        â ← action part of argmin_{(βs_D, a_D) ∈ K} ‖(β s, μ(s; θ)) − (β s_D, a_D)‖   (nearest dataset point)   ◀
        Update the actor on − λ (1/|B|) Σ Q_1(s, μ(s; θ)) + (1/|B|) Σ ‖μ(s; θ) − â‖²,   λ = α_Q / mean |Q_1|   ◀
        φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i,   θ_targ ← τ θ + (1 − τ) θ_targ   ◀
    end if   ◀
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

### J09 IQL (Implicit Q-Learning)

Parent: F12 · Change: expectile regression inside the data

```text
D ← fixed dataset collected once: episodes of a random policy, a rule policy and the rule policy with noise   ◀
    (no environment interaction is used for learning after this line)
Input  : value network V(s; ψ), critics Q_1, Q_2, policy π(a | s; θ) (tanh-Gaussian)   ◀
Target : Q_i(s, a; φ_targ,i),  φ_targ,i ← φ_i   (no actor target)
Parameters : α, τ, γ, |B|, expectile κ, inverse temperature β, weight clip w_max   ◀
for g = 1, G do   (gradient steps on the fixed dataset)   ◀
    Sample a random minibatch B = {(s, a, r, s', d)} from D   ◀
    Update V on (1/|B|) Σ |κ − 1(u < 0)| u²,   u = min_i Q_i(s, a; φ_targ,i) − V(s; ψ)   (expectile regression)   ◀
    y ← r + γ (1 − d) V(s'; ψ)   (no action is sampled outside the dataset)   ◀
    Update both critics on (1/|B|) Σ (Q_i(s, a; φ_i) − y)²,  i = 1, 2
    Update the policy on − (1/|B|) Σ min(exp(β (min_i Q_i(s, a; φ_targ,i) − V(s))), w_max) log π(a | s; θ)   ◀
    φ_targ,i ← τ φ_i + (1 − τ) φ_targ,i   (critics only)
    every K steps: run the greedy policy in the environment (evaluation only, not stored)
end for
Run the final policy for the evaluation episodes; the judgment uses their mean return
```

## Sources

- Table of contents: WikiDocs 7888 (Deep Learning Bible, reinforcement learning)
- Model list: RL_Model_List.xlsx

## License

MIT (see LICENSE).
