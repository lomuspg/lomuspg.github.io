# Three Building Blocks of Reinforcement Learning

A delivery robot reaches a junction. The short route usually saves time, but it can become blocked. The long route costs more time up front and is more predictable. The robot needs to compare the consequences of its choices over the rest of the journey. The reward from the next step alone gives it too little information to choose well.

In reinforcement learning, the agent's decision rule is called a **policy**. Its **return** is the total discounted reward from a given time onward. Write $S_t$ and $A_t$ for the state and action at time $t$, and $R_{t+1}$ for the reward the environment gives after the action. For discount factor $\gamma$,

$$
G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}
    = R_{t+1} + \gamma G_{t+1}.
$$

We will use a discounted Markov decision process, where the distribution of the next state and reward depends on the current state and action. For an episode that ends, rewards after termination are zero. The policy and two value functions answer three questions about the robot:

| Question | Quantity |
| --- | --- |
| What does the robot do at this junction? | The policy $\pi(a\mid s)=\Pr(A_t=a\mid S_t=s)$ |
| How much return can it expect from this junction under its current policy? | The state value $V^\pi(s)=\mathbb{E}_\pi[G_t\mid S_t=s]$ |
| How much return can it expect if it takes the short route first, then follows the policy? | The action value $Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a]$ |

The superscript $\pi$ matters. Two robots in the same state can have different state values if they use different policies. We start by holding the policy fixed so we can see what it takes to estimate a value. We then use those estimates to choose better actions or train a better policy.

## Learning state values

### The Bellman equation

Suppose the robot follows a fixed policy $\pi$. Since the return is the next reward plus the discounted return from the next state, its expected return satisfies the **Bellman expectation equation**:

$$
V^\pi(s) =
\mathbb{E}_\pi\!\left[R_{t+1} + \gamma V^\pi(S_{t+1}) \mid S_t=s\right].
$$

The equation says that if we knew the value of every next state, we could calculate the value of the current state by averaging over the policy's actions and the environment's possible responses. Different evaluation methods construct that update with different information.

### Dynamic programming

For a finite model, let $P(s'\mid s,a)$ be the transition probability and let $r(s,a,s')$ be the expected reward for the transition. A sweep of **dynamic programming** evaluates every state using the previous sweep's estimates:

$$
V_{k+1}(s)=\sum_a \pi(a\mid s)\sum_{s'} P(s'\mid s,a)
\left[r(s,a,s')+\gamma V_k(s')\right].
$$

Each sweep passes information about later rewards to earlier states. With a known model, we can account for both a clear and a blocked short route by weighting each outcome by its probability. When that model is unavailable, we can instead learn from journeys the robot actually makes.

### Monte Carlo

**Monte Carlo** evaluation waits for an episode to finish and uses the observed return $G_t$ as a sample of the value at each visited state. With learning rate $\alpha$, an incremental update is

$$
V(S_t)\leftarrow V(S_t)+\alpha\left[G_t-V(S_t)\right].
$$

A value network can learn from the same target by minimizing $\mathbb{E}[(V_\phi(S_t)-G_t)^2]$. The target includes an observed reward for every remaining step, so its conditional mean is the state value under the policy that generated the data. Individual targets can still differ widely. A delay near the end of two otherwise similar journeys may change the return assigned to the same earlier junction, and the update has to wait for that outcome.

### Temporal-difference learning

**Temporal-difference learning** can update after just one transition. TD(0) combines the observed reward with the current estimate for the next state:

$$
\begin{aligned}
y_t &= R_{t+1}+\gamma V(S_{t+1}),\\
\delta_t &= y_t-V(S_t),\\
V(S_t)&\leftarrow V(S_t)+\alpha\delta_t.
\end{aligned}
$$

The difference $\delta_t$ is the **TD error**. If the robot loses one unit of reward on the step, estimates the next state at $8$, and uses $\gamma=0.9$, the target is $-1+0.9\times 8=6.2$. A current estimate of $5$ would move upward. On a terminal transition, the continuation value is zero.

Using an estimate to construct another estimate's target is called **bootstrapping**. It lets TD learn before the final outcome arrives, but errors in the value estimate can enter the target.

| Method | What goes into the target | When it can update |
| --- | --- | --- |
| Dynamic programming | All possible actions and transitions, weighted using the model | During a sweep of the known model |
| Monte Carlo | The full observed return $G_t$ | When the episode ends |
| TD(0) | One observed reward and the next state's estimated value | After each transition |

## Learning action values

### From state values to action choices

$V^\pi(s)$ averages over the robot's decisions at the junction. To compare the two routes, we need the expected return conditional on each first move. For discrete actions,

$$
\begin{aligned}
Q^\pi(s,a) &=
\mathbb{E}\!\left[R_{t+1}+\gamma V^\pi(S_{t+1})\mid S_t=s,A_t=a\right],\\
V^\pi(s) &= \sum_a \pi(a\mid s) Q^\pi(s,a).
\end{aligned}
$$

The action value $Q^\pi(s,a)$ assumes the agent follows $\pi$ after the first action. The optimal action value $`Q^*(s,a)`$ instead assumes optimal behavior thereafter. Given $`Q^*`$, an optimal greedy policy chooses any action in $`\arg\max_a Q^*(s,a)`$. This is what makes learning action values a route to learning how to act.

### SARSA

SARSA applies a TD update to $Q$. Its name comes from the update's five inputs $(S_t,A_t,R_{t+1},S_{t+1},A_{t+1})$:

$$
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+
\alpha\left[R_{t+1}+\gamma Q(S_{t+1},A_{t+1})-Q(S_t,A_t)\right].
$$

$A_{t+1}$ is selected by the same policy that generates the data, so SARSA is **on-policy**. If that policy occasionally explores, the target reflects those later exploratory choices. For example, the value of a narrow route can reflect the risk that an exploratory move later takes the robot off course.

### Q-learning

Q-learning uses the largest estimated action value at the next state:

$$
Q(S_t,A_t)\leftarrow Q(S_t,A_t)+
\alpha\left[R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a')-Q(S_t,A_t)\right].
$$

This is a sampled update toward the Bellman optimality target. The robot might still explore to collect a useful range of experiences. The strategy that generates those experiences is the **behavior policy**, while the **target policy** is greedy with respect to the estimates. Q-learning can learn from one policy's data while targeting another, which makes it **off-policy**.

| | SARSA | Q-learning |
| --- | --- | --- |
| Next-state term | $Q(S_{t+1},A_{t+1})$ | $\max_{a'}Q(S_{t+1},a')$ |
| Choice behind the target | An action sampled from the behavior policy | A greedy action |
| What it estimates | The value of continuing with the current policy | The value of acting optimally thereafter |

### DQN and Double DQN

A table needs an entry for each state-action pair. When observations are images, a **deep Q-network** (DQN) shares parameters across states and can estimate values for previously unseen observations. It learns from transitions $(s,a,r,s')$ by minimizing an error against a Q-learning target:

$$
\begin{aligned}
L(\theta) &= \mathbb{E}\!\left[(Q_\theta(s,a)-y)^2\right],\\
y &= r+\gamma\max_{a'}Q_{\theta^-}(s',a').
\end{aligned}
$$

As before, terminal transitions omit the continuation term. **Experience replay** stores transitions and samples them in batches, so the learner can reuse data and avoid training only on consecutive observations. A **target network**, with slowly updated parameters $\theta^-$, keeps the target fixed or nearly fixed over several updates.

The maximum introduces another problem. If several candidate actions have noisy estimates, the highest estimate is especially likely to include a positive error. **Double DQN** reduces this effect by using the online network to select an action and the target network to score it:

$$
a^* \in \arg\max_{a'} Q_\theta(s',a'),
\qquad y=r+\gamma Q_{\theta^-}(s',a^*).
$$

DQN can take the maximum by scoring every action when there are only a few choices. Moving a robot arm requires a vector of continuous commands. Enumerating those commands at each step is impractical, which motivates policies that can produce a command directly.

## Learning policies

### Policy gradients and REINFORCE

A stochastic policy $\pi_\theta(a\mid s)$ defines a distribution over actions using parameters $\theta$. **Policy gradient** methods change those parameters to increase the expected initial return, $`J(\theta)=\mathbb{E}_{\pi_\theta}[G_0]`$. For trajectories sampled under the current policy,

$$
\nabla_\theta J(\theta)=
\mathbb{E}_{\pi_\theta}\!\left[
\sum_t \gamma^t G_t \,\nabla_\theta\log\pi_\theta(A_t\mid S_t)
\right].
$$

**REINFORCE** estimates this expectation with sampled trajectories. The log-probability gradient describes how a parameter change affects the likelihood of the sampled action. The return determines the direction and weight of that contribution. The method gives a direct way to improve a policy, but the sampled return can have high variance. A favorable outcome can reflect luck as much as the quality of the decision.

### Baselines and advantage

Suppose two sampled actions at a state give returns of $10$ and $12$. If the agent usually gets $11$ from that state, the two samples are better understood as $-1$ and $+1$ relative to that expectation.

A **baseline** $b(S_t)$ makes this comparison by replacing $G_t$ in the policy gradient with $G_t-b(S_t)$. If the baseline is independent of the sampled action given the state, subtracting it leaves the expected gradient unchanged. The reason is that the score $\nabla_\theta\log\pi_\theta(A_t\mid S_t)$ has conditional mean zero. With $b(s)=V^\pi(s)$, the expected centered return for a given action is its **advantage**:

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
$$

The advantage is positive when taking the action gives a higher expected return than the policy normally gets from the same state.

### Actor-critic

**Actor-critic** methods train a decision rule, the actor, alongside a value estimator, the critic. With a state-value critic $V_\phi$, a one-step estimate of the advantage is the TD error from earlier:

$$
\hat A_t=R_{t+1}+\gamma V_\phi(S_{t+1})-V_\phi(S_t).
$$

With the exact $V^\pi$, its conditional mean given $S_t$ and $A_t$ is $A^\pi(S_t,A_t)$. A learned critic can introduce error, but the actor now has a signal before the episode finishes. One common pair of losses is

$$
\begin{aligned}
L_{\mathrm{actor}}&=-\mathbb{E}\!\left[
\log\pi_\theta(A_t\mid S_t)\operatorname{sg}(\hat A_t)
\right],\\
L_{\mathrm{critic}}&=\mathbb{E}\!\left[
\left(V_\phi(S_t)-\operatorname{sg}(R_{t+1}+\gamma V_\phi(S_{t+1}))\right)^2
\right].
\end{aligned}
$$

The stop-gradient operator $\operatorname{sg}$ holds its argument fixed when differentiating. The actor uses the advantage as a learning signal. The critic fits the TD target. Advantage actor-critic (A2C) commonly runs several copies of the environment in parallel and collects experience from them before each update.

### Proximal policy optimization

A batch of actions sampled from $\pi_{\theta_{\mathrm{old}}}$ tells us more about that policy than about one that has already changed substantially. **Proximal policy optimization** (PPO) uses the ratio between the current probability and the old probability of each sampled action:

$$
\rho_t(\theta)=
\frac{\pi_\theta(A_t\mid S_t)}{\pi_{\theta_{\mathrm{old}}}(A_t\mid S_t)}.
$$

PPO-Clip maximizes

$$
L^{\mathrm{CLIP}}(\theta)=
\mathbb{E}\!\left[\min\!\left(
\rho_t(\theta)\hat A_t,\,
\operatorname{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\hat A_t
\right)\right].
$$

For a positive advantage, the objective stops rewarding a probability increase once the ratio exceeds $1+\epsilon$. For a negative advantage, it stops rewarding a decrease once the ratio falls below $1-\epsilon$. The ratio itself can still cross either bound. Clipping changes the optimization objective, and a critic typically supplies the advantage estimates.

### Deterministic policies and continuous actions

A deterministic actor computes an action $a=\mu_\theta(s)$, such as a robot's joint torques. **Deterministic policy gradient** (DPG) uses the sensitivity of the critic's value to that action. Write $D_\theta\mu_\theta$ for the actor's Jacobian, the matrix of derivatives of the action with respect to the policy parameters. Then the update direction takes the form

$$
\nabla_\theta J \;\propto\;
\mathbb{E}_s\!\left[
D_\theta\mu_\theta(s)^\mathsf{T}
\left.\nabla_a Q^\mu(s,a)\right|_{a=\mu_\theta(s)}
\right].
$$

The critic indicates how a small change in the action affects its estimated value. The chain rule turns that information into a parameter update for the actor. The state distribution depends on the objective and sampling scheme.

**Deep deterministic policy gradient** (DDPG) combines a neural actor and critic with replay and target networks. It adds noise to the actor's command when collecting experience. The critic's target uses a slowly updated actor to choose the next command and a slowly updated critic to evaluate it:

$$
y=r+\gamma Q_{\phi^-}(s',\mu_{\theta^-}(s')).
$$

Terminal transitions omit the continuation term. DDPG can still overestimate action values, and training can be unstable. Twin Delayed DDPG (TD3) addresses these problems in part by backing up the smaller prediction from two critics and updating the actor less frequently.

## How the three approaches fit together

| Method | What it learns | How the policy uses it |
| --- | --- | --- |
| Monte Carlo and TD(0) | State values $V^\pi$ | Evaluate a fixed policy |
| SARSA | Action values $Q^\pi$ | Compare actions while accounting for subsequent behavior |
| Q-learning and DQN | An approximation to $Q^*$ | Select actions greedily from the estimates |
| REINFORCE | A stochastic policy $\pi_\theta$ | Update action probabilities from sampled returns |
| Actor-critic and PPO | A policy and usually a state-value critic | Use estimated advantages to update the policy |
| DDPG | A deterministic actor and an action-value critic | Use the critic's action gradient to improve the actor |

### AlphaGo Zero: policy, value, and search

AlphaGo Zero uses one neural network to produce a vector $p$ of prior probabilities over moves and a scalar value estimate $v$:

$$
(p,v)=f_\theta(s).
$$

**Monte Carlo tree search** uses these predictions to decide which moves to explore. The search maintains action value estimates in the tree and turns visit counts at the root into a move distribution $\pi_{\mathrm{MCTS}}$. Playing against itself with this search produces triples $(s_t,\pi_{\mathrm{MCTS}},z_t)$. Here $z_t$ is the final game outcome from the perspective of the player to move at $s_t$. The network learns from the search distribution and the final outcome:

$$
L=(z-v)^2-\pi_{\mathrm{MCTS}}^\mathsf{T}\log p+c\lVert\theta\rVert_2^2.
$$

After training, the updated network guides the next search. The search yields a better-informed decision rule and new targets for the network. In this system, state values and policy priors come from the network, while action values are built up within the search tree.

## Summary

A state value evaluates a way of acting, an action value compares possible first decisions, and a policy selects the decisions to make. Many algorithms combine these roles through **generalized policy iteration**. Evaluation estimates the consequences of the current behavior. Improvement uses that information to make better decisions. Those new decisions change the experience available for the next round of evaluation.
