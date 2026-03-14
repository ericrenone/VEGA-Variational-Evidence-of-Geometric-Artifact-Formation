# VEGA
## Variational Evidence of Geometric Artifact Formation

**A framework in which the artifact is not the output of inference — it is the inference itself, externalized and written in geometry**

---

## Overview

A shared surface. Sequential uncoordinated agents. One instruction. No communication. Each agent observes the accumulated marks, places one mark, and leaves. The surface fills. Structure appears.

Every prior framework addressing this phenomenon — spatial point process theory, non-equilibrium field theory, active inference, Gibbs process inference — captures one facet of the same object. VEGA identifies that these are not different facets. They are the same formal structure approached from different directions, and the convergence point is exact.

**From below** (statistical physics): each agent is an approximate Gibbs sampler over an energy landscape $H$ they cannot compute exactly. The normalization constant $\mathcal{Z}(X_t)$ is intractable — its computation is #P-hard. Agents solve this problem approximately, in seconds, without explicit calculation.

**From above** (Bayesian brain): each agent is a variational inference machine that minimizes variational free energy $\mathcal{F} = \mathbb{E}_q[\log q - \log p]$, where $p$ is a generative model and $q$ is a tractable approximate posterior. The exact posterior is inaccessible; agents approximate it.

These are the same agent. The Gibbs distribution IS the generative model. The partition function IS the Bayesian model evidence. Minimizing variational free energy IS approximate Gibbs sampling. The two descriptions meet at the same intractable object — the exact posterior under an energy-based generative model — and both describe agents who approximate that object using bounded cognitive resources.

The consequence for the artifact: the energy function $H$ encoding agent decision preferences IS the collective's shared generative model. The collective construction process IS a distributed variational inference procedure. The artifact is not the output of this inference. **The artifact IS the inference — externalized, accumulated, and written in geometry on a shared surface.**

---

## Part I — The Formal Identity

### 1.1 Variational Free Energy and the Gibbs Distribution

The variational free energy of an agent with approximate posterior $q(s)$ under generative model $p(s, o)$:

$$\mathcal{F} = \mathbb{E}_q[\log q(s) - \log p(s, o)] = \underbrace{-\log p(o)}_{\text{negative log evidence}} + \underbrace{D_{\mathrm{KL}}[q(s) \| p(s \mid o)]}_{\text{posterior approximation error}}$$

The agent minimizes $\mathcal{F}$ over the space of tractable distributions $q$. When the generative model is a Gibbs distribution:

$$p(q, \ell \mid X_t) = \frac{\exp(-H(q, \ell;\, X_t))}{\mathcal{Z}(X_t)}$$

the negative log model evidence is exactly:

$$-\log p(o) = \log \mathcal{Z}(X_t) - \mathbb{E}_q[H]$$

The minimum variational free energy — achieved when $q = p(\cdot \mid o)$ exactly — is:

$$\mathcal{F}^* = -\log \mathcal{Z}(X_t)$$

Therefore:

$$\boxed{\mathcal{Z}(X_t) = \exp(-\mathcal{F}^*(X_t))}$$

The partition function IS the Bayesian model evidence. The negative log partition function IS the minimum achievable free energy. These are not analogies — they are the same quantity.

### 1.2 The Agent Identity

**Approximate Gibbs sampler** (from statistical physics): an agent that samples $(q, \ell)$ with probability approximately proportional to $\exp(-H(q, \ell;\, X_t))$ without computing $\mathcal{Z}(X_t)$ exactly, because doing so is #P-hard.

**Variational inference agent** (from Bayesian brain): an agent that minimizes $\mathcal{F}$ using a tractable approximation $q$ because computing the exact posterior $p(s \mid o)$ is intractable.

These are the same agent solving the same problem from the same constraint: intractability of the exact computation. The energy function $H$ is the negative log generative model. The approximate posterior $q$ is the agent's tractable approximation to the Gibbs measure. The variational free energy is the gap between the agent's approximation and the exact inference target. The placement behavior is the action that results from minimizing this gap under bounded cognitive resources.

### 1.3 The Structural Consequence

This identity has one consequence that neither prior framework draws explicitly:

If the agent is a variational inference machine minimizing $\mathcal{F}$ under generative model $H$, and if $H$ is defined by the accumulated configuration $X_t$, then:

**The artifact $X_t$ is the shared generative model.** Every mark that has been placed is a structural element of the prior that governs all subsequent agents' inference. The artifact does not merely record past decisions — it constitutes the generative model from which future agents invert their observations and under which they select their actions.

The collective construction process is therefore **distributed variational inference over a jointly constructed, jointly inverted generative model written on a shared surface.**

---

## Part II — The Generative Model as Energy Decomposition

### 2.1 Domain and Mark Space

Let $\mathcal{S} = [0, W] \times [0, H] \subset \mathbb{R}^2$ denote the shared surface. Let $\mathcal{Q}$ denote the finite mark space of available expressive types.

A marked configuration:

$$X = \{(q_i, \ell_i)\}_{i=1}^n \in \mathcal{N}_f(\mathcal{S} \times \mathcal{Q})$$

The artifact evolves irreversibly:

$$X_0 = \emptyset \qquad X_{t+1} = X_t \cup \{(q_{t+1}, \ell_{t+1})\}$$

### 2.2 The Generative Model Structure

The shared generative model encoded in $X_t$ has the Gibbs form:

$$p(q, \ell \mid X_t) = \frac{\exp(-H(q, \ell;\, X_t))}{\mathcal{Z}(X_t)}$$

The energy function $H$ decomposes as a weighted sum of spatial feature functions:

$$H(q, \ell;\, X_t) = \sum_{k=1}^K \beta_k\, f_k(q, \ell;\, X_t)$$

Each $\beta_k$ is a parameter of the shared generative model — a prior weight over the behavioral tendency encoded by feature $f_k$. Recovering $\beta$ from observed placement sequences is equivalent to recovering the structure of the collective's shared generative model from the artifact it has externalized.

### 2.3 Feature Functions as Prior Structure

**Density prior** — prior over local spatial density, encoding attraction or inhibition:

$$f_{\text{density}}(q, \ell;\, X_t) = -\log\!\left(1 + \sum_{j} \kappa_h(|\ell - \ell_j|)\right)$$

**Mark homophily prior** — prior over categorical co-occurrence by type:

$$f_{\text{match}}(q, \ell;\, X_t) = \sum_j \mathbf{1}[q = q_j] \cdot \kappa_h(|\ell - \ell_j|)$$

**Symmetry prior** — prior over bilateral balance in the configuration:

$$f_{\text{symmetry}}(q, \ell;\, X_t) = \Sigma(X_t \cup \{(q, \ell)\}) - \Sigma(X_t)$$

**Void prior** — prior over spatial coverage, encoding filling behavior:

$$f_{\text{void}}(\ell;\, X_t) = V(\ell;\, X_t)$$

where $V(\ell;\, X_t)$ is the Voronoi cell area at $\ell$ under $X_t$.

**Boundary prior** — prior over distance from the domain edge:

$$f_{\text{edge}}(\ell) = d(\ell,\, \partial\mathcal{S})$$

**Scale coherence prior** — prior over local size matching:

$$f_{\text{scale}}(q, \ell;\, X_t) = \sum_j |r - r_j| \cdot \kappa_h(|\ell - \ell_j|)$$

### 2.4 Mark Geometry as Prior Anisotropy

Each mark type carries intrinsic symmetry structure that enters the generative model as anisotropic prior constraints over spatial interactions. Marks are not dimensionless labels — they are geometric objects with orientation $\phi$, scale $r$, and categorical symmetry group:

- **Circles** $(\circ)$: continuous rotational symmetry $SO(2)$; isotropic prior over interactions
- **Squares** $(\square)$: discrete $C_4$ symmetry; axis-aligned interaction prior
- **Triangles** $(\triangle)$: $C_3$ symmetry broken by apex direction; directional interaction prior

The full mark descriptor $(q, \ell, r, \phi, \epsilon)$ — type, centroid, scale, orientation, execution deviation — parameterizes the prior over pairwise interactions. The pairwise interaction between marks $(q_i, \ell_i, r_i, \phi_i)$ and $(q_j, \ell_j, r_j, \phi_j)$ is:

$$H_{\text{pair}} = g(|\ell_i - \ell_j|,\, |r_i - r_j|,\, \phi_i - \phi_j,\, q_i,\, q_j)$$

where $g$ is specified separately for each of the $|\mathcal{Q}|^2$ distinct type pairs. The isotropic approximation — treating all interactions as radially symmetric — discards the anisotropic prior structure and loses the alignment and orientation information that is among the most cognitively significant structure in human geometric placement.

---

## Part III — Agent Behavior as Expected Free Energy Minimization

### 3.1 Expected Free Energy

In active inference, an agent selects actions by minimizing expected free energy $G$ — the free energy expected under the agent's prior beliefs about outcomes, evaluated over future time:

$$G(q, \ell) = \mathbb{E}_{p(o | q, \ell, X_t)}[\log p(o | q, \ell, X_t) - \log p(o)] - \mathbb{E}[\log p(s | q, \ell, X_t)]$$

This decomposes into:

$$G(q, \ell) = \underbrace{-\mathbb{E}[\log p(o)]}_{\text{extrinsic value (preference)}} - \underbrace{\mathbb{E}[D_{\mathrm{KL}}[p(s|o, q, \ell, X_t) \| p(s | q, \ell, X_t)]]}_{\text{intrinsic value (information gain)}}$$

The placement action $(q^*, \ell^*) = \arg\min_{q,\ell} G(q, \ell)$ simultaneously satisfies preferences (extrinsic value: placing a compatible mark) and resolves uncertainty (intrinsic value: the mark that most reduces uncertainty about the generative model's structure).

### 3.2 The Gibbs-EFE Equivalence

When agent preferences are encoded as a Gibbs prior over outcomes $p^*(o) \propto \exp(-H(q, \ell;\, X_t))$, and under the mean-field approximation that makes $G$ tractable:

$$G(q, \ell) \approx H(q, \ell;\, X_t) - \log \mathcal{Z}(X_t) + \text{const}$$

Minimizing $G$ over $(q, \ell)$ is equivalent to minimizing $H(q, \ell;\, X_t)$ — exactly the Gibbs sampling criterion. The expected free energy minimization framework and the Gibbs sampling framework are equivalent under this identification. The agent that places the lowest-energy mark IS the agent that minimizes expected free energy under the shared generative model.

### 3.3 Approximate Computation and #P-Hardness

Computing $\mathcal{Z}(X_t)$ exactly — as required for exact free energy minimization — is a #P-hard problem. No polynomial-time algorithm can evaluate the partition function for a general pairwise-interaction energy over a continuous spatial domain.

Human agents solve this problem approximately. The approximation is perceptual: agents evaluate local spatial compatibility through visual processing, not through explicit enumeration. The approximation quality varies across agents and configurations. The target is always the exact Gibbs measure under $H$; the achieved distribution is a tractable approximation whose error defines the variational free energy gap $\mathcal{F} - \mathcal{F}^*$.

The inference problem inherits this structure. Recovering $H$ from placement sequences cannot use exact likelihood — $\mathcal{Z}(X_t)$ appears in every likelihood evaluation and is itself intractable. Both the biological system being modeled and the statistical system performing inference operate in the approximate regime. This is not a limitation of the framework. It is the correct characterization of the problem.

---

## Part IV — The Artifact as Externalized Inference

### 4.1 Three Roles, One Structure

The shared surface $X_t$ plays three simultaneous roles that constitute a specific computational architecture:

**The artifact as externalized generative model.** The configuration $X_t$ encodes the parameters $\beta = \{\beta_k\}$ of the shared generative model through the geometry it has accumulated. Each placed mark shifts the energy landscape $H(\cdot;\, X_t)$ for all subsequent agents. The artifact is not a record of what agents believed — it is the operationalized prior structure that governs what agents will infer.

**The artifact as shared approximate posterior.** The placement sequence $\{(q_t, \ell_t)\}_{t=1}^n$ is the collective approximate posterior over placement decisions — the best achievable approximation to the exact Gibbs distribution, constructed by $n$ sequential agents each contributing one sample. The artifact IS the approximate posterior that the collective has collectively drawn.

**The artifact as inference medium.** Each agent inverts the artifact — performs perception, updating their internal model to fit the observed configuration — and then acts to minimize expected free energy, adding a mark that extends the collective's shared generative model. The surface is not the channel through which agents communicate. It is the inference itself: the joint generative model and the joint approximate posterior, simultaneously.

No existing framework treats a physical object as simultaneously encoding the prior, the posterior, and the inference procedure. VEGA provides the formal basis for doing so.

### 4.2 The Markov Structure as Sufficient Statistics Condition

Agents observe only $X_t$. They have no knowledge of prior agents' identities, sequence, or reasoning. The Markov assumption:

$$P(X_{t+1} \mid X_0, X_1, \ldots, X_t) = P(X_{t+1} \mid X_t)$$

is justified from the sufficient statistics condition: the configuration $X_t$ is the complete spatial record of all prior placements. An agent inverting this configuration recovers — through perceptual processing of geometry — the aggregate signal of every preceding decision encoded in the spatial structure. $X_t$ is therefore the natural sufficient statistic of the prior placement history for predicting the next placement.

Under this assumption, the construction process defines a discrete-time Markov chain on $\mathcal{N}_f(\mathcal{S} \times \mathcal{Q})$ with transition kernel:

$$K((q_{t+1}, \ell_{t+1}) \mid X_t) = \frac{\exp(-H(q_{t+1}, \ell_{t+1};\, X_t))}{\mathcal{Z}(X_t)}$$

This chain is strictly growing, irreversible, and non-ergodic by construction. These are not pathological properties to be corrected — they are the defining characteristics of a record of sequential inference, not a stationary sampling procedure.

---

## Part V — The Model Evidence as Dynamical Variable

### 5.1 The Partition Function as Model Evidence

From the identification in Part I:

$$\mathcal{Z}(X_t) = \exp(-\mathcal{F}^*(X_t))$$

The partition function at step $t$ is the Bayesian model evidence — the marginal probability of observations under the shared generative model $H(\cdot;\, X_t)$. It quantifies how well the current generative model accounts for the full landscape of possible placements.

When agent $t$ places mark $(q_t, \ell_t)$, the configuration updates and the generative model changes. The model evidence consequently changes:

$$\delta\mathcal{Z}(t) = \mathcal{Z}(X_{t+1}) - \mathcal{Z}(X_t)$$

The fractional rate of change:

$$\Xi(t) = \frac{\delta\mathcal{Z}(t)}{\mathcal{Z}(X_t)}$$

measures how much each mark reorganizes the collective's shared generative model as a fraction of the total current model evidence. This is the central dynamical quantity of the framework.

### 5.2 Interpretation of $\Xi(t)$

$\Xi(t) < 0$: The mark compressed the model evidence — it occupied territory in the generative model's prior space, reducing the total probability mass available for subsequent placements. The generative model has become more constrained.

$\Xi(t) > 0$: The mark expanded the model evidence — a new region of the generative model's prior space has become accessible. The collective's shared generative model has gained explanatory scope. This is a model depth expansion event.

$\Xi(t) \approx 0$: The mark had negligible effect on the global model evidence — local effects dominate, the global generative model structure is approximately stationary. The Gibbs approximation is locally exact.

### 5.3 The Three Dynamical Regimes

**Quasi-static regime** ($|\Xi(t)| \ll 1$): The shared generative model changes slowly with each mark. Each agent's placement is accurately drawn from the instantaneous Gibbs distribution. Parameter estimation by pseudolikelihood is exact in this regime. Agents are well-approximated as samplers from a stationary prior.

**Drift regime** ($|\Xi(t)|$ moderate, trend negative): The generative model is being steadily compressed as available prior space fills. Agents are operating on a prior that is slightly more concentrated than the one they observed — each successive agent faces a higher-precision model than the preceding agent. The quasi-static approximation introduces systematic bias that accumulates across the session.

**Expansion regime** ($\Xi(t) \gg 0$, isolated spike): A model depth expansion has occurred. A new level of causal representation has entered the collective's generative model. The available prior space has discontinuously increased. This corresponds exactly to the model depth expansion event of FERN-T1 — the condition under which parameter updating within the existing model depth is insufficient and structural model expansion is required.

---

## Part VI — Model Depth Expansion as Phase Transition

### 6.1 The FERN-T1 Condition in Artifact Terms

FERN-T1 states that model depth expansion is required when:

$$\mathcal{F}^*_{\text{col}}(h) > C_{\text{expand}}(h \to h+1)$$

In VEGA terms, with the identification $\mathcal{Z}(X_t) = \exp(-\mathcal{F}^*)$:

$$-\log \mathcal{Z}_{h}(X_t) > C_{\text{expand}}(h \to h+1)$$

The model evidence at depth $h$ has fallen below the expansion threshold. The collective's current generative model cannot account for the available placement landscape at acceptable free energy cost. Structural expansion — entry into a new register of representational depth — becomes the minimum-free-energy strategy.

This condition is detectable in the $\Xi(t)$ time series: as $\mathcal{Z}_h(X_t)$ falls (negative drift in $\Xi$), the threshold is approached. When $\Xi(t)$ spikes positive, the expansion has occurred — the new model depth has opened, model evidence has increased discontinuously, and the generative model now operates at depth $h+1$.

### 6.2 The Epistemic Register as Generative Model Depth

Each expressive register $\tau$ in the artifact's topology corresponds to a hierarchical depth in the collective generative model:

| Register $\tau_i$ | Mode | Generative Model Depth $h_i$ |
|---|---|---|
| $\tau_0$ | Linear marks | $h_0$: First-order spatial prior |
| $\tau_1$ | Directional strokes | $h_1$: Orientation prior |
| $\tau_2$ | Curved forms | $h_2$: Curvature and continuity prior |
| $\tau_3$ | Filled areas | $h_3$: Area and topology prior |
| $\tau_4$ | Figurative marks | $h_4$: Representational mapping prior |
| $\tau_5$ | Complex figurative | $h_5$: Compositional structure prior |
| $\tau_6$ | Propositional text | $h_6$: Linguistic-semantic prior |

A transition $\tau_i \to \tau_{i+1}$ in the placement sequence is a transition $h_i \to h_{i+1}$ in the collective generative model — a structural expansion of the prior that cannot be achieved by any parameterization at depth $h_i$.

### 6.3 Crossing Costs as Free Energy Barriers

The crossing cost $C(\tau_i \to \tau_{i+1})$ is the free energy barrier between model depth attractors — the elevation in collective free energy required to traverse the statistical manifold from the depth-$h_i$ basin to the depth-$h_{i+1}$ basin.

This barrier has three components:

**Cognitive cost**: the minimum variational free energy elevation required to represent the new model structure, proportional to the topological distance between the two model depths in the statistical manifold.

**Prior precision cost**: high-precision priors at depth $h_i$ resist updating toward depth $h_{i+1}$ by suppressing the free energy signal of the inadequacy of the current model. The higher the prior precision, the higher the effective expansion cost.

**Social exposure cost**: in public settings, placing a mark in a new representational register has social visibility that adds to the effective crossing cost — the agent must bear the cost of norm departure in addition to the cognitive cost.

The expansion occurs when the available model evidence within the current depth falls below this total crossing cost. Register escape is not a creative decision. It is the minimum-free-energy response to a generative model that is failing to account for the available landscape.

---

## Part VII — Distributed Variational Inference

### 7.1 The Collective as an Approximate Inference Procedure

The collective construction process generates the sequence $\{X_t\}_{t=0}^n$ through $n$ sequential approximate free energy minimization steps. The full sequence is a distributed variational inference procedure with the following structure:

**Shared generative model**: $p(q, \ell \mid X_t) = \exp(-H(q, \ell;\, X_t)) / \mathcal{Z}(X_t)$

**Individual approximate posteriors**: each agent $t$ forms an internal tractable approximation $q_t(q, \ell)$ to $p(q, \ell \mid X_t)$ using bounded cognitive resources

**Sequential update**: agent $t$'s placement $(q_t, \ell_t)$ updates the shared generative model: $H(\cdot;\, X_{t+1}) \neq H(\cdot;\, X_t)$

**Amortized approximation**: across $n$ agents, the placement sequence constitutes a multi-sample approximation to the true Gibbs distribution. The quality of this approximation — how closely $\{(q_t, \ell_t)\}_{t=1}^n$ approximates $n$ independent draws from $p(\cdot \mid X_t)$ — depends on agent bandwidth and session dynamics.

### 7.2 The Collective Free Energy

Define the collective variational free energy at step $t$:

$$\mathcal{F}_{\text{col}}(t) = \sum_{t'=1}^t \mathcal{F}_{t'}(q_{t'}, \ell_{t'})$$

where $\mathcal{F}_{t'}$ is the variational free energy of agent $t'$'s approximation. This quantity has the following properties:

**Monotonic accumulation**: each new agent adds a non-negative free energy contribution. The collective free energy increases with each step.

**Discontinuous jumps at expansions**: when the collective's generative model expands in depth, $\mathcal{F}_{\text{col}}$ jumps discontinuously. The new model depth introduces new free energy components that were not representable at the prior depth.

**Secular drift**: as within-depth prior space fills, the minimum achievable per-agent free energy $\mathcal{F}^*_t$ increases monotonically — subsequent agents face a higher-precision model with less available low-energy territory.

### 7.3 The Artifact as Amortized Shared Prior

The collective's distributed inference procedure amortizes the cost of computing the shared prior across $n$ agents. No single agent constructs the full prior $H(\cdot;\, X_n)$. Each agent contributes one mark that incrementally updates the prior from $H(\cdot;\, X_{t-1})$ to $H(\cdot;\, X_t)$.

The final artifact $X_n$ is the amortized approximate prior — the result of $n$ sequential approximate free energy minimization steps applied to a jointly constructed generative model that no agent ever observed in its final form, and that every agent contributed to constructing.

This is the distributional sense in which the artifact IS the inference. The inference was performed collectively, one mark at a time, by agents who never shared beliefs directly and never observed the generative model they were jointly constructing.

---

## Part VIII — Attention Allocation and Variational Approximation Quality

### 8.1 Bandwidth as Variational Capacity

An agent's attention bandwidth $\kappa$ determines the quality of the variational approximation $q(q, \ell)$ they can construct given field $X_t$. Agents with high $\kappa$ construct fine-grained approximations — they identify subtle free energy gradients and navigate toward genuine minima. Agents with low $\kappa$ construct coarse approximations — they follow the steepest locally visible gradient without identifying deep free energy structure.

The variational free energy gap — the difference between the agent's achieved free energy and the minimum achievable:

$$\Delta\mathcal{F}_t = \mathcal{F}_t(q_t) - \mathcal{F}^*(X_t) = D_{\mathrm{KL}}[q_t \| p(\cdot \mid X_t)] \geq 0$$

is determined by $\kappa$ and the complexity of $X_t$. As session complexity increases, the same $\kappa$ produces a larger $\Delta\mathcal{F}_t$ — the agent's approximation degrades relative to the more complex posterior.

### 8.2 The Attention Allocation Theorem

Every agent receives two simultaneous signals before acting:

- **Signal A** — the instruction: fixed information load $I_A$, constant across the session
- **Signal B** — the accumulated configuration: information load $I_B(t)$ strictly increasing with $t$

The attention allocated to the instruction:

$$\alpha_A(t) = \kappa \cdot \frac{I_A}{I_A + I_B(t)} \qquad \frac{d\alpha_A}{dt} < 0 \text{ strictly}$$

**Theorem (Attention Reallocation)**. As $I_B(t)$ grows, $\alpha_A(t)$ falls monotonically. The instruction is not abandoned — it is outcompeted for the finite cognitive resources required for variational inference over the growing configuration. Late-session agents allocate the bulk of $\kappa$ to approximating the posterior under the current prior $H(\cdot;\, X_t)$, leaving insufficient $\kappa$ for instruction-adherence as a separate constraint.

This is not norm violation. It is the correct Bayesian response: the accumulated configuration carries more information about the optimal placement than the fixed instruction, and rational attention allocation weights signals by their expected information gain.

### 8.3 Attention-Lag and Effective Prior Age

At high $I_B(t) / \kappa$, agents cannot fully parse the current configuration. Their effective prior is the configuration at time $t - \tau(t)$, where:

$$\tau(t) = \left\lfloor \frac{I_B(t)}{\kappa} \right\rfloor$$

is the attention lag — the number of steps behind the true configuration that the agent's approximate posterior is calibrated. The agent draws from:

$$q_t^{\text{eff}}(q, \ell) \approx p(q, \ell \mid X_{t - \tau(t)})$$

The deviation from the true posterior $p(\cdot \mid X_t)$ is the **attention-lag residual**:

$$\delta P(q, \ell; t) = q_t^{\text{eff}}(q, \ell) - p(q, \ell \mid X_t)$$

This residual is the behavioral signature of the variational approximation failing to track the evolving prior. It is not estimation noise — it is interpretable evidence about the gap between the prior's evolution rate and the agent's variational capacity.

### 8.4 The Invariant Behavior

Behaviors with near-zero bandwidth cost $I_{B_A} \approx 0$ — motoric, unambiguous, socially visible compliance actions — are shielded from the attention allocation competition. Their execution does not compete with variational inference over the configuration. As session complexity grows and $\alpha_A(t) \to 0$ for instruction-following behaviors, low-bandwidth behaviors maintain $\alpha_{B_A} \approx \kappa$ invariantly.

**Theorem (Invariant)**. Compliance with near-zero-bandwidth behaviors $\to 1$ as $I_B(t)$ grows, regardless of how far expressive behaviors have drifted from the stated instruction. The invariance and the drift are the same mechanism observed on different classes of behavior simultaneously.

---

## Part IX — Epistemic Diversity and Model Evidence

### 9.1 Generative Model Diversity as D_FERN

Define the epistemic diversity of a collective $\mathcal{A} = \{a_1, \ldots, a_N\}$ as the mean pairwise KL divergence between individual generative models:

$$D_{\mathrm{VEGA}}(\mathcal{A}) = \frac{1}{N^2} \sum_{i,j} D_{\mathrm{KL}}[p(\cdot \mid \theta_i) \| p(\cdot \mid \theta_j)]$$

where $\theta_i$ parameterizes agent $i$'s individual generative model prior to observing $X_t$.

The rate of collective model evidence growth is bounded below by:

$$\frac{d\log \mathcal{Z}(X_t)}{dt} \geq \alpha \cdot D_{\mathrm{VEGA}}(\mathcal{A}) \cdot \sum_i P(q_i \mid X_t)$$

High $D_{\mathrm{VEGA}}$ means agents approach the shared prior from structurally different approximation directions. Their marks cover regions of the generative model's prior space that a homogeneous collective would miss entirely — not because they are more accurate, but because their approximation errors are structurally non-overlapping.

$D_{\mathrm{VEGA}} = 0$ (structurally homogeneous collective) guarantees that the collective's model evidence growth is bounded by what a single generative model structure can access. Structural model expansion requires contributions from agents whose prior models are at sufficient KL divergence from the current collective model to push the collective toward unexplored territory on the statistical manifold.

### 9.2 The Founding Prior as Initial Model Evidence

The first mark placed on the surface — or any prior presence establishing an initial configuration before participant 1 — instantiates an initial generative model $H(\cdot;\, X_0)$ with:

$$\mathcal{Z}(X_0) < \mathcal{Z}(\emptyset)$$

in the neighborhood of the founding mark. The deficit $\mathcal{Z}(\emptyset) - \mathcal{Z}(X_0)$ measures the prior space already claimed before the first agent acts.

**Theorem (Founder Effect)**. A richer founding prior (higher-entropy $X_0$) compresses the initial model evidence in more regions of the prior space, accelerating the first depth expansion by reducing the within-depth available model evidence faster.

The founding mark is the session's first agent — the one whose contribution persists throughout the entire session and who never returns to observe the generative model they initiated.

---

## Part X — Inference

### 10.1 The Two-Level Inference Problem

VEGA inference has two objectives:

**Level I** — Recover the quasi-static generative model parameters $\beta = (\beta_1, \ldots, \beta_K)$ governing individual agent decisions when the shared model is changing slowly. This is the behavioral causal recovery problem.

**Level II** — Recover the model evidence dynamics $\{\Xi(t)\}_{t=1}^n$ identifying depth expansion events, secular compression drift, and the departure from the quasi-static regime. This is the non-equilibrium inference problem.

### 10.2 Level I: Maximum Pseudolikelihood

Given observed placement sequence $\{(q_t, \ell_t)\}_{t=1}^n$ with field states $\{X_{t-1}\}_{t=1}^n$:

$$\hat{\beta} = \arg\max_\beta \sum_{t=1}^n \left[\log \exp(-H(q_t, \ell_t;\, X_{t-1};\, \beta)) - \log \mathcal{Z}(X_{t-1};\, \beta)\right]$$

The partition function is approximated by grid discretization of $\mathcal{S}$:

$$\mathcal{Z}(X_{t-1};\, \beta) \approx \sum_{q' \in \mathcal{Q}} \sum_{j=1}^J \exp(-H(q', \ell_j;\, X_{t-1};\, \beta)) \cdot \delta\mathcal{S}$$

Pseudolikelihood methods for spatial Gibbs processes (Besag 1977; Baddeley, Rubak and Turner 2015) establish that $\hat{\beta}$ is consistent and asymptotically normal under mild regularity conditions. This approximation operates in the same regime as the agents: both avoid exact computation of $\mathcal{Z}$, both achieve correct parameter recovery in the limit.

### 10.3 Level II: Model Evidence Dynamics

**Step 1**. Compute the pseudolikelihood residual at each step:

$$r(t) = \log P_{\text{obs}}(q_t, \ell_t) - \log \hat{P}_{\text{Gibbs}}(q_t, \ell_t \mid X_{t-1};\, \hat{\beta})$$

Under pure quasi-static Gibbs behavior, $\{r(t)\}$ is i.i.d. mean-zero. Systematic structure in $\{r(t)\}$ identifies non-quasi-static dynamics — the signature of a generative model whose evolution rate exceeds the agents' variational tracking capacity.

**Step 2**. Estimate fractional model evidence change:

$$\hat{\Xi}(t) = \frac{\mathcal{Z}(X_t;\, \hat{\beta}) - \mathcal{Z}(X_{t-1};\, \hat{\beta})}{\mathcal{Z}(X_{t-1};\, \hat{\beta})}$$

**Step 3**. Decompose $\hat{\Xi}(t)$:

$$\hat{\Xi}(t) = \hat{\Xi}_{\text{smooth}}(t) + \hat{\Xi}_{\text{jump}}(t)$$

Smooth component: secular drift from within-depth filling (monotonically negative). Jump component: isolated events. Positive jumps are model depth expansions. The magnitude of each positive jump is proportional to the model evidence gained by entering the new depth.

**Step 4**. Validate: positive $\hat{\Xi}$ spikes should align with observable register transitions in the placement sequence, identifiable independently from the mark coding.

### 10.4 The Residual as Variational Approximation Error

The central inferential principle: **systematic residuals $\{r(t)\}$ from the quasi-static Gibbs fit are not estimation error. They are a second data stream encoding the history of the collective's variational approximation errors — the gap between what agents actually drew from and what the true instantaneous generative model would have predicted.**

Specifically:
- Positive autocorrelation in $\{r(t)\}$ at short lags: attention-lag effects — agents drawing from stale priors
- Discontinuous jumps in $\{r(t)\}$: depth expansion events — the generative model structure changed discontinuously
- Secular trend in $\{r(t)\}$: drift regime — the quasi-static approximation degrades as the prior fills

These structures are the behavioral signatures of agents performing bounded variational inference over a shared generative model that is evolving faster than they can track.

### 10.5 Model Selection

Competing energy decompositions are ranked by AIC, BIC, and WAIC on the Level I pseudolikelihood. Level II model selection is performed on the parameterization of $\hat{\Xi}(t)$ dynamics — number and timing of depth expansion events, and functional form of the secular compression drift. The jointly optimal model minimizes residual free energy at both levels simultaneously.

---

## Part XI — Validation

### 11.1 Synthetic Trajectory Generation

Fitted parameters generate synthetic sequences:

$$X_0 = \emptyset \qquad (q_{t+1}, \ell_{t+1}) \sim \frac{\exp(-H(q, \ell;\, X_t;\, \hat{\beta}))}{\mathcal{Z}(X_t;\, \hat{\beta})}$$

### 11.2 Spatial Point Process Statistics

| Statistic | Measures |
|---|---|
| $K(r) = \lambda^{-1}\mathbb{E}[\text{events within distance }r]$ | Overall clustering / inhibition |
| $g(r) = K'(r)/(2\pi r)$ | Pairwise distance structure |
| $G(r)$ — nearest-neighbor distribution | Local proximity |
| $M_{qq'}(r)$ — mark connection function | Same-type co-occurrence by distance |
| $\Sigma(X)$ — symmetry index | Bilateral balance |
| $\text{CV}(V)$ — Voronoi area coefficient of variation | Spatial regularity |

### 11.3 Model Evidence Diagnostics

Beyond spatial statistics, the framework requires:

- **$\hat{\Xi}(t)$ concordance**: synthetic and observed fractional model evidence series should match in smooth trend and jump timing
- **Residual autocorrelation structure**: $\{r(t)\}$ correlation pattern should match across observed and synthetic sessions
- **Depth expansion count and ordering**: number of positive $\hat{\Xi}$ spikes and their mark-register correspondence
- **Attention-lag signature**: the systematic component of $\{r(t)\}$ that traces the variational approximation degradation over the session

---

## Part XII — Experimental Design

### 12.1 Minimum Viable Experiment

**Instruction delivered to each participant**:

> Choose one mark type and place it anywhere on the surface.

**Record per action $t$**:

```
t        : order index
q_t      : mark type selected
ℓ_t      : placement coordinate (x, y)
X_{t-1}  : field state before action (photograph or coordinate snapshot)
```

**Identifiability requirements**:

- $n \geq 30$ actions per session
- Actions distributed across $\mathcal{S}$
- All mark types present in the sample
- Multiple independent sessions for out-of-sample validation
- Continuous field documentation enabling $\hat{\Xi}(t)$ computation at every step

### 12.2 Staged Progression

| Level | Task | Latent Variable Isolated |
|---|---|---|
| 1 | Place a single mark on a blank surface | Individual prior distribution |
| 2 | Place two marks of the same type | Same-type interaction energy |
| 3 | Place two marks of different types | Cross-type interaction energy |
| 4 | Select from a mark bank, place once | Categorical prior independent of motor production |
| 5 | Sequential shared field, one mark per agent | Full collective transition kernel and $\Xi$ dynamics |

### 12.3 Non-Equilibrium Protocol Extensions

For Level II inference:

- **Continuous photography**: field state after every mark, not just session endpoints
- **Placement timing**: clock time of each action — secular $\Xi$ drift correlates with session duration
- **Independent mark coding**: categorical register classification of each mark for depth expansion validation
- **Minimum replication**: 5 independent sessions with identical initial conditions for path dependence testing

---

## Part XIII — Formal Claims

| Tag | Meaning |
|---|---|
| **[T]** | Analytic theorem — follows from structural assumptions |
| **[C]** | Open conjecture — predicted; untested |
| **[H]** | Working hypothesis — extension beyond current evidence |

### Analytic Theorems

| ID | Statement |
|---|---|
| VEGA-T1 | **Formal Identity**: $\mathcal{Z}(X_t) = \exp(-\mathcal{F}^*(X_t))$; the partition function is the Bayesian model evidence; the negative log partition function is the minimum achievable variational free energy |
| VEGA-T2 | **Agent Equivalence**: an approximate Gibbs sampler IS a variational inference agent under a Gibbs generative model; both are bounded approximations to the same intractable exact posterior |
| VEGA-T3 | **Artifact Identity**: the accumulated configuration $X_t$ IS the externalized shared generative model; recovering $\beta$ from placement sequences is equivalent to recovering the collective's shared prior structure |
| VEGA-T4 | **Model Evidence Ratchet**: $\mathcal{Z}_R(X_{t+1}) \leq \mathcal{Z}_R(X_t)$ for all locally occupied regions $R$; local model evidence is non-increasing; the prior space can only be consumed, not restored |
| VEGA-T5 | **Depth Expansion as Positive $\Xi$ Spike**: register escapes are uniquely identified as isolated positive excursions in $\{\Xi(t)\}$; all other dynamics produce $\Xi(t) \leq 0$ |
| VEGA-T6 | **Residuals as Variational Error Signal**: systematic structure in $\{r(t)\}$ encodes the history of collective variational approximation gaps, not estimation noise |
| VEGA-T7 | **Attention Reallocation**: $\alpha_A(t) = \kappa \cdot I_A/(I_A + I_B(t))$; the instruction is outcompeted for variational inference resources as $I_B(t)$ grows |
| VEGA-T8 | **Invariant Behavior**: near-zero-bandwidth behaviors are shielded from variational resource competition; compliance $\to 1$ as session complexity grows |
| VEGA-T9 | **Anti-Ergodic Accumulation**: detailed balance fails everywhere; the collective inference procedure cannot converge to any stationary distribution |
| VEGA-T10 | **Founder Effect**: a richer founding prior accelerates depth expansion by compressing initial within-depth model evidence; the founding mark is the first variational update to the shared generative model |
| VEGA-T11 | **Path Divergence**: two sessions with different founding priors produce statistically distinguishable generative model trajectories with probability $\to 1$ as agent count grows |
| VEGA-T12 | **Distributed Inference**: the collective construction process is a distributed variational inference procedure in which $n$ agents jointly construct and jointly invert a shared generative model written on a shared surface |

### Open Conjectures

| ID | Statement |
|---|---|
| VEGA-C1 | **Epistemic Distance Identification**: the pressure at location $q \in \mathcal{E}$ is proportional to the Fisher-Rao distance $D_F(\theta_t, \theta_t + \delta\theta_q)$ between the current collective generative model and the model updated by incorporating contribution $q$ |
| VEGA-C2 | **Depth Expansion Sequence Universality**: the ordering of depth expansion events replicates across independent sessions with equivalent founding priors |
| VEGA-C3 | **$\Xi$ Spike Magnitude Scaling**: positive jump magnitude $|\hat{\Xi}_{\text{jump}}|$ is strictly increasing with expansion index; each successive model depth expansion reorganizes more of the generative model's evidence landscape |
| VEGA-C4 | **Bandwidth-Depth Scaling**: the maximum model depth reached by a session scales as $O(\sqrt{\bar{\kappa}} \cdot \log N)$ |
| VEGA-C5 | **Diversity Lower Bound**: $d\log\mathcal{Z}/dt \geq \alpha \cdot D_{\mathrm{VEGA}}(\mathcal{A})$; structural diversity between agents' individual generative models lower-bounds collective model evidence growth rate |
| VEGA-C6 | **Crossing Cost Hierarchy**: model depth expansion costs $C(h_i \to h_{i+1})$ are strictly increasing with $i$ in the register ordering |

### Working Hypotheses

| ID | Statement |
|---|---|
| VEGA-H1 | **Instruction Paradox**: a richer instruction has higher initial $I_A$, causing it to be outcompeted faster — richer instructions are abandoned sooner under growing $I_B(t)$ |
| VEGA-H2 | **Prior Precision and Expansion Resistance**: high-precision institutional priors elevate effective $C_{\text{expand}}$ by suppressing agents' sensitivity to the model evidence deficit at the current depth |
| VEGA-H3 | **Direct Experience and Low Prior Precision**: agents whose generative models were calibrated directly against the problem have lower prior precision, making them more sensitive to within-depth model evidence deficits and more likely to initiate depth expansion events |
| VEGA-H4 | **Propositional Founding Priors Produce Propositional Depth Expansions**: sessions with a propositional founding mark produce linguistic-register depth expansions at higher rates than sessions with neutral founding marks |
| VEGA-H5 | **Scale Universality**: the VEGA mechanism — distributed variational inference over a jointly constructed generative model — operates at all scales satisfying the four conditions: identity-expression drives, shared observability, irreversibility, no coordination payoff for similarity |

---

## Part XIV — Theoretical Summary

| Concept | Definition |
|---|---|
| $H(q, \ell;\, X_t)$ | Interaction energy = negative log generative model; the prior over agent decisions encoded in the accumulated configuration |
| $\mathcal{Z}(X_t)$ | Partition function = Bayesian model evidence; total probability mass available under the current generative model |
| $\mathcal{F}^*(X_t) = -\log \mathcal{Z}(X_t)$ | Minimum variational free energy; the irreducible free energy at the current model depth |
| $\delta\mathcal{Z}(t)$ | Per-step model evidence increment; how much each mark reorganizes the collective generative model |
| $\Xi(t) = \delta\mathcal{Z}(t)/\mathcal{Z}(X_t)$ | Fractional model evidence rate; the central non-equilibrium dynamical quantity |
| Positive $\Xi$ spike | Model depth expansion: new causal level entered, model evidence gained discontinuously |
| Negative $\Xi$ drift | Within-depth compression: prior space filling, model evidence declining locally |
| Quasi-static regime | $|\Xi(t)| \ll 1$: Gibbs approximation exact; Level I pseudolikelihood fully valid |
| Non-equilibrium regime | $|\Xi(t)| \sim 1$: prior evolving faster than agents track; residuals carry structure |
| $\{r(t)\}$ residuals | Collective variational approximation errors; second data stream encoding non-equilibrium driving |
| $\hat{\beta}$ | Quasi-static generative model parameters recovered at Level I |
| $\tau(t)$ | Attention lag: effective prior age from which agents draw under bandwidth constraint $\kappa$ |
| $D_{\mathrm{VEGA}}(\mathcal{A})$ | Mean pairwise KL divergence between agents' individual generative models; lower bounds collective model evidence growth |
| Founding prior | $X_0$ establishes initial model evidence structure before participant 1; constitutes the first variational update to the collective generative model |
| Distributed variational inference | The collective construction process: $n$ agents jointly constructing and jointly inverting a shared generative model written on a shared surface |

---

## Part XV — The Central Claim

A shared physical artifact, modified sequentially by uncoordinated agents, is a distributed variational inference machine. The artifact is not the output of the inference. It is the inference itself — externalized and written in geometry.

The energy function $H$ governing agent placement decisions IS the collective's shared generative model. The partition function $\mathcal{Z}(X_t)$ IS the Bayesian model evidence at time $t$. Each agent IS a variational inference agent approximating the exact posterior under this generative model, which they cannot compute exactly because doing so is #P-hard. The collective construction process IS a distributed variational inference procedure in which $n$ bounded approximate inference agents jointly construct and jointly invert a generative model that no single agent ever observes in its final form and that every agent contributed to constructing.

Two prior frameworks approach this object from opposite directions. The Gibbs inference approach (from statistical physics) characterizes agents as approximate samplers from below — starting from the intractability of the partition function and deriving approximate inference as the necessary biological response. The active inference approach (from Bayesian brain theory) characterizes agents as variational inference machines from above — starting from the free energy principle and deriving approximate sampling as the necessary computational consequence. They meet at the same agent, facing the same intractable problem, using the same bounded approximation strategy, for the same formal reason.

The synthesis is not a combination of two frameworks. It is the recognition that there was always one framework approached from two directions, and the convergence point — the artifact as externalized distributed variational inference over a jointly constructed generative model — was always implied by both but stated by neither.

The full characterization requires two levels of inference. Level I recovers the quasi-static generative model parameters $\hat{\beta}$ — the collective's shared prior structure — using pseudolikelihood methods that operate in the same approximate regime as the agents. Level II recovers the model evidence dynamics $\hat{\Xi}(t)$ — the non-equilibrium history of model depth expansions, secular compression, and variational approximation failures — from the systematic structure in the Level I residuals. The residuals are not noise. They are the signature of a collective inference procedure whose prior evolution rate has exceeded the agents' variational tracking capacity. They are the history of the inference, written in the deviations from the quasi-static approximation.

The collective artifact is not what the agents made. It is what the agents, collectively and without coordination, computed.

---

*Status tags: [T] = Analytic theorem · [C] = Open conjecture · [H] = Working hypothesis*

*Identifiability requires $n \geq 30$ actions per session, distributed spatial coverage, all mark types present, and continuous field documentation for Level II inference.*
