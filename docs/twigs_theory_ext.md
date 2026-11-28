# Twig loops, extended theory: routing, loop dynamics, schedules, video modes

Companion to [twigs_theory.md](twigs_theory.md) (Props 1–5) and [plans/2026-11-27-twigs-integration.md](plans/2026-11-27-twigs-integration.md). This file turns Prop. 3a ("routing") into a theorem, analyses the discrete loop as a dynamical system along the sampler (start time, readout, lock-in, loop scale $w$), treats asymmetric trunk/stem schedules, and models the video copy-source failure. Every claim is either proved, proved in a stated model (usually linear-Gaussian or a 1-D Gaussian mixture), or marked **Conjecture** / **Observation (toy only)**. Five CPU toys (`scripts/theory/`, each < 30 s) check the results numerically. Outputs are in `docs/results/theory/`.

**Status at a glance**

| # | Result | Type | Toy check |
|---|---|---|---|
| R | Routing theorem: a re-encoding can lower a pathway-limited trunk's MSE, never the Bayes MSE. Gain = conditional-variance term, bounded by the pathway loss. Zero if the fed signal is a function of the trunk's own view. | Theorem (general) | (a1) ✓ |
| R-G | Gaussian routing gain $G(t)$ of a *supplied* condition is increasing in $t$ (largest at high noise). This is unlike $\Delta(t)$, which vanishes at $t\to1$. | Theorem (Gaussian) | (a1) ✓ monotone for all $\sigma_r$ |
| R-C | Computational routing: a nonlinear readout of the trunk's own view (argmax, twig probability) fed back to an under-expressive trunk recovers up to the full class-to-Bayes gap. | Proposition (mixture, exact) | (a2) ✓ soft readout reaches Bayes exactly |
| M | The R5 measurement (true vs shuffled stem) satisfies penalty $= \Delta + (\ge 0)$, so penalty $\ge\Delta$, and penalty $\ge 2\Delta$ for Gaussians. A penalty ≈ 0 does certify $\Delta\approx0$. | Lemma (general) | (a1) ✓ ratio 2.2 at the peak |
| U | Content-use diagnostic: for feedback-additive trunks, shuffle penalty $=2\,\mathrm{Var}f_2(\hat y)$ and off penalty $=\mathbb E(f_2(\hat y)-f_2(0))^2$. Stage 1's "off hurts, shuffle doesn't" means the trunk used the channel as a bias. | Lemma | (a2) ✓ |
| J | Plug-in loop: re-reading $\mathbb E[z\mid x_t]$ every step is *exactly* Bayes iff the conditional denoiser is affine in the stem. Otherwise the error is a Jensen gap. | Lemma | (c2) ✓ |
| L | Readout taxonomy. A frozen posterior-mean read shrinks layout variance by exactly $\mathrm{Var}(z\mid x_{t_s})$. Argmax collapses toward the majority mode when started early. Sampling is exact. Argmax re-reads lock in once $\rho_{t_s}^2\ge 2\lvert\log(\pi_1/\pi_2)\rvert$. | Props (Gaussian / mixture) | (c1, c2) ✓, including the predicted lock-in threshold $t_s\approx0.75$ |
| S | Per-step loop window: feeding helps at $t$ iff $\varepsilon(t)<\varepsilon_{\rm crit}(t)$, with $\varepsilon_{\rm crit}\approx G/L^2$ (orthogonal errors) or $G^2/(4L^2R)$ (worst case). | Theorem | (c1) ✓ for argmax (pred. 0.58–0.60, emp. 0.60); ✗ for a noisy readout |
| K | Start-time bound: $\mathrm{KL}(\text{gen}\,\Vert\,p_0)\le \mathrm{KL}(q_{t_s}\Vert p_{t_s}) + \mathbb E_q\mathrm{KL}(\hat r\Vert r)$. The relevant stem error is *miscalibration*, not inaccuracy. | Theorem (general) | (c1) ✓ argmin matches for all 3 readouts (0.60 / 0.75 / 0.95 vs 0.90) |
| W | Optimal loop scale $w^*$ = projection coefficient. $w^*=1$ for a correctly trained branch, and $w^*=(\sigma^2+\varepsilon_{\rm tr})/(\sigma^2+\varepsilon_{\rm f})$ (gain ratio). $w^*=0$ for shuffled stems. | Theorem + Gaussian corollary | (b) ✓ all 8 cases within MC error |
| A | $\Delta(t_x,t_y)$ is non-increasing in the stem noise $t_y$ for *any* law. In the Gaussian it is non-decreasing in $t_x$. With exact networks the schedule is irrelevant. With one-sided limitations the non-reader should lead. | Theorem / Prop. | (e) ✓; two-sided: synchronous is *worst* (no interior optimum found) |
| V | Video copy-source = mixture mode weights. A tempered condition ($\beta<1$) inflates the stay weight. A twig re-encoding fed with $w^*=1-\beta$ restores the Bayes editor exactly. A late loop cannot switch the mode. | Prop. (Gaussian mixture, exact) | (d) ✓ 0.3712 vs 0.3712 |

---

## 0. Setting and extra notation

As in `twigs_theory.md`: $x_t=(1-t)x_0+t\varepsilon$, $y_t=(1-t)y_0+t\varepsilon_y$, conditions $c$. $D^*(\cdot)=\mathbb E[x_0\mid\cdot]$, and $\lambda_t=((1-t)/t)^2$ is the trunk SNR. Since $x_t/(1-t)=x_0+\lambda_t^{-1/2}\varepsilon$ with $\varepsilon$ independent of everything, observing $x_t$ is a Gaussian channel on $x_0$.

- **View.** A trunk network does not see $(x_t,c)$ itself but a *view* $V=\pi_t(x_t,c)$. The pathway $\pi$ may lose information (a lossy encoder of the seg map) or be a garbling (modelled as an independent-noise channel $c+\xi$).
- **Class.** $\mathcal F(V)=\{f(V): f\in\mathcal G\}$. The risk is $R_{\mathcal G}(V)=\inf_{f\in\mathcal G}\mathbb E\|x_0-f(V)\|^2$. With $\mathcal G$ = all measurable functions, $R(V)=\mathbb E\|x_0-\mathbb E[x_0\mid V]\|^2$.
- **Readout.** A twig/stem estimate $\hat y=g(\cdot)$, and the loop's map $\Phi$ from a stem estimate to a condition (class list, partial seg, mask).

Throughout, "MSE" means $x_0$-prediction MSE at a fixed $t$. Sample-quality statements (Section 2.4) use KL.

---

## 1. Routing (formalising Prop. 3a)

### Theorem R (routing)

Let $V=\pi(x_t,c)$ be the trunk's view and $\hat y=g(x_t,c)$ a deterministic re-encoding. Let $V'=(V,q(\hat y))$ be the view after routing $\hat y$ through a second pathway $q$.

1. **Bayes invariance.** $\mathbb E[x_0\mid x_t,c,\hat y]=\mathbb E[x_0\mid x_t,c]$ (Prop. 3).
2. **Gain = conditional variance.** For $\mathcal G$ = all measurable functions,
   $$\mathrm{Gain}:=R(V)-R(V')=\mathbb E\big\|\mathbb E[x_0\mid V']-\mathbb E[x_0\mid V]\big\|^2\ \ge 0 .$$
3. **Ceiling.** $\mathrm{Gain}\le \mathrm{PL}:=R(V)-R(x_t,c)=\mathbb E\|\mathbb E[x_0\mid x_t,c]-\mathbb E[x_0\mid V]\|^2$, the *pathway loss*. Equality holds iff $V'$ is sufficient for $x_0$ relative to $(x_t,c)$.
4. **No self-routing for unrestricted classes.** If $\hat y$ is $\sigma(V)$-measurable (the twig reads only the trunk's own view), then Gain $=0$.
5. **Computational routing for restricted classes.** Let $\mathcal G$ be affine, $\hat y$ scalar, and write $\tilde a=a-\mathrm{Lin}(a\mid V)$ for linear residuals. Then
   $$\mathrm{Gain}_{\rm aff}=\frac{\|\mathrm{Cov}(\tilde x_0,\tilde{\hat y})\|^2}{\mathrm{Var}(\tilde{\hat y})},$$
   which can be $>0$ even when $\hat y$ is $V$-measurable. This requires $\hat y$ to be nonlinear in $V$ and correlated with the affine residual. Its ceiling is $R_{\rm aff}(V)-R(V)$.

**Proof.**
1. This is Prop. 3.
2. $\sigma(V)\subset\sigma(V')$. By the tower property, $\mathbb E[x_0\mid V]=\mathbb E[\mathbb E[x_0\mid V']\mid V]$, and Pythagoras in $L^2$ gives the identity.
3. $\sigma(V')\subset\sigma(x_t,c)$, because $\hat y=g(x_t,c)$ and $q$ is deterministic. So $R(V')\ge R(x_t,c)$, and the ceiling follows. Equality holds iff $\mathbb E[x_0\mid V']=\mathbb E[x_0\mid x_t,c]$ a.s.
4. $\sigma(V')=\sigma(V)$.
5. Regressing $x_0$ on $(V,\hat y)$ is equivalent to regressing $\tilde x_0$ on $\tilde{\hat y}$ (Frisch–Waugh–Lovell). ∎

**What this says.** Routing is *view enlargement*. A loop helps a limited trunk exactly when the fed signal contains information about $x_0$ that the trunk's view lost (items 2–3, the H6 case: the seg pathway loses class identity, and the text pathway does not). It can also help when the trunk's class cannot compute a nonlinear statistic of its own view (item 5, the "twig argmax" case). If the twig is just another linear readout of the trunk's own view, routing gives nothing.

### Theorem R-G (Gaussian routing gain of a supplied condition)

Assume $(x_0,c,h(c))$ are jointly Gaussian, with $\Sigma_c=\mathrm{Cov}(x_0\mid c)$ and $\Sigma_h=\mathrm{Cov}(x_0\mid h(c))$ invertible, where $h$ is the lossy pathway. Then for the Bayes-within-view trunks,
$$G(t)=R(x_t,h(c))-R(x_t,c)=\mathrm{tr}\big[(\Sigma_h^{-1}+\lambda_tI)^{-1}-(\Sigma_c^{-1}+\lambda_tI)^{-1}\big],$$
and $G$ is **non-decreasing in $t$**, with $G(0^+)=0$ and $G(1^-)=\mathrm{tr}(\Sigma_h-\Sigma_c)$.

The same formula gives the value of an *unsupplied noisy stem* (Prop. 2) once $\Sigma_h\to\Sigma_c$ and $\Sigma_c\to\Sigma_{c,y_t}=\mathrm{Cov}(x_0\mid c,y_t)$:
$$\Delta(t)=\mathrm{tr}\big[(\Sigma_c^{-1}+\lambda_tI)^{-1}-(\Sigma_{c,y_t}^{-1}+\lambda_tI)^{-1}\big].$$

**Proof.**
- Conditional on $V\in\{c,h(c)\}$, $x_0$ is Gaussian with covariance $\Sigma_V$, and $x_t/(1-t)$ is $x_0$ plus independent noise of precision $\lambda_t$. So $\mathrm{Cov}(x_0\mid V,x_t)=(\Sigma_V^{-1}+\lambda_tI)^{-1}$.
- $\frac{d}{d\lambda}\mathrm{tr}(A^{-1}+\lambda I)^{-1}=-\mathrm{tr}(A^{-1}+\lambda I)^{-2}$. With $P_h=(\Sigma_h^{-1}+\lambda I)^{-1}\succeq P_c=(\Sigma_c^{-1}+\lambda I)^{-1}$ (since $\Sigma_h\succeq\Sigma_c$),
  $$\tfrac{dG}{d\lambda}=-\mathrm{tr}(P_h^2-P_c^2)=-\mathrm{tr}\big((P_h-P_c)(P_h+P_c)\big)\le0 .$$
  The last step uses that the trace of a product of two PSD matrices is non-negative. $\lambda_t$ decreases in $t$.
- For the $\Delta$ form, $\Sigma_{c,y_t}\to\Sigma_c$ as $t\to1$, which is why $\Delta$ vanishes at both ends. ∎

**Consequence (testable).** Routing a *supplied* condition into a better pathway (H6 class words; T-R partial seg) is worth most in $x_0$-MSE at **high noise / early steps**. An unsupplied stem's value instead peaks mid-trajectory.

### Proposition R-C (computational routing, exact in a symmetric mixture)

Let $x_0=s\mu+\sigma_0 n$ with $s=\pm1$ equiprobable. Then $\mathbb E[x_0\mid x_t]=a_tx_t+b_t\tanh(\ell_t(x_t)/2)$, where $\ell_t=2(1-t)\mu x_t/v_t$ is the Bayes log-odds and $v_t=(1-t)^2\sigma_0^2+t^2$.

So an affine trunk fed the twig's posterior $\tanh(\ell_t/2)$ as an extra input **is** the Bayes denoiser, and Gain = $R_{\rm aff}-R_{\rm Bayes}$, the full ceiling of R(5).

**Proof.** $\mathbb E[x_0\mid x_t,s]=s\mu+\frac{(1-t)\sigma_0^2}{v_t}(x_t-(1-t)s\mu)$ is affine in $(x_t,s)$, and $\mathbb E[s\mid x_t]=\tanh(\ell_t/2)$. ∎

### Lemma M (what the R5 "true vs shuffled stem" measurement estimates)

Let $D(x,c,y)=\mathbb E[x_0\mid x_t,c,y_t]$, and let $y'$ be another image's stem state at the same $t$, independent of $(x_0,x_t,c,y_t)$ with the same marginal. Write $\bar D=\mathbb E[D\mid x_t,c]$. Then
$$\text{penalty}:=\mathbb E\|x_0-D(x,c,y')\|^2-\mathbb E\|x_0-D(x,c,y)\|^2=\Delta(t)+\mathbb E\|D(x,c,y')-\bar D(x,c)\|^2\ \ge\ \Delta(t).$$
In the linear-Gaussian case, with $K_y$ the stem coefficient,
$$\text{penalty}=2\,\mathrm{tr}(K_y\Sigma_{y_t}K_y^\top)=2\Delta+2\,\mathrm{tr}(K_y\mathrm{Cov}(\mathbb E[y_t\mid x_t,c])K_y^\top)\ \ge 2\Delta .$$

**Proof.**
- $\mathbb E[x_0\mid x,c,y,y']=D(x,c,y)$ because $y'$ is independent. So the cross term in $\|(x_0-D(y))+(D(y)-D(y'))\|^2$ vanishes, and penalty $=\mathbb E\|D(y)-D(y')\|^2$.
- Expand around $\bar D$. Given $(x,c)$, $y$ and $y'$ are independent, so $\mathbb E[D(y)-\bar D\mid x,c,y']=0$ and the cross term vanishes again. ∎

**Consequences for R5-THEORY.**
1. On seg-supplied subsets the measured penalty is ≈ 0, which *certifies* $\Delta\approx0$ for the trained network (penalty $\ge\Delta$). Prop. 1 is confirmed legitimately.
2. On seg-absent subsets the measured 0.26% relative gain is an **upper bound** on the network's $\Delta$ (Gaussian heuristic: $\Delta\lesssim$ penalty/2 ≈ 0.13%).
3. In toy (a1) the penalty peaks *earlier* than $\Delta$ (0.58 vs 0.64). So the true $\Delta$ peak may sit at or slightly later than the measured 0.65–0.8. This is only a weak, model-dependent remark.

### Lemma U (content-use diagnostic, explains Stage 1)

Let the trunk be additive in the feedback, $f(V,\hat y)=f_1(V)+f_2(\hat y)$, optimal in its class, with constants in the class. Then

- shuffling $\hat y$ (independent copy) costs $2\,\mathrm{Var}(f_2(\hat y))$;
- switching it off ($\hat y=0$) costs $\mathbb E(f_2(\hat y)-f_2(0))^2$.

**Proof.** The first-order conditions give $\mathbb E[\mathrm{res}\mid\hat y]=0$ and $\mathbb E[\mathrm{res}]=0$. Expand as in Lemma M. ∎

So "off hurts, shuffle barely matters" (Stage 1, variant C) means $\mathrm{Var} f_2(\hat y)\approx0$ but $f_2(\hat y)\ne f_2(0)$: **C used the feedback channel as a learned bias/normalisation, not as information.** This is a sharper statement than "amortised computation". (Non-additive trunks only approximately follow these formulas.)

### Toy (a): numbers

Script `toy_a_delta_routing.py`. Linear-Gaussian model: layout $z\in\mathbb R^4$, $x_0=Az+0.5n\in\mathbb R^{16}$, stem $y_0=z$, caption $c_{\rm text}=u^\top z+0.5\eta$. Figure: `docs/results/theory/toy_a1_delta_routing.png`.

- **Prop. 1 ✓.** $\Delta\le10^{-12}$ for seg and text+seg supplied, at every $t$.
- **Prop. 2 ✓.** None: peak $\Delta=0.747$ at $t=0.66$. Text: peak $0.579$ at $t=0.64$, relative 8.2% of MSE. The toy's stem is far more informative than the real one (0.26%), so compare shapes, not magnitudes.
- The unified formula matches direct conditioning to $2\times10^{-12}$.
- **Lemma M ✓.** penalty/$\Delta$ = 2.2 at the peak. Monte Carlo with OLS-trained denoisers (40k samples; table in `toy_a1_mc_check.csv`):

  | t | $\Delta$ closed | $\Delta$ MC | penalty closed | penalty MC |
  |---|---|---|---|---|
  | 0.35 | 0.162 | 0.165 | 0.903 | 0.914 |
  | 0.65 | 0.579 | 0.585 | 1.286 | 1.295 |
  | 0.90 | 0.092 | 0.092 | 0.185 | 0.186 |

  The seg-supplied MC values are ≤ 0.002.
- **R-G ✓.** The routing gain is monotone in $t$ for $\sigma_r\in\{0.3,1,3\}$, with $G(0.1)\approx0.002$ and $G(0.98)=1.10/6.68/12.02$. Its shape (rising to $t=1$) differs from $\Delta(t)$ (interior peak), as the theorem predicts.
- **R-C ✓** (`toy_a2_computational_routing.csv`, mixture $\mu=2,\sigma_0=0.5$):

  | t | affine | + argmax | + twig prob | Bayes |
  |---|---|---|---|---|
  | 0.50 | 0.805 | 0.528 | 0.479 | 0.479 |
  | 0.60 | 1.470 | 1.275 | 1.191 | 1.191 |

  The argmax readout recovers most of the gap and the soft readout recovers all of it.
- **Lemma U ✓** (`toy_a2_content_use.csv`):

  | Feedback channel | Shuffle penalty (formula) | Off penalty (formula) |
  |---|---|---|
  | Argmax content | 1.099 (1.095) | 0.609 (0.609) |
  | Content-free channel used as a bias | −0.0002 (0.0005) | 0.094 (0.094) |

  The second row reproduces the Stage 1 pattern.

---

## 2. Loop dynamics along the trajectory

The discrete loop is $c_{k+1}=\Phi(\hat S_{t_k}(x_{t_k},c_k))$, with the trunk sampled under $c_k$ between loop points. Three questions: does it converge, what does it converge *to* (lock-in), and when should it start.

### 2.1 Frozen-$t$ iteration (contraction)

**Lemma F.** At a fixed state $x$, let $T(c)=\Phi(\hat S(x,c))$ with $\mathrm{Lip}(\Phi)\,\mathrm{Lip}_c(\hat S)=\kappa<1$. Then $T$ has a unique fixed point $c^*$, with $\|c_k-c^*\|\le\kappa^k\|c_0-c^*\|$ and $\|c^*-T(c_0)\|\le\frac{\kappa}{1-\kappa}\|T(c_0)-c_0\|$ (Banach).

$\mathrm{Lip}_c(\hat S)$ is the twig's "echo": how much it copies the fed condition back. In our models the twig reads trunk features that see the prompt, so echo is plausible. With $\kappa\ge1$ there is no guarantee. With $\Phi$ = union (Prop. 5) the map is monotone, not contractive, and every reached list is absorbing.

**Along the trajectory** the trunk also *obeys* the condition: $x_{t_{k+1}}$ moves toward states consistent with $c_k$, so the next readout is pulled toward $c_k$. Late in sampling, obedience makes almost any condition self-confirming (Prop. L3). The loop's fixed point is then whatever was read first.

### 2.2 Readouts: plug-in, argmax, sample

**Lemma J (plug-in exactness).** Let $D(x_t,z)=\mathbb E[x_0\mid x_t,z]$ and $\hat z=\mathbb E[z\mid x_t]$. Then $D(x_t,\hat z)=\mathbb E[x_0\mid x_t]$ for all $x_t$ if $D(x_t,\cdot)$ is affine in $z$. In general the plug-in risk is $R_{\rm Bayes}+\mathbb E\|D(x_t,\mathbb E[z\mid x_t])-\mathbb E[D(x_t,z)\mid x_t]\|^2$, a Jensen gap.

*Proof.* Tower property and linearity of expectation; the extra risk follows from Pythagoras. ∎

Hence a loop that **re-reads the posterior mean at every step** is harmless (exact) in linear-Gaussian models. The harm comes from **freezing** a read or from **nonlinear readouts**.

**Prop. L2 (frozen posterior-mean read shrinks diversity).** Take $x_0=z+u$, Gaussian. Suppose the loop reads $c=\mathbb E[z\mid x_{t_s}]$ once, and the trunk then follows the exact conditional flow given $z=c$. Then the generated layout has
$$\mathrm{Var}(c)=\mathrm{Var}(z)-\mathrm{Var}(z\mid x_{t_s})\quad(\text{law of total variance}).$$
The diversity loss equals the posterior variance at the read time, which grows with $t_s$. A *sampled* read $c\sim p(z\mid x_{t_s})$ is exact (it is an ancestral step).

**Prop. L1 (argmax collapses early).** With a mixture over labels $k$, an argmax read at $t_s$ followed by the exact conditional flow generates label $k$ with probability $\tilde\pi_k(t_s)=P_{q_{t_s}}(\arg\max_j r_j(x)=k)$. As $t_s\to1$, $r\to\pi$ and $\tilde\pi\to\delta_{\arg\max\pi}$ (full collapse to the majority mode). As $t_s\to0$, $\tilde\pi\to\pi$ if $q_{t_s}=p_{t_s}$.

**Prop. L3 (lock-in threshold, two equal-variance components).**
- Setup: $x_0\sim\pi_1N(\mu_1,\sigma_0^2)+\pi_2N(\mu_2,\sigma_0^2)$. After an argmax read $k$ at $t_s$, the trunk follows the exact conditional PF-ODE given $k$, and argmax is re-read at every later step.
- Notation: $s_t^2=(1-t)^2\sigma_0^2+t^2$ and $\rho_t=(1-t)|\mu_1-\mu_2|/s_t$.
- Claim: if $\rho_{t_s}^2\ge2|\log(\pi_1/\pi_2)|$, the re-read label never changes.

*Proof.*
- The conditional flow of a Gaussian is affine and preserves the standardised coordinate $\xi=(x_t-(1-t)\mu_k)/s_t$.
- The log-odds of $k$ at $x_t$ is $\ell_t=\log(\pi_k/\pi_j)+\rho_t^2/2+\rho_t\xi$, a convex quadratic in $\rho$, and $\rho_t$ increases as $t\downarrow$.
- If $\xi\ge-\rho_{t_s}$, $\ell$ is increasing along the flow.
- If $\xi<-\rho_{t_s}$, then $\ell_{t_s}<\log(\pi_k/\pi_j)-\rho_{t_s}^2/2\le0$, which contradicts the read. ∎

### 2.3 Start time I: per-step risk window

**Theorem S.** Let $f(x_t,\cdot)$ be the trunk's stem-reading branch, $L$-Lipschitz in the stem. Define
- $R_{\rm none}(t)$: risk without the stem;
- $R_{\rm or}(t)=\mathbb E\|x_0-f(x_t,y)\|^2$: risk with the oracle stem;
- $G=R_{\rm none}-R_{\rm or}$;
- $\varepsilon(t)=\mathbb E\|y-\hat y\|^2$: the stem error.

Then:
1. $R_{\rm fed}\le(\sqrt{R_{\rm or}}+L\sqrt{\varepsilon})^2$. So feeding $\hat y$ lowers the step risk whenever
   $$\varepsilon(t)<\varepsilon_{\rm crit}(t)=\frac{(\sqrt{R_{\rm or}+G}-\sqrt{R_{\rm or}})^2}{L^2}\approx\frac{G^2}{4L^2R_{\rm or}} .$$
2. If the stem error is orthogonal to the oracle residual (e.g. $\hat y=y+$ independent noise and $f(x,y)=\mathbb E[x_0\mid x,y]$), then $R_{\rm fed}\le R_{\rm or}+L^2\varepsilon$ and $\varepsilon_{\rm crit}=G/L^2$.
3. For the Bayes trunk and any $x_t$-measurable $\hat y$, the condition can never hold (Prop. 3), so $G$ must come from routing.

*Proof.* (1) Minkowski, $\|x_0-f(\hat y)\|\le\|x_0-f(y)\|+L\|y-\hat y\|$. (2) The cross term vanishes. (3) $R_{\rm fed}\ge R(x_t)=R_{\rm none}$. ∎

**Link to Props 2 and 4.**
- For a trunk that is Bayes except that it is stem-blind, $G=\Delta(t)$. The rule then reads: **loop at $t$ iff $\varepsilon(t)L^2<\Delta(t)$** (orthogonal errors) or $<\Delta^2/(4R)$ (worst case).
- $\Delta\to0$ at both ends and $\varepsilon(t)$ grows with $t$, so the window is $[t_{\rm lo},t^*]$. The optimal start is its upper edge $t^*$, the last down-crossing of $\Delta-L^2\varepsilon$. Summing per-step risks gives $V(t_s)=\int_0^{t_s}(R_{\rm none}-R_{\rm fed})\,dt$ with the same argmax.
- With the R5 numbers (measured penalty ≈ 0.0023 at MSE ≈ 0.49 for text, $t=0.8$), the worst-case $\varepsilon_{\rm crit}\approx(0.0023)^2/(4\cdot0.49\,L^2)\approx3\times10^{-6}/L^2$. That is essentially zero, so **feeding the twig's own noisy seg state as continuous features cannot help through information**. This matches C = B.
- **Caveat:** step risks are a proxy. Theorem K is the sample-level statement.

### 2.4 Start time II: a sample-level bound

**Theorem K.** Suppose:
- the sampler reaches $x_{t_s}\sim q_{t_s}$ (limited trunk before the loop);
- it draws a label/condition $\hat z\sim\hat r(\cdot\mid x_{t_s})$ (argmax = point mass, a noisy twig = a randomised kernel);
- it then runs the exact conditional flow $\Phi_{\hat z}$ (the PF-ODE of $p(x\mid z)$, i.e. a perfect conditional pathway).

Then
$$\mathrm{KL}\big(\mathrm{Law}(x_0^{\rm gen})\,\Vert\,p_0\big)\ \le\ \underbrace{\mathrm{KL}(q_{t_s}\Vert p_{t_s})}_{\text{limited trunk before }t_s}\ +\ \underbrace{\mathbb E_{x\sim q_{t_s}}\mathrm{KL}\big(\hat r(\cdot\mid x)\,\Vert\,p(z\mid x_{t_s}=x)\big)}_{\text{readout miscalibration at }t_s}.$$

*Proof.*
- Chain rule: $\mathrm{KL}(q\otimes\hat r\,\Vert\,p\otimes r)=\mathrm{KL}(q\Vert p)+\mathbb E_q\mathrm{KL}(\hat r\Vert r)$.
- $p_{t_s}(x)r(z\mid x)=p(z)p_{t_s}(x\mid z)$, and $\Phi_z$ pushes $p_{t_s}(\cdot\mid z)$ to $p_0(\cdot\mid z)$. So the map $(x,z)\mapsto\Phi_z(x)$ sends $p\otimes r$ to $p_0$ and $q\otimes\hat r$ to the generated law.
- Data processing completes the proof. ∎

**Reading.**
- The first term grows as the loop starts *later*, because more of the trajectory is run by the limited trunk. For SDE samplers it is bounded by Girsanov as in Prop. 4. For ODE samplers we do not have a clean bound, which is an open assumption.
- The second term grows as the loop starts *earlier* for argmax readouts: $\mathrm{KL}(\delta_{\arg\max}\Vert r)=-\log\max_kr_k$.
- The stem "error" that matters for sample quality is **miscalibration of the readout's law**, not its accuracy. A sampled readout has accuracy below 1 but zero second term.

### Toy (c): numbers

Script `toy_c_loop_start.py`; figure `toy_c1_loop_start.png`.

Setup: $x_0\sim0.7N(2,0.5^2)+0.3N(-2,0.5^2)$. The trunk is affine (cannot represent the mixture) and the conditional pathway is exact. Euler PF-ODE, 100 steps, 60k samples.

**Baselines.**

| Trunk | W1 | Hybrid rate |
|---|---|---|
| Affine only | 0.742 | 27.7% |
| Bayes | 0.023 | 0.27% |

**Best loop start per readout.**

| Readout | Emp. best $t_s$ (W1) | Best W1 | Theorem S prediction | Theorem K argmin | Emp. KL argmin |
|---|---|---|---|---|---|
| argmax once | 0.60 | 0.117 | 0.58 (integrated) / 0.60 (window edge) | 0.60 | 0.60 |
| noisy twig ($\sigma=1$) argmax | 0.75 | 0.023 | 0.02 ✗ | 0.75 | 0.75 |
| posterior sample | 0.90 (flat ≥ 0.75) | 0.007 | n/a | 0.95 | 0.90 |

- **Theorem S** gets the deterministic readout right and fails for the noisy twig. The twig's input noise randomises the label, which repairs the argmax collapse; per-step MSE penalises this, but distribution matching rewards it.
- **Theorem K** gets all three right. The bound holds up to the histogram-KL floor of ≈ 0.02. Example at $t_s=0.6$, argmax: bound 0.182, empirical 0.194.
- **Prop. L1 ✓.** An early argmax start collapses to the majority mode: $P(\text{major})=0.975$ at $t_s=0.9$ and 1.0 at 0.95 (true value 0.7). A late start leaves hybrids: 19% at $t_s=0.2$.
- **Prop. L3 ✓.** The threshold $\rho^2\ge2\log(0.7/0.3)$ gives $\rho\ge1.30$, i.e. $t_s\lesssim0.75$ ($\rho_{0.75}=1.31$, $\rho_{0.8}=0.99$). The re-read switch rate is exactly 0 for every $t_s\le0.75$, and 1.0 / 5.0 / 10.2 / 10.8% at $t_s=0.80/0.85/0.90/0.95$.
- **Prop. L2 ✓** (`toy_c2_gaussian_plugin.csv`, $x_0=z+u$, $\mathrm{Var}\,z=1$, $\mathrm{Var}\,u=0.25$).

  Generated layout variance after a frozen read:

  | $t_s$ | Generated | Predicted |
  |---|---|---|
  | 0.2 | 0.746 | 0.762 |
  | 0.6 | 0.281 | 0.286 |
  | 0.8 | 0.058 | 0.058 |

  The residual gap is Euler error. The generated $\mathrm{Var}\,x_0$ collapses from 1.25 to 0.30 at $t_s=0.95$. Re-reading every step (Lemma J) keeps $\mathrm{Var}\,x_0\approx1.21$–1.23, and a sampled read gives 1.22–1.24.

### 2.5 The loop guidance scale $w$

$\hat x_w=v_0+w(v_1-v_0)$, with $v_0$ the no-loop prediction and $v_1$ the loop branch.

**Theorem W.**
1. $\mathrm{MSE}(w)$ is quadratic in $w$, minimised at
   $$w^*=\frac{\mathbb E\langle x_0-v_0,\,v_1-v_0\rangle}{\mathbb E\|v_1-v_0\|^2},\qquad \mathrm{MSE}(0)-\mathrm{MSE}(w^*)=\frac{(\mathbb E\langle x_0-v_0,v_1-v_0\rangle)^2}{\mathbb E\|v_1-v_0\|^2}.$$
2. **Sign.** $w^*>0$ iff $\mathbb E\|x_0-v_0\|^2>\mathbb E\langle x_0-v_0,x_0-v_1\rangle$. $\mathrm{MSE}(v_1)<\mathrm{MSE}(v_0)$ is sufficient.
3. **Nested posterior means** ($v_0=\mathbb E[x_0\mid U]$, $v_1=\mathbb E[x_0\mid U,Y]$, branch fed the signal it was trained on): $w^*=1$ exactly.
4. **Information-free feedback** ($v_1-v_0$ independent of $(x_0,U)$, mean zero, e.g. a shuffled stem): $w^*=0$, and any $w\neq0$ hurts.
5. **Gain ratio (linear branch).** Let the branch be $v_1=v_0+K(\hat y-\mathbb E[y\mid U])$, trained on stems $y+\eta_{\rm tr}$ ($\mathrm{Var}=\varepsilon_{\rm tr}$) and fed $y+\eta_{\rm f}$ ($\mathrm{Var}=\varepsilon_{\rm f}$), with the noises independent. Then
   $$w^*=\frac{\sigma^2+\varepsilon_{\rm tr}}{\sigma^2+\varepsilon_{\rm f}},\qquad\sigma^2=\mathrm{Var}(y\mid U).$$
   In general, $w^*$ = (optimal gain for the fed signal) / (gain the branch learned).

*Proof.*
- (1)–(2): minimise the quadratic.
- (3): $x_0-v_1\perp v_1-v_0$ (projection), so $\mathbb E\langle x_0-v_0,v_1-v_0\rangle=\mathbb E\|v_1-v_0\|^2$.
- (4): the cross term factorises to 0.
- (5): $K=\gamma/(\sigma^2+\varepsilon_{\rm tr})$ with $\gamma=\mathrm{Cov}(x_0,y\mid U)$; the numerator is $K^\top\gamma$ and the denominator is $\|K\|^2(\sigma^2+\varepsilon_{\rm f})$. ∎

**Prediction.**
- $w^*>1$ only when the fed stem is *more reliable per unit deviation* than the stems the branch was trained on.
- $w^*<1$ when it is less reliable. This is the T-B case: trained on GT lists (list dropout), fed twig lists with precision 0.63–0.81.
- $w^*\approx1$ with loop-aware training (T-L).
- **Caveat:** this is an MSE / posterior-mean statement. CFG-like sharpening ($p(x)p(c\mid x)^w$) can prefer $w>w^*$ on adherence metrics, just as CFG $>1$ is MSE-suboptimal.

### Toy (b): numbers

Script `toy_b_wstar.py`; figure `toy_b_wstar.png`. Linear-Gaussian model at $t=0.65$, caption supplied, scalar stem, $\sigma^2=0.462$, 200k MC samples.

| Case | Predicted $w^*$ | Projection (MC) | Sweep argmin |
|---|---|---|---|
| Oracle stem, trained clean | 1 | 0.989 | 0.99 |
| Fed noise $\varepsilon_f=0.5\sigma^2$, trained clean | 0.667 | 0.658 | 0.66 |
| Fed noise $\varepsilon_f=2\sigma^2$, trained clean | 0.333 | 0.329 | 0.33 |
| Oracle fed, trained with $\varepsilon_{\rm tr}=\sigma^2$ | 2 | 1.978 | 1.98 |
| Loop-aware ($\varepsilon_{\rm tr}=\varepsilon_f=\sigma^2$) | 1 | 0.987 | 0.99 |
| Shuffled stem | 0 | −0.005 | −0.01 |
| Routing: limited trunk, clean-stem branch, fed twig estimate | 1.072 (exact) | 1.073 | 1.07 |
| Routing: noisy-state branch, fed twig estimate | 11.58 (exact) | 11.59 | 11.59 |

- MC SE ≈ 1.5%. The shuffled stem at $w=1$ costs +3.1% MSE.
- For the Bayes trunk fed its own estimate, $v_1\equiv v_0$ (coefficient difference 0.0, Prop. 3).
- The last row is a warning. A branch trained on *noisy stem states* but fed a *posterior-mean* estimate under-reacts by 11×. Matching the train/test stem format matters more than the scale.

---

## 3. Asymmetric trunk/stem schedules

**Theorem A (monotonicity in stem noise, any law).** For fixed $t_x$ and conditions $c$, $s\mapsto R(x_{t_x},y_s,c)$ is non-decreasing. Hence $\Delta(t_x,t_y)$ is **non-increasing in $t_y$**: a less noisy stem is never less valuable.

*Proof.*
- For $s<s'$, $\frac{y_{s'}}{1-s'}\overset{d}{=}\frac{y_s}{1-s}+\tilde\sigma\tilde\varepsilon$ jointly with $(x_0,x_t,c)$, where $\tilde\sigma^2=(\tfrac{s'}{1-s'})^2-(\tfrac{s}{1-s})^2$ and $\tilde\varepsilon$ is independent of everything (Gaussian variances add).
- So $y_{s'}$ is a garbling of $y_s$, and $R(x_t,y_{s'},c)=R(x_t,y_s+\text{indep.},c)\ge R(x_t,y_s,c)$. ∎

Monotonicity in $t_x$ at fixed $t_y$ is **not** general: synergistic (XOR-like) laws can break it. In the Gaussian it holds:

**Prop. A-G.**
$$\Delta(t_x,t_y)=\mathrm{tr}\big[(\Sigma_c^{-1}+\lambda_{t_x}I)^{-1}-(\Sigma_{c,y_{t_y}}^{-1}+\lambda_{t_x}I)^{-1}\big]$$
is non-increasing in $t_y$ and non-decreasing in $t_x$ (proof as in R-G). It is maximal at $(t_x\to1,t_y\to0)$, the clean stem with a fully noisy trunk, where it equals $\mathrm{tr}(\Sigma_c-\Sigma_{c,y_0})$.

The synchronous schedule $t_y=t_x$ trades the two monotone effects, which produces Prop. 2's interior peak. Running the stem ahead ($t_y=t_x^\gamma$, $\gamma>1$) increases $\Delta$ everywhere and moves the peak to larger $t_x$.

**Prop. A-J (does the offset matter for generation?).**
1. With exact conditional denoisers for both trunk and stem, *every* monotone schedule $(t_x(\tau),t_y(\tau))$ from $(1,1)$ to $(0,0)$ yields the exact joint. Its PF-ODE is the flow of a valid stochastic interpolant (Albergo and Vanden-Eijnden). **The information gain of Theorem A does not translate into better samples for exact models.**
2. If the trunk ignores the stem, the $x$-marginal is exact for every schedule. The joint is exact in the cascade limit where the trunk finishes first and the stem then runs given clean $x_0$ (if the stem reads the trunk exactly). Symmetrically, if the stem ignores the trunk, the stem should finish first.

   *Proof.* In the cascade the follower's flow is the exact conditional PF-ODE given the leader's clean sample. ∎
3. **Observation (toy only).** With both networks reading the other through noisy pathways, no interior optimum appeared. The symmetric case is *worst* at the synchronous schedule. In the asymmetric case the poorer reader should lead.

   **Conjecture:** in linear-Gaussian models with lossy cross-pathways, the optimal schedule is a cascade in which the side that reads the other *worse* leads.

### Toy (e): numbers

Script `toy_e_asym_schedule.py`; figure `toy_e_asym_schedule.png`.

- **e1 (Gaussian $\Delta$ grid).** Monotone in $t_y$ ✓ and in $t_x$ ✓ over the full 49×49 grid.

  | Schedule | Peak $t_x$ | Peak $\Delta$ |
  |---|---|---|
  | $\gamma=0.5$ | 0.66 | 0.13 |
  | $\gamma=1$ | 0.64 | 0.58 |
  | $\gamma=2$ | 0.68 | 2.16 |
  | $\gamma=4$ | 0.74 | 4.86 |

- **e2 (joint W2 to the true $(x_0,y_0)$, $\rho=0.8$, exact covariance propagation).**

  | Setting | Result |
  |---|---|
  | Exact networks | W2 ≤ 0.001 for all $\gamma\in[1/8,8]$ ✓ (A-J 1) |
  | Trunk cannot read stem | W2 0.03 at $\gamma=1/8$ (trunk leads), 0.28 synchronous, 0.61 at $\gamma=8$ ✓ |
  | Stem cannot read trunk | Exact mirror image ✓ (A-J 2) |
  | Both through $\sigma=1$ pathways | 0.377 at the extremes, **0.434 synchronous (worst)** |
  | Trunk reads poorly ($\sigma=2$), stem reads well ($\sigma=0.5$) | Best 0.188 at $\gamma=1/8$ (trunk leads), 0.525 at $\gamma=8$ |

**Implication.** Stage 1 says our trunk reads the stem poorly (shuffling barely matters) and stop-grad heads read the trunk well. A-J then says the trunk should lead, with stems as read-outs, i.e. heads-only (B). Running stems *ahead* should only pay off once the trunk has a good stem pathway, which is what the discrete loops build.

---

## 4. Video: copy-source as a mixture posterior

**Model (1-D target position $x$ of the moved object; source at 0).**
- Editor prior (from video pretraining): $\pi_sN(0,\sigma_s^2)+(1-\pi_s)N(0,\sigma_m^2)$, with $\sigma_s\ll\sigma_m$. The first component is "next frame ≈ this frame".
- Condition (pose/text): likelihood $N(c;x,\sigma_c^2)$.
- The editor reads the condition through an attenuated pathway, modelled as tempering: $N(c;x,\sigma_c^2)^\beta\propto N(c;x,\sigma_c^2/\beta)$.
- The twig re-encodes $c$ as a mask condition with weight $w$. The effective likelihood variance is then $\tau^2=\sigma_c^2/(\beta+w)$.

**Prop. V.** The posterior is a two-component Gaussian mixture with stay weight
$$w_{\rm stay}(c)=\frac{\pi_sN(c;0,\sigma_s^2+\tau^2)}{\pi_sN(c;0,\sigma_s^2+\tau^2)+(1-\pi_s)N(c;0,\sigma_m^2+\tau^2)} .$$

1. **Sharpening.** With $a=\sigma_s^2+\tau^2$ and $b=\sigma_m^2+\tau^2$, $\partial\,\mathrm{logit}\,w_{\rm stay}/\partial\tau^2=\tfrac12(a^{-1}-b^{-1})\big(c^2(a^{-1}+b^{-1})-1\big)$. So a sharper condition (smaller $\tau^2$) lowers the stay weight iff $c^2>ab/(a+b)$, i.e. when the condition points away from the source. Otherwise the Occam factor correctly favours staying.
2. **Restoration.** $w^*=1-\beta$ reproduces the Bayes ($\beta=1$) editor's posterior exactly. Since $\hat y=c$ is a re-encoding, this is routing (Theorem R). For a Bayes editor, any $w>0$ double-counts evidence (Prop. 3).
3. **Irreducible part.** If edit data never "stay", the Bayes editor still collapses at rate $\mathbb E\,w_{\rm stay}^{\beta=1}$, because the prior is misspecified. Only new information (a true mask) or a changed prior (fine-tuning, motion guidance) removes it. Over-weighting ($w>w^*$) reduces it at the price of calibration.
4. **Commitment.** A sampler commits to a component as $x_t$ separates the modes. A loop started at $t_s$ can only re-weight the mass that is still undecided at $t_s$ (Theorem K, second term, applied to the mode label).

*Proof.* 1–2 are Gaussian conjugacy and differentiation. 3 follows from 2. 4 is the Section 2.4 argument with the mode label as $z$. ∎

### Toy (d): numbers

Script `toy_d_video_mixture.py`; figure `toy_d_video_mixture.png`. Parameters: $\pi_s=0.5$, $\sigma_s=0.1$, $\sigma_m=1.5$, $\sigma_c=0.7$, $\beta=0.3$. Targets always move ($|x^*|>0.5$). Collapse = $|x|<0.3$.

| Setting | Copy rate (closed form) | Copy rate (PF-ODE sampler) | RMSE to target |
|---|---|---|---|
| Bayes editor ($\beta=1$) | 0.371 | 0.367 | 0.99 |
| Limited editor ($\beta=0.3$), no loop | 0.542 | 0.540 | 1.38 |
| + twig loop, $w^*=0.7$ | **0.371** | 0.372 | 0.99 |
| + twig loop, $w=2$ | 0.264 | 0.264 | 0.83 |
| + oracle mask | 0.000 | 0.000 | 0.05 |

- Late start, with $w=0.7$ from $t_s$:

  | Loop start $t_s$ | Copy rate |
  |---|---|
  | 1.0 (start) | 0.372 |
  | 0.7 | 0.403 |
  | 0.5 | 0.444 |
  | 0.3 | 0.501 |
  | 0.1 | 0.535 |

  Only ~57% of the removable excess is recovered from $t_s=0.5$, and ~24% from 0.3.
- The copy rate is monotone decreasing in $w$ over $[0,3]$ and matches the sampler at every checked $w$.

---

## 5. Predictions for the real experiments

Each item says what would falsify it.

1. **Routing is early (R-G).** Applying H6's class-list prompt only in the first ~40% of steps (high $t$) should keep most of its mIoU and hallucination gain. Applying it only in the last ~40% should lose most of it. *Falsified if* late-only matches or beats early-only. (Caveat: R-G is about $x_0$-MSE, while mIoU is a proxy.)
2. **Self-loops need a nonlinear readout and a better pathway (R4/R5, R-C).** On seg-absent subsets, the argmax class list through text (T-B loop) or the confident-argmax partial seg (T-R) can help. Feeding back the twig's soft fractions through the *same* feature pathway (C-style) should give ≈ 0. *Falsified if* the continuous feature loop beats the discrete loops on seg-absent subsets.
3. **Shuffled controls.** A shuffled list or layout has $w^*=0$, and at $w=1$ it should *hurt* relative to no loop (toy: +3% MSE). *Falsified if* the shuffled control helps as much as the true twig, which would point to a content-free effect (Lemma U), e.g. a prompt-length or bias effect.
4. **Loop scale (Theorem W).**
   - T-B (trained with GT lists, fed twig lists of precision ≈ 0.7–0.8): fidelity metrics should peak at $w^*<1$.
   - T-L (loop-aware training): $w^*\approx1$.
   - Video V-G with the twig mask: $w^*\approx1-\beta$, with $\beta$ unknown. A positive optimum on pose/text and ≈ 0 on mask-supplied subsets.
   - *Falsified if* T-B's fidelity optimum is at $w>1$. That would mean the branch under-reacts (format mismatch, as in toy b's last row) or the metric is CFG-like.
5. **Start time (Theorems S and K, Props L1/L3).** Hard readouts (class list, eroded argmax layout, binarised silhouette) have an interior optimal start.
   - Too early (T-R points {4,8}): *fewer distinct classes per image, a bias toward dataset-frequent classes*, lower recall.
   - Too late: little effect.
   - A **sampled** class list (classes drawn from the twig's probabilities) should tolerate earlier starts and restore diversity.
   - *Falsified if* the earliest loop points give the best diversity with hard readouts.
6. **Lock-in (L3, Prop. 5).** With hard readouts, later loop points should change the list or layout rarely once the first point is past the commitment time. In `loop_log.jsonl`, the classes added at the 2nd/3rd points should be few, and the final list should mostly equal the first. Re-reading after commitment cannot correct an early wrong class.
7. **Measurement (Lemma M).** The R5 Δ̂ curve is an upper bound on $\Delta$ (Gaussian: about 2×). Its ≈ 0 on seg-supplied subsets is a valid certificate of Prop. 1. Do not read 0.26% as the stem's value; ≈ 0.13% is the Gaussian-calibrated figure.
8. **Video (Prop. V).**
   - On pose/text subsets, the twig-mask loop should reduce the copy-source collapse count (IoU < 0.25 where E4 > 0.5) monotonically in $w$, approaching but not reaching the oracle-mask count.
   - Mask-supplied subsets should be unchanged (Prop. 1).
   - A late loop (only the last third of the steps) should leave collapses unchanged. *Falsified if* late-only loops fix collapses as well as early ones.
   - Collapses that remain under the oracle mask are not loop-fixable, because they come from the prior (consistent with the R4-W2 no-go).
9. **Schedules (A-J).** Running stems ahead of the trunk (a $t_y<t_x$ offset in T-C) should *not* help while the trunk reads stems poorly (Stage 1). The paper-faithful synchronous co-evolution is predicted to be the worst of the three options for two-sided weak readers.

---

## 6. Assumptions and limitations

- **Bayes-within-class.** Every limited-trunk statement assumes the network is optimal within its class for the forward-process data. Real networks are not, and training/test mismatch (toy b, last row) can dominate.
- **Model choices.** "Pathway-limited" is modelled as (i) a lossy view, (ii) an independent-noise channel, (iii) an affine function class, or (iv) a tempered likelihood (video). These are stand-ins for "the network reads the seg map poorly". None is derived from a transformer.
- **Metrics.** MSE statements (R, R-G, S, W) concern $x_0$-prediction. The sample-level statements are K and A-J. mIoU, hallucination, identity and collapse rates are proxies. The CFG-like sharpening regime ($w>w^*$ helping adherence) is outside these results.
- **Time discretisation.** Theorem K assumes the conditional flow after $t_s$ is exact and continuous-time. The toys use 100-step Euler, which accounts for the 1–3% gaps in L2 and a KL floor of ≈ 0.02. The first term of K has a Girsanov bound only for SDE samplers.
- **Toy magnitudes.** The toys are low-dimensional and their stems are far more informative than the real 16×16 seg stem (8% vs 0.26% relative $\Delta$). Compare shapes and orderings, not magnitudes.
- **Open conjecture.** The cascade-optimality conjecture (Section 3) is supported only by the toy grid $\gamma\in[1/8,8]$.
- **Notation inconsistency.** The plan document writes the Girsanov bound with $g(t)^2$. The correct weight, as in `twigs_theory.md`, is $g(t)^{-2}$.

## 7. Reproduction

```
uv run python scripts/theory/toy_a_delta_routing.py   # a1, a2  (~3 s)
uv run python scripts/theory/toy_b_wstar.py           # b       (~15 s)
uv run python scripts/theory/toy_c_loop_start.py      # c1, c2  (~15 s)
uv run python scripts/theory/toy_d_video_mixture.py   # d       (~9 s)
uv run python scripts/theory/toy_e_asym_schedule.py   # e1, e2  (~10 s)
```

Shared helpers are in `scripts/theory/_common.py`. All seeds are fixed. Outputs (CSV, PNG, and stdout logs `toy_*_stdout.txt`) go to `docs/results/theory/`.
