# Twig loops, R5b theory: list precision, readout diversity, the video outer loop

Companion to [twigs_theory.md](twigs_theory.md) (Props 1–5) and [twigs_theory_ext.md](twigs_theory_ext.md) (Theorems R, S, K, W, A, Prop. V). This file explains three R5 findings and makes predictions for the running screens R5_prec and R5_VR:

- **F.** Class-list prompts have a large precision/recall gap to the oracle list.
- **G.** Argmax twig reads collapse diversity, while sampled reads keep it.
- **H.** A late silhouette loop cannot fix the video editor's copy-source ("stay") failures.

Every claim is labelled as a **Theorem/Proposition** (proved under the stated assumptions), a **Proof sketch** (standard argument, citation given), or a **Heuristic** (a model choice the data do not pin down). Three CPU toys (`scripts/theory/toy_{f,g,h}_*.py`, each ≤ 40 s) check the results. Their outputs are in `docs/results/theory/`.

**Status at a glance**

| # | Result | Type | Toy check |
|---|---|---|---|
| F1 | Closed-world set conditioning: $\mathrm{KL}(p(\cdot\mid S)\Vert p(\cdot\mid Y))=\kappa_+\lvert S\setminus Y\rvert+\kappa_-\lvert Y\setminus S\rvert$. Hallucination excess over the oracle ∝ wrong-class mass, and object-recall deficit ∝ missed mass, exactly. | Theorem (product model) | (f) |
| F2 | An ideal (Bayes) consumer of a noisy list gains $\sum_c I(1_{c\in S};1_{c\in Y})\ge0$, and exactly 0 from a shuffled list. A trunk trained on exact lists over-trusts noisy ones ($w^*<1$). | Proposition | (f) |
| F3 | Algebra of the reads. A union inflates FP up to $K$-fold. Echo decides whether "last" recovers precision. Agreement multiplies FP rates only for independent stems. The optimal list is a threshold on *calibrated* $q_c$, not a fixed $k$. | Lemma | (f) ✓ product rule at $\rho=0$ (0.0012 vs 0.0011), 3× at $\rho=0.3$ |
| F4 | Neither additive count costs nor list information fit the four observed CLIP deltas. What does fit: CLIP ≈ 2.15·(salient recall) − $c_{FP}$·#wrong, with $c_{FP}\approx0.03$–0.05 per wrong class. **The CLIP gap is a recall gap on caption-relevant classes.** | Heuristic (2 parameters fitted to 3 points; the two rejected models are the firm part) | (f) |
| G1 | A sampled read, re-read and *replaced* at every loop point, is exact (ancestral/Gibbs). A union of sampled reads is not. | Proposition | (g) ✓ MMD² ≈ 0 for $t_s\ge0.6$ |
| G2 | Argmax distortion of the scene-type law: $\mathrm{TV}(\tilde\pi,\pi)\le\varepsilon_q(t_s)+\mathrm{TV}(\mathbb E_qr,\pi)$, with $\varepsilon\le H(K\mid x_t)/2$ bits non-decreasing in $t$. Entropy loss by Fannes–Audenaert. | Proposition | (g) ✓ bound holds at all 30 points |
| G3 | TV form of Theorem K: $\mathrm{TV}(\text{gen},p_0)\le\mathrm{TV}(q_{t_s},p_{t_s})+\mathbb E_q\mathrm{TV}(\hat r,r)$, and MMD ≤ 2·TV. Mid-time argmax beats no loop (precision ↑) and early argmax loses (coverage ↓). | Proposition | (g) ✓ argmax optimum at $t_s=0.6$ (MMD² 0.15 vs 0.84 no loop, 34 early) |
| H1 | With exact parts, the outer loop is two-block data-augmentation Gibbs. It converges to $p_\theta(x\mid c)$ at a rate set by the maximal correlation of $(x,m)$, so it *stalls* when the twig reads $x$ precisely. | Proof sketch (Liu–Wong–Kong 1994) | (h) |
| H2 | One restart helps iff $\varphi\,\mathbb E J_{\rm rollout}(t_r)>\mathbb E\,\mathrm{IoU}_1$. $J_{\rm rollout}$ is the twig's IoU *on pass-1 states*, which echoes pass 1, not its validation IoU. | Proposition (Jaccard bounds) + toy rule $\varphi\approx0.89$ | (h) ✓ late read −0.019; early read +0.087; oracle +0.40; shift −0.29 |
| H3 | A second iteration adds little: per-example fixed points. The homogeneous 2-state chain over-predicts later gains. | Proof sketch + toy | (h) ✓ stay rate flat at 0.24 for $k\ge1$ (2-state predicts 0.14) |
| H4 | Commitment time $t^*\approx1/(1+\sqrt{P_m/D})$. A mask arriving after $t^*$ is inert. The restart moves the information to $t=1$. | Heuristic (precision crossover) + Theorem K | (h) ✓ D sweep: late share 97% → 8% |

---

## 0. Time map (flow shift 3)

Both samplers use flow shift 3, so loop *steps* sit at high noise.

| Sampler | Steps | $t$ |
|---|---|---|
| Image (Sana DPM-2M, 20 steps; `twigs/sample/solvers.py`) | 2 / 6 / 10 / 14 | 0.96 / 0.875 / 0.75 / 0.56 |
| Video (Wan UniPC, 25 steps; shift formula, approximate) | 2–4 / 10 / 14 / 20 | ≈ 0.95–0.90 / 0.82 / 0.70 / 0.43 |

The toys use "information time". Compare them to the real runs through the twig's posterior entropy or accuracy at the read, not through nominal $t$.

---

## F. Class-list prompts as conditioning on a set

**Setting.**
- $Y\subset V$ ($\lvert V\rvert=133$) is the true class set of the image.
- $S$ is the list the loop writes into the prompt.
- $d$ is the supplied depth map (depth-only rows) or nothing (unconditional rows).
- Counts: TP $=S\cap Y$, FP $=S\setminus Y$, FN $=Y\setminus S$. Precision $p=\lvert TP\rvert/\lvert S\rvert$, recall $r=\lvert TP\rvert/\lvert Y\rvert$. So $\lvert FP\rvert=r\lvert Y\rvert(1-p)/p$ and $\lvert FN\rvert=(1-r)\lvert Y\rvert$.
- The trunk $p_\theta(x\mid S,d)$ was trained with GT lists (R5-TB list dropout), so for $S\ne Y$ it is queried off its training support.

### Theorem F1 (closed-world set conditioning)

**Assumptions.**
1. **Presence sufficiency.** The list influences $x$ only through the class-presence vector $z\in\{0,1\}^V$: $p_\theta(x\mid S,d)=\sum_z p_\theta(x\mid z,d)\,p_\theta(z\mid S,d)$.
2. **Closed-world product.** $p_\theta(z\mid S,d)=\prod_c\mathrm{Bern}(z_c;\alpha_c)$ for $c\in S$ and $\mathrm{Bern}(z_c;\beta_c)$ for $c\notin S$, with $\alpha_c>\beta_c$. Without a list, the rates are $b_c$.

**Claims.**
1. On the presence vector,
   $$\mathrm{KL}\big(p_\theta(z\mid S,d)\,\Vert\,p_\theta(z\mid Y,d)\big)=\sum_{c\in S\setminus Y}\kappa^+_c+\sum_{c\in Y\setminus S}\kappa^-_c ,$$
   where $\kappa^+_c=\mathrm{KL}(\mathrm{Bern}\,\alpha_c\Vert\mathrm{Bern}\,\beta_c)$ and $\kappa^-_c=\mathrm{KL}(\mathrm{Bern}\,\beta_c\Vert\mathrm{Bern}\,\alpha_c)$. With homogeneous rates this is $\kappa^+\lvert S\setminus Y\rvert+\kappa^-\lvert Y\setminus S\rvert$.

   The KL between the image laws $p_\theta(x\mid S,d)$ and $p_\theta(x\mid Y,d)$ is at most this, with equality when $z$ is recoverable from $x$.
2. For a random read $S$ (it depends on the trajectory), $\mathrm{KL}\big(\mathbb E_S\,p_\theta(x\mid S,d)\,\Vert\,p_\theta(x\mid Y,d)\big)\le\kappa^+\mathbb E\lvert S\setminus Y\rvert+\kappa^-\mathbb E\lvert Y\setminus S\rvert$.
3. **Metric identities.** For any per-class weights $w$, define hallucinated mass $H(S)=\mathbb E\sum_{c\notin Y}w_cz_c$ and object recall $R(S)=\mathbb E\sum_{c\in Y}w_cz_c$. Then
   $$H(S)-H(Y)=\sum_{c\in S\setminus Y}(\alpha_c-\beta_c)w_c,\qquad R(Y)-R(S)=\sum_{c\in Y\setminus S}(\alpha_c-\beta_c)w_c .$$

**Proof.**
1. The $z$-laws are products, so KL adds over classes. Classes in $S\cap Y$ or outside $S\cup Y$ have the same Bernoulli in both laws and contribute 0. An FP class contributes $\mathrm{KL}(\mathrm{Bern}\,\alpha\Vert\mathrm{Bern}\,\beta)$, and an FN class the reverse. By assumption 1, both image laws are the same kernel $p_\theta(x\mid z,d)$ applied to the two $z$-laws, so the image-level bound is data processing.
2. Joint convexity of KL in its first argument, then item 1.
3. $\mathbb E z_c$ is $\alpha_c$ or $\beta_c$, and the metric is linear. Only classes whose membership differs between $S$ and $Y$ change. ∎

**Consequence.** Under a closed world, hallucination excess over the oracle depends **only** on the wrong-class mass and object recall **only** on the missed mass. A "precision" read moves mass from the first column to the second.

### Proposition F2 (ideal consumer; over-trust)

**Claims.**
1. Let the list be a noisy channel with per-class true-positive rate $r_c$ and false-positive rate $f_c$, independent across classes given $Y$. A Bayes consumer $p(x\mid S,d)=\sum_Yp(x\mid Y,d)\,p(Y\mid S,d)$ updates each class's log-odds by $\log(r_c/f_c)$ if the class is listed and by $\log\frac{1-r_c}{1-f_c}$ if it is not. Its expected log-loss improvement on the true presence vector, $\mathbb E[\log p(Y\mid S,d)-\log p(Y\mid d)]$, is $I(S;Y\mid d)\ge0$. For a product channel this equals $\sum_cI(1_{c\in S};1_{c\in Y}\mid d)$ when classes are independent given $d$. A shuffled list (independent of the image) has $I=0$: no gain and no loss.
2. A trunk trained only on exact lists ($r=1,f=0$) applies the log-likelihood ratios of exact lists, which are far larger in magnitude than $\log(r/f)$ and $\log\frac{1-r}{1-f}$ for a twig list. By Theorem W (ext §2.5) the optimal list weight is $w^*=$ (true log-LR)/(trained log-LR) $<1$, so at $w=1$ any information-free list *hurts*.

**Proof.** (1) Bayes' rule per class, and non-negativity of mutual information. (2) Theorem W, item 5, with the branch's learned gain replaced by the trained log-LR. ∎

### Lemma F3 (algebra of union, last, agreement, top-k)

**(a) Union.** Let lists $S_1,\dots,S_K$ be read at $K$ points and accumulated by union. Then
$$p_\cup=\frac{\lvert\cup_kTP_k\rvert}{\lvert\cup_kTP_k\rvert+\lvert\cup_kFP_k\rvert},\qquad \max_k\mathbb E\lvert FP_k\rvert\le\mathbb E\lvert\cup_kFP_k\rvert\le\sum_k\mathbb E\lvert FP_k\rvert .$$
- True positives are nearly nested (recall is flat at ≈0.45 across $t$; the big classes are found every time). False positives are only partly persistent. So the union keeps the TPs and accumulates the FPs.
- **Echo.** A wrongly listed class is drawn by the trunk with probability $e$ and then looks present to later reads. "Last read only" then carries $\ge e\cdot\mathbb E\lvert FP_{\rm earlier}\rvert$ of the earlier errors. "Last" recovers the per-read precision only when $e\approx0$.

**(b) Agreement.** For an absent class, $P(c\in S_a\cap S_b)=f_af_b+\mathrm{Cov}(1_{c\in S_a},1_{c\in S_b}\mid c\notin Y)$, and the same holds for TPs with $t_at_b$. For conditionally independent stems the posterior odds multiply: $\mathrm{odds}(p_\cap)=\mathrm{odds}(p_a)\,\mathrm{odds}(p_b)/\mathrm{odds}(\text{base rate})$. Both twigs read the same trunk features, so the covariance is positive. That inflates the joint FP rate toward $\min(f_a,f_b)$ and recovers part of the recall.

**(c) Top-k vs threshold.** Suppose the metric is additive over classes. Relative to omitting class $c$, listing it gains $g_c$ if $c\in Y$ and costs $h_c$ if $c\notin Y$. Then, for calibrated presence probabilities $q_c=P(c\in Y\mid\text{state})$, the Bayes-optimal list is
$$S^*=\{c:\ q_c>q^*_c\},\qquad q^*_c=\frac{h_c}{g_c+h_c}.$$
A fixed $k$ is optimal only if $\lvert S^*\rvert$ is the same for every image.

*Proof.* (a) Inclusion–exclusion; the echo term is the expected number of earlier FPs that were drawn and re-read. (b) Definition of covariance; Bayes' rule in odds form. (c) The expected gain is $\sum_{c\in S}(q_cg_c-(1-q_c)h_c)$, maximised class by class. ∎

### Toy (f): numbers

Script `toy_f_set_precision.py`; outputs `toy_f_*.csv` and `toy_f_set_precision.png`.

**Model.**
- 133 Zipf classes, mean $\lvert Y\rvert=6$, Gamma areas.
- **Seg twig:** area-weighted evidence, calibrated to precision 0.64/0.67/0.72 and recall 0.45 at the three loop points (the R5-THEORY curve interpolated to $t=.875/.75/.56$).
- **Presence twig:** area-free evidence. It is *over-confident* (+1.42 logit bias), so that threshold 0.5 gives precision = recall = 0.41 (R5-DEP val).
- Read noise persists across reads ($\gamma=0.6$), is correlated across stems ($\rho=0.3$), and there is loop echo $e=0.5$.

**Strategies** (12k scenes):

| Strategy | List length | Precision | Recall | Wrong classes / image | $I/I_{\rm oracle}$ | Closed-world ΔH pred. |
|---|---|---|---|---|---|---|
| oracle | 6.0 | 1.00 | 1.00 | 0.00 | 1.00 | −0.146 (obs) |
| seg union (current) | 6.5 | 0.54 | 0.58 | 2.99 | 0.31 | −0.019 (obs, used to fit) |
| seg last | 4.7 | 0.57 | 0.45 | 2.02 | 0.23 | −0.060 |
| seg last, no echo | 3.6 | 0.74 | 0.45 | 0.95 | 0.28 | −0.106 |
| presence thr .5, union | 9.6 | 0.33 | 0.53 | 6.44 | 0.07 | +0.135 |
| presence sampled, union | 12.0 | 0.22 | 0.44 | 9.38 | 0.03 | +0.263 |
| **top-3 (thr .3), union** | 4.4 | 0.49 | 0.35 | 2.24 | 0.05 | −0.042 |
| **top-3, last** | 3.0 | 0.52 | 0.26 | 1.45 | 0.02 | −0.078 |
| **agree (seg ∩ q>.3), union** | 3.1 | 0.79 | 0.41 | 0.66 | 0.21 | −0.118 |
| **agree, last** | 2.2 | 0.80 | 0.29 | 0.43 | 0.13 | −0.127 |
| shuffled | 6.5 | 0.11 | 0.12 | 5.76 | 0.00 | +0.100 |

- **Union vs last (F3a ✓).** The union raises recall from 0.45 to 0.58 and wrong classes from 2.0 to 3.0. With echo 0.5, "last" lifts precision only from 0.54 to 0.57. Without echo, the per-read 0.74 is recovered.
- **Agreement (F3b ✓, `toy_f_agreement.csv`).**

  | Stem correlation $\rho$ | Agree FP rate | Product of FP rates | Agree precision | Recall |
  |---|---|---|---|---|
  | 0 | 0.0012 | 0.0011 | 0.90 | 0.23 |
  | 0.3 | 0.0031 | 0.0011 | 0.79 | 0.24 |
  | 0.6 | 0.0066 | 0.0011 | 0.65 | 0.26 |

  For reference, the seg twig alone has FP rate 0.016 and precision 0.57. Agreement multiplies error rates only for independent stems.
- **Top-k (F3c).** Precision falls monotonically with $k$ (0.70 → 0.28) and recall rises (0.17 → 0.56) (`toy_f_topk.csv`).
  - The over-confident head's threshold 0.3 corresponds to a **calibrated** $q\approx0.09$, because logit(0.3) − 1.42 = logit(0.094).
  - So `thr` on the raw head is not the threshold of F3c. Recalibrate first (Platt scaling on twig-val) before choosing $q^*$.

**F4 (Heuristic): which gain model fits the four observed CLIP deltas** (`toy_f_gain_models.csv`)? The observations are oracle +2.15, seg union +0.42, presence sampled +0.46, shuffled −0.15.

| Model | Fit | Verdict |
|---|---|---|
| Additive closed-world, linear in missed mass and wrong-class mass (F1 with uniform weights) | Solving on seg union + shuffled gives a **negative** coefficient (−0.81 on missed area; −6.3 on missed count) and predicts −3.3 for presence sampled (obs +0.46) | ✗ rejected |
| Ideal consumer: CLIP ∝ $I(S;Y)$ (F2) | seg union 0.66 (obs 0.42); **presence sampled 0.06 (obs 0.46)**; shuffled 0.00 (obs −0.15) | ✗ rejected for the presence twig |
| **Salient recall + per-wrong-class cost:** CLIP = 2.15·$s_r$ − $c_{FP}$·#FP | $c_{FP}$ = 0.026 (if the shuffled list hits no salient class) to 0.045 (if it hits 5%). Implied salient recall: seg union **0.23–0.26** (count recall 0.58), presence sampled **0.33–0.41** (count recall 0.44) | consistent, but only 2 parameters for 3 points (0 d.o.f. left) |

**Reading.**
- Wrong words are cheap: about 0.03–0.05 CLIP per wrong class. A list of ≈ 6 wrong classes (shuffled) costs only −0.15, about 7% of the oracle's gain. The trunk partly ignores words that its depth map makes implausible, which is the ideal-consumer behaviour of F2 for incompatible classes.
- What the twig lists lack is recall on **caption-relevant** classes, which are mostly small "thing" classes that a 16×16 seg stem resolves poorly. Count precision and recall over all 133 classes are the wrong summary for CLIP.
- **Hallucination** is the precision-sensitive metric (F1.3). The ΔH column is a one-parameter closed-world extrapolation (slope fitted on seg union). Short precise lists may suppress unlisted hallucinations less than a complete oracle list, so read those values as optimistic.

**Answers to the three questions.**

1. **Does the union over loop points hurt?** It raises recall (0.45 → 0.58) and wrong classes (×1.5). CLIP is recall-driven and wrong words are cheap, so the union does **not** hurt CLIP. "Last" can only help hallucination, and only to the extent that echo is low.
2. **Is agreement of two stems better?** Precision rises (0.57 → 0.79 at $\rho=0.3$). The FP rate is the product of the two rates only for independent stems (3× the product at $\rho=0.3$), and recall roughly halves. So agreement is a hallucination lever, not a CLIP lever.
3. **What is the best $k$?** By F3c the optimal list is a threshold on *calibrated* $q$, not a fixed $k$.
   - For CLIP, $q^*=c_{FP}/(c_{FP}+g_c)$ is ≈ 0.04 for a caption-relevant class ($g_c\approx2.15/\#\text{salient}\approx0.7$) and → 1 for a class that captions never mention. So list every plausible "thing" class; CLIP-optimal $k\ge3$.
   - For hallucination $g_c\approx0$, so list only near-certain classes ($k$ = 1–2).
   - Top-3 at raw threshold 0.3 (≈ calibrated 0.09) is a sensible compromise.

---

## G. Readouts and diversity (unconditional loop)

**Setting.**
- A scene type $K\in\{1..K\}$ (the class set / coarse layout the image commits to) with prior $\pi$.
- The twig posterior is $r(k\mid x_t)$.
- At $t_s$ a read $\hat k$ is formed and the trunk then follows the conditional pathway for $\hat k$ (the class-list prompt).
- $q_t$ is the law of $x_t$ under the limited trunk before the read; $p_t$ is the exact law.

### Proposition G1 (sampled reads are exact; unions are not)

If $x_{t_1}\sim p_{t_1}$, $\hat k_1\sim r(\cdot\mid x_{t_1})$, and the trunk follows the exact conditional flow of $p(\cdot\mid\hat k_1)$, then $x_0\sim p_0$.

The same holds for any sequence of loop points where the list is **replaced** by a fresh posterior sample $\hat k_j\sim r(\cdot\mid x_{t_j})$ and the latest read is followed.

It fails for the **union** of sampled reads: $\hat k_1\cup\hat k_2$ is not a posterior sample, because it is over-dispersed, with more classes than the posterior puts on a scene.

*Proof.*
- $(x_{t_1},\hat k_1)\sim p(k)p_{t_1}(x\mid k)$, since $p_t(x)r(k\mid x)=p(k)p_t(x\mid k)$. The conditional flow pushes $p_{t_1}(\cdot\mid k)$ to $p_0(\cdot\mid k)$, so $x_0\sim p_0$ (ancestral sampling).
- At $t_2$, $x_{t_2}\sim p_{t_2}(\cdot\mid\hat k_1)$ given $\hat k_1$, so marginally $x_{t_2}\sim p_{t_2}$. A fresh $\hat k_2\sim r(\cdot\mid x_{t_2})$ makes $(x_{t_2},\hat k_2)$ exactly distributed again (a Gibbs step), and induction finishes the argument.
- The union is a deterministic function of two dependent samples, and its law is not $r$. ∎

**Caveat.** Exactness also needs (i) a calibrated twig posterior and (ii) a readout that samples the read *variable*. The image loop draws each confident cell independently from its own class distribution (mean-field) and drops cells whose top probability is below 0.25. That confidence filter conditions on "the twig is sure", which at $t\approx0.96$ selects spatially predictable stuff classes (sky, wall). **Hypothesis:** this filter, plus the union, explains why the real sampled read lost some vocabulary at early points (150 vs 195). Toy (g) reproduces the effect of an over-confident twig ($r^3$).

### Proposition G2 (argmax distortion is bounded by the Bayes error at the read)

Let $\tilde\pi$ be the law of $\hat k=\arg\max_kr_k(x_{t_s})$ for $x_{t_s}\sim q_{t_s}$, and let $\varepsilon_q(t_s)=\mathbb E_q[1-\max_kr_k]$.

1. $\mathrm{TV}(\tilde\pi,\pi)\le\varepsilon_q(t_s)+\mathrm{TV}(\mathbb E_qr,\pi)$. For an exact trunk ($q=p$, $\mathbb E_pr=\pi$) the bound is $\varepsilon_p(t_s)$, the Bayes error of reading the scene type at $t_s$.
2. $\varepsilon_p(t)\le\tfrac12H(K\mid x_t)$ in bits (Hellman–Raviv), and $H(K\mid x_t)$ is non-decreasing in $t$, because $x_t$ is a garbling of $x_s$ for $s<t$ (ext, Theorem A).
3. $\lvert H(\tilde\pi)-H(\pi)\rvert\le\delta\log_2(K-1)+h_2(\delta)$ with $\delta=\mathrm{TV}(\tilde\pi,\pi)$ (Fannes–Audenaert continuity, classical case).
4. Direction: as $t_s\to1$, $\tilde\pi\to\delta_{\arg\max\pi}$ (ext, Prop. L1). The loss is mode-seeking, toward the most frequent scene type.

*Proof of 1.* $\lvert\tilde\pi_k-\pi_k\rvert\le\lvert\mathbb E_q[1_{\hat k=k}-r_k]\rvert+\lvert\mathbb E_qr_k-\pi_k\rvert$. Summing over $k$ and using $\sum_k\lvert1_{\hat k=k}-r_k\rvert=2(1-r_{\hat k})=2(1-\max r)$ gives the claim. Items 2–3 are the cited inequalities. ∎

**What this says.** The damage an argmax read can do to the scene-type distribution is at most the posterior uncertainty at the read. Read when the twig is unsure (high $t$) and you collapse. Read when it is sure and you lose almost nothing, but you also change almost nothing.

### Proposition G3 (precision–coverage trade-off; why mid-time argmax improves KID)

**Claim.** If the conditional flow after $t_s$ is exact,
$$\mathrm{TV}(\mathrm{gen},p_0)\ \le\ \mathrm{TV}(q_{t_s},p_{t_s})\ +\ \mathbb E_{x\sim q_{t_s}}\mathrm{TV}\big(\hat r(\cdot\mid x),r(\cdot\mid x)\big).$$
For argmax the second term is $\varepsilon_q(t_s)$. For a calibrated sample it is 0. For any kernel with $k(x,x)\le1$, $\mathrm{MMD}\le2\,\mathrm{TV}$.

**Proof.**
- $\mathrm{TV}(q\otimes\hat r,p\otimes r)\le\mathrm{TV}(q\otimes\hat r,q\otimes r)+\mathrm{TV}(q\otimes r,p\otimes r)$.
- The map $(x,k)\mapsto\Phi_k(x)$ sends $p\otimes r$ to $p_0$ (as in ext, Theorem K), and TV contracts under maps.
- For $\lVert f\rVert_{\mathcal H}\le1$ we have $\lvert f\rvert\le1$, which gives the MMD bound. ∎

**Reading.**
- *No loop:* the limited trunk leaves hybrids, which means low *precision* in the generative precision/recall sense (Sajjadi et al. 2018; Kynkäänniemi et al. 2019).
- *Argmax at a mid read:* removes them, with a distortion of only $\varepsilon(t_s)$ (small).
- *Argmax at an early read:* removes them too but distorts the type law by up to $\varepsilon(t_s)\to1-\max\pi$, which means low *coverage*.

KID is two-sided, so it rewards the balanced middle. The first term grows as the read moves later, so argmax has an interior optimum. Sampled reads have no second term, so earlier is better, provided the twig is calibrated.

### Toy (g): numbers

Script `toy_g_readout_diversity.py`; outputs `toy_g_readouts.csv`, `toy_g_posterior_entropy.csv`, `toy_g_readout_diversity.png`.

**Model.** 25 scene types (5×5 grid in $\mathbb R^2$, Zipf weights, $H(\pi)=3.72$ bits). The limited trunk is 0.6·Bayes + 0.4·affine and leaves 34% hybrids. 10k samples.

| Read | $t_s$ | Hybrid | Type entropy (bits) | Vocab@150 | Top-type share | Coverage | MMD²×100 |
|---|---|---|---|---|---|---|---|
| data | – | 0.05 | 3.69 | 22.3 | 0.30 | 0.98 | 0.02 |
| no loop | – | 0.34 | 3.96 | 21.3 | 0.23 | 0.86 | 0.84 |
| argmax | 0.5 | 0.02 | 3.78 | 22.3 | 0.26 | 0.92 | 0.38 |
| argmax | **0.6** | 0.01 | 3.42 | 19.2 | 0.32 | 0.92 | **0.15** |
| argmax | 0.7 | 0.01 | 2.80 | 14.4 | 0.43 | 0.80 | 1.86 |
| argmax | 0.9 | 0.03 | 0.47 | 2.2 | **0.90** | 0.39 | 34.0 |
| sampled | 0.6 | 0.05 | 3.77 | 22.5 | 0.28 | 0.95 | 0.04 |
| sampled | 0.9 | 0.04 | 3.69 | 22.4 | 0.31 | 0.98 | 0.04 |
| sampled, over-confident twig ($r^3$) | 0.7 | 0.01 | 2.96 | 16.1 | 0.41 | 0.82 | 1.18 |
| sampled, over-confident twig ($r^3$) | 0.9 | 0.03 | 1.29 | 7.0 | 0.76 | 0.53 | 19.1 |

- **G2 ✓.** The bound holds at all 30 (read, $t_s$) points. Example, argmax at 0.7: TV 0.20 ≤ 0.54. Posterior entropy rises with $t$: 0.19 / 0.66 / 2.16 / 3.52 bits at $t$ = 0.4 / 0.5 / 0.7 / 0.9. Bayes error is 0.05 / 0.17 / 0.51 / 0.69, always ≤ $H/2$.
- **G3 ✓.**
  - Argmax has an interior KID optimum ($t_s=0.6$, 5.7× better than no loop) and is *worse* than no loop from $t_s\ge0.7$.
  - Calibrated sampled reads are near the data level for every $t_s\ge0.6$.
  - An over-confident twig sits in between and collapses at early reads.
- **Real counterparts.**

  | Real run | Vocab | KID ×100 | Toy counterpart |
  |---|---|---|---|
  | T-B, no loop | 225 | 4.76 | no loop |
  | argmax, first read at step 6 ($t=.875$) | 144 | 3.79 (better) | the argmax optimum |
  | argmax, first read at step 2 ($t=.96$) | 103, 17% sky-only | 5.22 (worse) | the collapse side (top-type share ↑) |
  | sampled read | 195 | – | over-confident-twig curve, not the calibrated one |

  Nominal $t$ does not transfer between the toy and the real model; posterior entropy at the first read does.

---

## H. The video outer loop as a fixed-point / Gibbs iteration

**Setting.**
- Target silhouette $m$ (mode: stay or move, plus shape) and clip $x$.
- Editor kernels: $E(x\mid m,c)$ when the mask is supplied from step 0, and $E_0(x\mid c)$ without a mask (W1).
- Twig $T(m\mid x_{t_r},c)$ reads pass 1 at $t_r$ (step 20 ≈ $t$ 0.43).
- Outer iteration: $m_{k+1}\sim T(\cdot\mid x_k)$, then $x_{k+1}\sim E(\cdot\mid m_{k+1},c)$ from the *same* noise.
- The twig sees pose extent, region R and the source mask, but **no text**. On the text subset it is "c-blind" except through $\hat x_0$.

### Proposition H1 (exact components: data-augmentation Gibbs)

**Claim.** Suppose $E=p_\theta(x\mid m,c)$ and $T=p_\theta(m\mid x,c)$ for one joint $p_\theta(x,m\mid c)$. Then the outer loop is the two-block Gibbs sampler, its $x$-marginal has stationary law $p_\theta(x\mid c)$, and the marginal chains converge geometrically at rate $\gamma^2$, where $\gamma$ is the maximal correlation between $x$ and $m$ under $p_\theta$.

**Proof sketch.** Stationarity is the usual Gibbs argument. For the rate (two-component / data-augmentation sampler, $L^2$ rate equal to the squared maximal correlation), see Liu, Wong and Kong (1994, Biometrika) and Amit (1991). ∎

**Consequences.**
1. With exact parts, the outer loop can only reach $p_\theta(x\mid c)$, the model's own Bayes editor. It cannot remove a stay mode that the model's joint believes in (ext, Prop. V3). It helps only because W1 under-uses the change condition in pass 1 ($E_0$ is tempered, $\beta<1$). The restart *routes* the twig's reading into the strong mask pathway (Theorem R).
2. $\gamma\to1$ when the twig reads the silhouette off $x$ almost exactly and the editor follows masks almost exactly. Then the chain barely moves. A late twig ($t_r$ small) is exactly this case: it **echoes** pass 1.

### Proposition H2 (one restart: when does it help?)

**Claim.** Let $J=\mathrm{IoU}(\hat m,m^*)$ be the twig mask's IoU with the target, $F=\mathrm{IoU}(x_2,\hat m)$ the editor's mask-following fidelity, and $\mathrm{IoU}_2=\mathrm{IoU}(x_2,m^*)$. The Jaccard distance $d=1-\mathrm{IoU}$ is a metric, so
$$J+F-1\ \le\ \mathrm{IoU}_2\ \le\ 1-\lvert(1-J)-(1-F)\rvert .$$
If the follow map is approximately linear, $\mathbb E[\mathrm{IoU}_2\mid J]\approx\varphi J$, then one restart raises the mean IoU iff
$$\varphi\,\mathbb E\,J_{\rm rollout}(t_r)\ >\ \mathbb E\,\mathrm{IoU}_1 .$$
The relevant $J$ is measured on **pass-1 states**, not on validation states. For a twig that reads $x$ more than $c$, the pass-1 states produce an echo: $J_{\rm rollout}\approx$ (IoU of the pass-1 object) + (the part the twig gets from $c$).

**Proof.** The triangle inequality for the Jaccard metric gives the two bounds. The condition is linearity plus taking expectations. ∎

**What decides the sign.** The restart helps by the amount of information about the target that the twig contributes *beyond* pass 1. That is only the $c$-part of its read. For text, where the twig has no text input, the $c$-part is ≈ 0.

### Proposition H3 (iterating)

**Claim.** From the same noise with a deterministic read, example $i$ follows a fixed-point iteration $x\mapsto F_i(T_i(x))$. Coarsen outcomes to stay/move, with per-example transition probabilities $a_i$ (stay→move) and $b_i$ (move→stay). Then
$$s_k=\mathbb E_i\big[s_i^*+(1-a_i-b_i)^k(s_{0,i}-s_i^*)\big],\qquad s_i^*=b_i/(a_i+b_i).$$
This is a mixture of geometric decays dominated by the slowest examples. The homogeneous prediction with population $(a,b)$ therefore over-states later gains. When the twig echoes, each iteration also pays the follow loss $1-\varphi$ again on the moved examples, so the mean IoU *drifts down*.

**Proof sketch.** A per-example Markov chain on the 2-state coarsening (exact only if the coarsening is Markov), averaged over examples. Jensen's inequality, $\mathbb E_i c_i^k\ge(\mathbb E_ic_i)^k$, gives the over-statement, up to the different weighting of $a$ (over stays) and $b$ (over moves) in the population estimate. ∎

**Prediction.** A second iteration adds at most $(1-a-b)\times$(first gain), and is negative with a late, echoing read.

### H4 (Heuristic): commitment time, and why a late mask is inert

The object's many latent dimensions pin its position. Model the position statistic as $x_t=(1-t)x_0+(t/\sqrt D)\varepsilon$:
- precision of $x_t$ about the position: $D(1-t)^2/t^2$;
- precision of the supplied mask: $P_m$.

The mask can still move the object only while it dominates, i.e. before
$$t^*\approx\frac{1}{1+\sqrt{P_m/D}} .$$
A mask supplied at $t<t^*$ can reweight only the mass that is still undecided (ext, Prop. V4, here with the precision crossover made explicit).

The restart sidesteps this. The pass-1 read is a statistic of a whole sample, applied from $t=1$. In Theorem K (ext §2.4) with $t_s=1$ the first term vanishes. What remains is the twig law's miscalibration:
$$\mathrm{KL}(\mathrm{gen}\,\Vert\,p(\cdot\mid c))\le\mathbb E\,\mathrm{KL}\big(T(\cdot\mid x_1)\,\Vert\,p(m\mid c)\big).$$
**The restart trades a timing error for a twig-calibration error.**

Toy check: with $P_m=11.1$, $t^*$ = 0.70 / 0.83 / 0.91 for $D$ = 64 / 256 / 1024. The share of the restart-oracle gain recovered by the inner loop at $t\le0.82$ is 54% / 25% / 8% (table below). The real V-D oracle at steps 10/14 recovered ≈ +0.015 of ≈ +0.16, about 10%. That puts the real editor's commitment at $t^*\gtrsim0.85$–0.9, i.e. within the **first 3–5 of 25 steps**.

### Toy (h): numbers

Script `toy_h_video_outer_loop.py`; outputs `toy_h_*.csv` and `toy_h_video_outer_loop.png`.

**Model.** Toy (d)'s mixture editor ($\pi_s=0.4$, tempered $\beta=0.4$), plus object dimension $D=256$ and literal interval IoU (width 2). The twig is the exact *data-law* posterior $p_{\rm data}(x^*\mid x_t,c)$, i.e. trained on data forward states. 16k edits.

**Commitment sweep (H4).**

| $D$ | 1 | 4 | 16 | 64 | 256 | 1024 |
|---|---|---|---|---|---|---|
| Inner-loop oracle gain at $t\le.82$ | 0.39 | 0.37 | 0.32 | 0.22 | 0.10 | 0.03 |
| Restart-oracle gain | 0.41 | 0.40 | 0.40 | 0.40 | 0.40 | 0.40 |
| Share | 97% | 91% | 78% | 54% | 25% | 8% |

**Settings** ($D=256$; pass 1 IoU 0.387, stay rate 0.43):

| Setting | Mask IoU | Δ vs pass 1 |
|---|---|---|
| oracle restart (mask from step 0) | 0.788 | +0.40 |
| source ("stay") mask from step 0 | 0.229 | −0.16 |
| inner loop steps 10/14 ($t\le.82/.70$): twig / oracle | 0.401 / 0.487 | +0.014 / +0.100 |
| inner loop steps 2/4 ($t\le.95/.90$): twig / oracle | 0.508 / 0.709 | +0.12 / +0.32 |
| **restart, twig read at $t_r=.43$ (V-R), mean / MAP / sample** | 0.368 / 0.367 / 0.368 | **−0.019** |
| restart, c-blind twig, $t_r=.43$ (text case) | 0.367 | −0.020 |
| restart, twig read at $t_r=.9$ | 0.474 | +0.087 |
| restart, x-blind twig (reads only $c$) | 0.607 | +0.22 |
| restart, shifted twig (±1.5 widths) | 0.093 | **−0.29** |

- **Validation vs rollout ($t_r=.43$).** Twig IoU on data states is 0.96, on pass-1 states 0.41, and with the pass-1 *output* (echo) 0.84. This reproduces the real gap (0.69 val vs ≈0.53 in rollouts).
- **Follow map.** $\mathrm{IoU}_2/J$ lies in 0.86–0.94 (median 0.89) over all read times, types and twig variants, so H2's linear rule holds with $\varphi\approx0.89$.
- **Iterations (H3 ✓).**
  - Read at 0.43: mask IoU 0.387 → 0.368 → 0.350 → 0.334 → 0.319. The stay rate is flat at 0.24 for $k\ge1$; the homogeneous chain predicts 0.14 / 0.09 / 0.07.
  - Read at 0.9: 0.387 → 0.474 → 0.479 → 0.478, so the second step adds +0.005.

### Proposition H5 (the extrapolated read is a change-favouring Bayes read)

**Setting.** The twig gives per-pixel posteriors $p_j=P(m^*_j=1\mid x_1,c)$; $s_j\in\{0,1\}$ is the source mask (the prediction of a null edit, "stay"). The plain read is $\hat m_j=\mathbb 1[p_j>\tfrac12]$. The **extrapolated read** is CFG-style, with the source as the unconditional prediction:
$$\hat m^{(\lambda)}_j=\mathbb 1\big[p_j+\lambda(p_j-s_j)>\tfrac12\big].$$

**Claim.** (i) $\hat m^{(\lambda)}$ is the per-pixel Bayes read under the asymmetric loss that charges $1+2\lambda$ for an error *toward* the source and $1$ for an error *away* from it. That is, wrongly keeping a source pixel costs $1+2\lambda$ times wrongly dropping it, and missing a new pixel costs $1+2\lambda$ times adding a spurious one. Equivalently, the thresholds are $\tau_j=(\tfrac12+\lambda s_j)/(1+\lambda)$: 0.67 / 0.33 for $\lambda=0.5$ and 0.75 / 0.25 for $\lambda=1$.
(ii) For a stay/move mixture $p_j=\pi s_j+(1-\pi)m^{\rm mv}_j$ on the pixels where the two disagree, the plain read returns the full "stay" silhouette whenever $\pi>\tfrac12$. The extrapolated read moves whenever $\pi<1-\tfrac{1}{2(1+\lambda)}$ (2/3 for $\lambda=0.5$).

**Proof.** (i) The Bayes threshold for costs $C_{FP},C_{FN}$ is $\tau=C_{FP}/(C_{FP}+C_{FN})$. Solving $p(1+\lambda)-\lambda s>\tfrac12$ gives $\tau_j$ as stated. $\tau/(1-\tau)$ equals $1/(1+2\lambda)$ for $s_j=0$ and $1+2\lambda$ for $s_j=1$. (ii) Substitute the mixture into the two thresholds. ∎

**Why it matters here.** With threshold 1/2 the read is accurate per pixel, but under motion uncertainty it collapses onto the source silhouette. The real V-T read has stay-IoU 0.78, against 0.59 for the real targets. Pass 2 follows masks almost exactly (H2: $\varphi\approx0.89$), so a hedged read becomes an under-applied edit. The oracle restart does not lower VLM change_done (0.947 = W1), while the twig restart does (0.894). The flips are not explained by twig IoU (0.58 vs 0.61), which matches (ii): the twig is often roughly right about *where*, but its read rounds "probably moves" down to "stays".

**Prediction (written before the R5-VTX results).** For $\lambda=0.5$ vs $\lambda=0$ on both YT-VOS text and DAVIS text: (a) the read's stay-IoU drops; (b) VLM change_done rises toward the W1 level; (c) mask IoU vs W1 stays positive. Whether IoU vs always-restart rises or falls depends on whether the hedge or the localisation error dominates, so it is not predicted. $\lambda=1$ trades more IoU for change.

**Scorecard (R5-VTX, after the runs).** (a) ✓ the read's stay-IoU fell 0.778 → 0.722 → 0.685 (YT) and 0.759 → 0.700 → 0.658 (DAVIS). (b) ✓ change_done rose 0.894 → 0.912 / 0.903 (YT) and 0.656 → 0.708 / 0.740 (DAVIS). (c) ✓ mask IoU vs W1 stayed positive and significant in all four runs (+0.038 to +0.059). Not predicted: IoU vs always-restart fell slightly on YT (−0.006 / −0.010) and was flat on DAVIS. No λ brings change_done above W1, so H5 removes the read's hedge but not the editor's own residual under-application in the mask pathway.

**Follow-up (R5-VTX2, R5-VTR).** We matched the read's stay rate to the validation stay rate, a label-free calibration of λ, and it picked λ=3. Change done did not keep rising past λ=0.5; it plateaus at 0.90–0.91 on YT. Releasing the mask after the commitment steps did not help either, which is consistent with H4: late conditions are inert both when added and when removed. H5 therefore explains and removes the read's hedge, which was worth +0.018 (YT) and +0.052 to +0.084 (DAVIS) in change done. What remains on YT is W1 earning "done" on edits that miss the object.

---

## Predictions for the running screens

All predictions are paired vs the same base (T-B for images, W1+dual1.5 for video) on the 150-image reserve or the YT-VOS screen. Numeric bands come from F4/H2 and the toys. Treat them as ±50% heuristics, but the signs and orderings as firm.

### R5_prec, depth-only (caption-free rows)

| Variant | CLIP | Hallucination | List precision / length |
|---|---|---|---|
| TB_top3 (presence top-3, raw thr .3, union) | +0.3 … +0.65 (**upper bound** 0.65 = presence-sampled 0.46 + $c_{FP}$ × removed FPs); most likely ≈ presence sampled | better than presence sampled and seg union; −0.03 … −0.08 | 0.5–0.6, 3–5 classes |
| TB_top3_last | within ±0.1 of TB_top3 | slightly better (≈ −0.02 vs TB_top3) | 3 classes |
| TB_agree (seg ∩ presence>.3, union) | +0.3 … +0.48 (≤ seg union + 0.06) | −0.05 … −0.12, the best of the screen | ≈ 0.8, ≈ 3 classes |
| TB_agree_last | ≤ TB_agree | ≈ TB_agree | ≈ 0.8, 2 classes |
| TB_seg_last | ≈ seg union (−0.1 … +0.03) | −0.02 … −0.06 | rises to ≈ 0.72 only if echo is low |
| TB_top3_shuf | −0.1 … −0.2, no gain | ≥ 0 | – |

- **Firm prediction: no precision variant reaches the oracle.** None exceeds ≈ +0.8 CLIP (oracle +2.15). The remaining gap is recall of caption-relevant classes (F4).
- **Diagnostic to run on the saved lists.** Compute recall restricted to the classes mentioned in each image's true caption. F4 predicts CLIP deltas rank by (salient recall) − 0.03·(#wrong), not by count precision.
- **Echo diagnostic.** In `loop_log.jsonl` of the union runs, count how many classes first listed at step 6 are still read at step 14 although absent from the GT list. F3a predicts seg_last's precision gain is roughly (1 − echo rate)·(0.72 − 0.54).

### R5_prec, unconditional

- **Top-3 and agree are deterministic reads, so they are mode-seeking (G2).**
  - Vocabulary ≤ the argmax-late level (≈ 144 of 225).
  - Top-object share and sky/wall-only images rise. Top-3 by presence picks the most *probable* classes, which are the dataset-frequent ones.
  - Unrecognisable area falls about as much as argmax-late (−0.15 … −0.2).
  - KID ≈ argmax-late (≈ 3.8). They should not beat the sampled read on vocabulary (195).
- **"last" for argmax reads:** within noise of the union (lock-in: the first read decides; ext L3). Vocabulary ±10.
- **Agree** gives the shortest lists. Its unrecognisable gain should be *smaller* than seg argmax, because fewer words means less commitment.
- **Recommended next variant (G1):** sampled read with `accum="last"` (fresh posterior sample, replaced at each point), and no confidence filter at the first point. This is the exact variant. Predicted vocabulary ≥ 195 and closer to 225, unrecognisable ≈ the sampled-union level.

### R5_VR (video two-pass restart, twig read at step 20 ≈ $t$ 0.43)

| Variant | Mask IoU vs W1+dual | Other |
|---|---|---|
| W1tw_rs (twig) | **≈ 0 on text (−0.03 … +0.02)**: the c-blind twig echoes pass 1 and the follow loss offsets the few rescued stays. Pose: 0 … +0.04 (twig sees pose extent) | hard-collapse count may fall a little; shapes of already-moved objects slightly worse; identity/PSNR ≈ the mask-supplied subset's profile |
| W1tw_rs_oracle | **+0.10 … +0.16**, ≈ the mask-conditioned subset level. This is the ceiling | identity unchanged or ↑ |
| W1tw_rs_shift | **clearly negative (≤ −0.08; toy −0.29)** | – |

- **Shift is a pipeline check.** Unlike the inert late shift of V-D, a shifted mask from step 0 must hurt. If it does not, the captured context is not reaching pass 2.
- **H2 diagnostic.** From the logs, compute $J$ (twig silhouette vs GT at step 20), echo (twig silhouette vs pass-1 output) and $\hat\varphi$ (output vs supplied mask, from the oracle restart). Predicted: echo ≫ $J$, and gain ≈ $\hat\varphi J-\mathrm{IoU}_1$.
- **Do not run a second iteration with a step-20 read.** Predicted ≤ 0 (toy −0.018 per iteration).
- **What should work instead (H2/H4):**
  1. Read the twig early (steps 2–4, $t\ge0.9$) on pose, where it uses the condition (toy +0.087 vs −0.019).
  2. Supply the mask in an inner loop *before commitment* (steps 2/4: toy oracle +0.32 of +0.40).
  3. A condition-only silhouette predictor (x-blind; toy +0.22). This would need a text-reading twig for the text subset.

### Addendum: scorecard against R5-PREC and R5-MAIN-DEP (results seen after the predictions above were written)

The predictions above are left unchanged. The two runs landed in the ledger while this file was being written.

**R5-PREC (reserve).**

| Prediction | Observed | Verdict |
|---|---|---|
| depth, agree: CLIP +0.3 … +0.48, hallucination −0.05 … −0.12 | CLIP +0.28✓, hallucination −0.039✓ | direction ✓, magnitude at or just below the lower edge |
| depth, seg-last ≈ seg union | +0.42✓ (= seg union) | ✓ |
| union vs last: no CLIP difference | no difference | ✓ |
| depth, top-3: CLIP ≈ presence sampled (+0.3 … +0.65) | n.s. | ✗ (too optimistic) |
| depth, shuffled top-3: −0.1 … −0.2 | −0.38✗ | ✗ (wrong words cost more than predicted) |
| no variant above ≈ +0.8 CLIP | max +0.42 | ✓ |
| uncond, top-3/agree mode-seeking: vocab ≤ 144, unrecognisable −0.15 … −0.2, KID ≈ argmax-late, last ≈ union | vocab 172 with 'person' share 0.39 (mode pull ✓, but less than argmax); unrecognisable −0.201✓; KID 4.01 → 2.81 (top-3) / 2.84 (last) / 2.95 (agree), i.e. a ratio 0.70, as good as the sampled read (3.36/4.75 = 0.71), not argmax-late (0.80); last ≈ union ✓ | partly ✗: a 3-word list is less mode-seeking than an argmax layout read. G2 bounds the distortion of the *read variable*; a short list of class names leaves the layout free. |

**R5-MAIN-DEP (test split).** The reserve CLIP gains did not replicate (seg −0.05, presence −0.04, n.s.; oracle +1.31). The F4 calibration (fitted on the reserve +0.42/+0.46/−0.15) is therefore inflated by winner's curse, so its magnitudes should be discarded.

Its *structure* passes an out-of-fit check on the test split. With the toy's wrong-class counts (shuffled seg list 5.8 wrong classes, shuffled presence-sampled list 10.3), the two shuffled controls give:
- $c_{FP}$ = 0.38/5.8 = 0.066;
- $c_{FP}$ = 0.76/10.3 = 0.074.

These are consistent within about 12%, i.e. a linear cost per wrong word of about 0.07 CLIP on the test split. (On the reserve the two shuffled controls were not consistent: −0.15 vs −0.13.)

**Fresh prediction for R5-MAIN-PREC (test split, not yet in the ledger).** With $c_{FP}\approx0.07$, removing wrong words matters more on test than on reserve. Ordering on test CLIP: agree ≥ seg-last ≈ seg union, and top-3 > presence sampled. The upper bounds on the improvement are ≈ +0.5 for top-3 over presence sampled and ≈ +0.16 for agree over seg union. Hallucination: agree best.

---

## Assumptions and limitations

- **F1 (closed world)** is exact only in the product model. The data (F4) show the real trunk is *not* closed-world for wrong words. F1.3's hallucination identity is a one-parameter extrapolation.
- **F4 has no degree of freedom left.** Two parameters were fitted to three observations, so it does not validate itself. Its value is that the two simpler models are *rejected*. "Salient recall" is a latent quantity until it is measured on caption-mentioned classes.
- **Toy calibration.** The toy twigs are calibrated to the reported val/R5-THEORY precision and recall, which count all classes (seg at τ = .03, presence at 1% area). They are not calibrated to caption-relevant classes. Echo $e=0.5$ and stem correlation $\rho=0.3$ are guesses. The tables bracket them (echo 0 vs 0.5; ρ 0 / 0.3 / 0.6).
- **G1/G3** assume an exact conditional pathway after the read, and G3 uses a bounded kernel. KID's polynomial kernel on Inception features is unbounded, so G3 is qualitative for KID.
- **H1** needs one joint for $E$ and $T$; ours were trained separately (the twig on W1's $\hat x_0$ of data). H2's linear follow map is a toy observation ($\varphi$ = 0.86–0.94), not a theorem. H4's $t^*$ is a precision-crossover heuristic, checked only by the $D$ sweep.
- **Magnitudes.** As in the earlier toys, compare shapes and orderings, not magnitudes.

## Reproduction

```
uv run python scripts/theory/toy_f_set_precision.py      > docs/results/theory/toy_f_stdout.txt   # ~35 s
uv run python scripts/theory/toy_g_readout_diversity.py  > docs/results/theory/toy_g_stdout.txt   # ~40 s
uv run python scripts/theory/toy_h_video_outer_loop.py   > docs/results/theory/toy_h_stdout.txt   # ~40 s
```

Shared helpers are in `scripts/theory/_common.py`. Seeds are fixed.
