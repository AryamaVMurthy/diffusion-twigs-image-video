# When can twig feedback help a conditional diffusion model?

Companion to [plans/2026-11-27-twigs-integration.md](plans/2026-11-27-twigs-integration.md). The Diffusion Twigs paper (Mercatali et al., NeurIPS 2024) states the trunk/stem factorisation but gives no theorem about loop guidance. Here we state and prove five properties, connect them to our measurements, and list the experiments that test them.

## Setting

| Symbol | Meaning |
|---|---|
| x₀ | clean trunk (image latent, or video clip latent) |
| c | supplied conditions (caption, maps, change description) |
| y₀ | a stem (property): coarse segmentation or depth (image), the moved object's target silhouette (video) |
| x_t = (1−t)x₀ + tε, y_t = (1−t)y₀ + tε_y | rectified-flow forward processes, with ε, ε_y ~ N(0, I) independent of each other and of (x₀, y₀, c) |
| D*(x_t, ·) = E[x₀ \| x_t, ·] | Bayes-optimal (MSE) denoiser given the stated inputs |

A velocity model v and an x₀-predictor are equivalent: x̂₀ = x_t − t·v. MSE statements are about x̂₀. The paper's joint score is s(x, {y_i}, c) + Σ_i s_i(y_i, x, c). The trunk part is what feedback changes, so we study the trunk denoiser with and without the stem input.

## Proposition 1 (supplied stems are redundant)

If y₀ = f(c) for a measurable f (the stem's modality is supplied), then for every t
  D*(x_t, y_t, c) = D*(x_t, c).

**Proof.** y_t = (1−t)f(c) + tε_y. Given c, y_t is a function of ε_y alone, and ε_y is independent of (x₀, ε) and hence of (x₀, x_t). So p(x₀ | x_t, y_t, c) = p(x₀, x_t, ε_y | c) / p(x_t, ε_y | c) = p(x₀ | x_t, c). ∎

**Consequence.** On any subset that supplies the stem's modality, a well-trained trunk gains nothing from the stem, and that includes the oracle stem. Stage 1 matches this: with all four conditions supplied, even ground-truth twig states gave no gain, and C = B.

**Test (R5).** T-C vs T-B on seg-supplied subsets (2, 3, 6, 7) should show a difference ≈ 0. Δ(t) (Prop. 2) measured with the oracle seg stem should be ≈ 0 there.

## Proposition 2 (value of an unsupplied stem, and when it peaks)

If y₀ is not determined by c, the optimal-MSE gain from also observing y_t is
  Δ(t) := E‖x₀ − D*(x_t, c)‖² − E‖x₀ − D*(x_t, y_t, c)‖² = E‖D*(x_t, y_t, c) − D*(x_t, c)‖² ≥ 0,
with Δ(t) → 0 as t → 0 and as t → 1.

**Proof.** D*(x_t, c) = E[D*(x_t, y_t, c) | x_t, c] by the tower property. Pythagoras for conditional expectations gives E‖x₀ − D*(x_t,c)‖² = E‖x₀ − D*(x_t,y_t,c)‖² + E‖D*(x_t,y_t,c) − D*(x_t,c)‖². This is the law of total variance.
- **t → 0:** x_t → x₀, so both denoisers → x₀ in L², and Δ → 0.
- **t → 1:** y_t → ε_y, which is independent of everything else, so D*(x_t, y_t, c) → D*(x_t, c) and Δ → 0.

Δ is non-negative and vanishes at both ends. Whenever it is positive somewhere, it peaks at an interior t. ∎

**Consequence.** The true stem is most useful mid-trajectory, which is where layout is decided but not yet visible in x_t. This argues for injecting or updating stems in the middle third of sampling, and for an *asymmetric* schedule (stem less noisy than trunk, t_y < t_x). The latter increases Δ, because the term vanishing at t → 1 is driven by the stem noise.

**Test (R5).** Measure Δ̂(t) as the drop in the T-C trunk's x₀-MSE when its stem input is the *oracle* noisy stem rather than the zero/"off" stem, on reserve images, per subset and for t ∈ {0.2, …, 0.9}. It should be ≈ 0 on seg-supplied subsets and have an interior maximum on seg-absent subsets.

## Proposition 3 (self-feedback carries no information: data processing)

Let ŷ = g(x_t, c) be any stem estimate computed from the trunk's own state, such as a twig head's prediction. Then
  D*(x_t, c, ŷ) = D*(x_t, c).

The same holds along the probability-flow ODE. Its flow map φ_{s→t} is a bijection, so any statistic of the trajectory up to time t is a function of (x_t, c).

**Proof.** σ(x_t, c, g(x_t, c)) = σ(x_t, c). For the ODE, x_s = φ_{t→s}(x_t, c) for every s ≥ t, so the whole past trajectory is σ(x_t, c)-measurable. ∎

**Consequence.** No twig loop, continuous or discrete, can improve the **Bayes-optimal** denoiser. A loop can only help a **limited** network, through one of two mechanisms:

- **(a) Routing.** The trunk has the information but reads it poorly through one pathway, and the loop re-expresses it in a pathway the network reads well. H6 is the clean instance: the supplied seg map already contains the classes, but writing them as words in the text pathway raised mIoU by 37%.
- **(b) Amortised computation.** Feeding back the previous step's estimate gives the network more effective depth across steps, as in self-conditioning (Chen et al., Analog Bits).

Prop. 3 also explains the Stage 1 finding that **C depends on its feedback but not on its content**: switching it off hurt, while shuffling it barely did. Under (b) the network uses the feedback as a computational scaffold. Its image-specific content carries no new information.

**Prediction.** A *discrete loop through the text pathway* (seg stem → class list → prompt) should beat the *continuous feature loop* on seg-absent subsets. The former uses routing, which is the mechanism H6 proved effective; the latter only offers (b).

## Proposition 4 (error tolerance of the loop)

Let the sampler's trunk velocity take a stem input, v(x, y, c, t), and be L-Lipschitz in y. Compare two probability-flow-SDE samplers with diffusion coefficient g(t): one fed the true stem path y_t, one fed an estimate ŷ_t. Their path measures P, P̂ satisfy (Girsanov)
  KL(P ‖ P̂) ≤ ½ ∫₀¹ g(t)⁻² E‖v(x_t, y_t, c, t) − v(x_t, ŷ_t, c, t)‖² dt ≤ ½ ∫₀¹ g(t)⁻² L² E‖y_t − ŷ_t‖² dt,
and the same bound holds for the final-time marginals (data processing).

**Proof sketch.** The two SDEs share diffusion g(t) and differ only in drift. Girsanov's theorem gives KL as ½ ∫ g⁻² E‖Δdrift‖² dt (cf. Chen et al. 2023, "Sampling is as easy as learning the score"). Lipschitz continuity bounds the drift difference by L‖y − ŷ‖. ∎

**Consequence.** The loop trades routing gain against stem error. Early in sampling the stem estimate is poor, so feeding it back costs the most. This motivates:
- a **loop start time**: no feedback before the stem is reliable;
- a **loop guidance scale** w, the update v + w·(v_loop − v_noloop), which interpolates between no loop (w = 0) and an amplified loop.

Both should have an interior optimum, and the optimal start moves later as early stem error grows.

**Test (R5).** Plot stem error vs t (seg class precision/recall and depth RMSE; video silhouette IoU, already logged by the twig validation and the eval hook). Also measure the metric drop when Gaussian noise of known size is added to the fed-back stem, and check that it is approximately linear in the injected ‖ŷ − y‖² at small noise.

## Proposition 5 (the discrete class-list loop is monotone and finite)

The image loop sets L_{k+1} = L_k ∪ Φ_τ(ŷ_k), where Φ_τ maps a seg-stem estimate to the classes whose predicted area exceeds τ. The vocabulary V is finite (133 classes, capped at 12 per list).
1. (L_k) is non-decreasing, so it changes at most min(|V|, 12) times and reaches a fixed point.
2. If each listed class is correct with probability p (precision), the expected number of wrong classes in the final list is (1−p)|L|. Each wrong class is a request to draw something absent from the scene, so it adds to hallucinated area.

**Consequence.** τ controls a precision/recall trade-off. Too low a threshold adds wrong classes and hallucination; too high misses objects. The loop's net effect on the hallucinated-area metric is a direct readout of the stem's precision. Test: sweep τ ∈ {0.01, 0.03, 0.06} and log precision/recall of the looped lists against the GT lists (`loop_log.jsonl`).

## Summary of predictions

| # | Prediction | Experiment |
|---|---|---|
| P1 | Feedback is useless where the stem's modality is supplied | T-C vs T-B on seg subsets; V-D on mask subsets; Δ̂ ≈ 0 |
| P2 | The oracle stem's value peaks mid-trajectory | Δ̂(t) curve |
| P3 | A routing loop (stem → class words → text) beats a feature loop | T-B+discrete vs T-C on text/depth/text+depth |
| P4 | Interior optimum for loop start and scale; degradation ∝ stem error | w and start sweeps; noise-injection curve |
| P5 | τ trades hallucination against recall | τ sweep with logged precision/recall |
