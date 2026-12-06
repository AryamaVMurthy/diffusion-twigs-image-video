# Lit review: diffusion-based weight programming → Twigs for conditional LoRA generation
(2026-11-25)

## Source paper: Diffusion Twigs (NeurIPS'24, arXiv 2410.24012)
- Trunk SDE over a primary variable (graph y_s) + one stem SDE per property y_i; forward processes co-evolve.
- Factorisation p(y_s, {y_i}) = p(y_s) Π p(y_i | y_s) ⇒ trunk score = s_θ(y_s, y_C) + Σ_i s_φi(y_s, y_i, y_C) (eq. 8, 33, 35).
- "Loop guidance": at each reverse step, structure denoises properties, denoised properties then guide structure (Alg. 2).
- Gains over JODO/MOOD/GDSS are consistent but modest (e.g. QM9 Cv MAE 0.581→0.559); limitation they state:
  conditional-independence of properties given structure; only tried on graphs, "other domains ... need to be investigated".

## Weight generation landscape
| Work | Generator | Condition | Target |
|---|---|---|---|
| p-diff (2402.13144) | latent diffusion (AE + DDPM) | none | last BN layers of CNNs |
| RPG (2501.11587) | recurrent diffusion | task embedding | full nets up to ViT/LLM LoRA |
| ORAL (cond. recurrent diffusion for LoRAs) | recurrent diffusion | text + model | LLM LoRAs |
| Text-to-LoRA (2506.06105) | hypernetwork (not diffusion) | task text description | Mistral/Llama LoRAs; recon vs SFT loss |
| Drag-and-Drop LLMs (2506.16406) | hyper-conv decoder (explicitly not diffusion) | batch of unlabeled prompts | Qwen2.5 0.5–7B LoRAs |
| Text2Weight (2508.13633) | diffusion transformer | CLIP text | classifier heads |
| DeepWeightFlow (2601.05052) | flow matching + re-basin | – | full small nets |
| Perm-equivariant FM (2609.32833) | flow matching w/ GMN | task / arch | independently trained nets |
| NNiT (2603.00180) | width-agnostic transformer | – | MLP/CNN weights |

## The gap Twigs can fill
Every conditional method above conditions on **what the adapter was trained on** (task text, prompts, dataset).
None conditions on **measured properties of the resulting adapter** (behavioural attributes, capability retention,
spectral/norm budgets) and none models the weight↔property coupling with its own process. That is exactly Twigs'
trunk (weights) + stems (properties) design. Notes from the literature:
- T2L: reconstruction-trained hypernet fails to generalise zero-shot; SFT-trained one does ⇒ property-aware signal matters.
- DnD: fails on novel data when conditions are not diverse ⇒ a continuous, measured property axis is a cleaner testbed.
- Symmetries: LoRA B@A has GL(r) gauge symmetry; canonical SVD form (U√S, √S Vᵀ, sign-fixed) removes it for free,
  which is far simpler than the permutation alignment full-network generators need.

## Proposed pilot (code in lora_twigs/)
1. Zoo: ~600 rank-4 LoRAs on q/v of the last 4 layers of Qwen-2B, trained on random pos/neg IMDB mixes, LR, steps.
   Measured properties: y_sent (probe log-prob gap pos−neg), y_loss (wikitext held-out loss).
2. Generators (matched param count): CFG-conditioned diffusion vs Twigs (trunk + 2 stems).
3. Eval: generate at 9 target y_sent values, plug in, measure realised y_sent: MAE, Spearman, capability loss y_loss,
   nearest-zoo distance (memorisation).
Kill criterion: if the zoo's y_sent is fully explained by the mixing ratio and neither method beats a
nearest-neighbour-retrieval baseline, the LoRA setting is too easy ⇒ move to multi-property / harder attributes.
