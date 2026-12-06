# Extras

## `lora_twigs/`: Twigs for LoRA weight generation

Applies the Twigs trunk/stem idea to neural-network weights: a diffusion model that generates rank-4 LoRA adapters for Qwen3.5-2B, with a stem conditioned on a measured property of the adapter (sentiment score).

```
lora_twigs/
  lora_zoo.py      trains the zoo of real LoRA adapters used as training data
  prep_data.py     flattens and normalises adapter weights
  twigs_lora.py    the Twigs generator over adapter weights
  eval_gen.py      evaluates generated adapters (language-model loss, sentiment)
  summarize.py     aggregates the evaluation
  run.sh           end-to-end entry point
```
