# DeepSeek-V3 source-code study for FCT

This document records an engineering study of the official [DeepSeek-V3 repository](https://github.com/deepseek-ai/DeepSeek-V3). FCT remains an independent model; this project does not copy DeepSeek weights or claim architectural parity.

## What the source describes

The official README describes DeepSeek-V3 as a 671B-parameter Mixture-of-Experts model with 37B parameters activated per token. It combines DeepSeekMoE with Multi-head Latent Attention (MLA), an auxiliary-loss-free load-balancing strategy, and a multi-token-prediction objective. The reported pretraining corpus is 14.8 trillion tokens, followed by supervised fine-tuning and reinforcement-learning stages.

The repository includes inference code and conversion utilities. The full-scale model requires distributed hardware and model weights; it is not a small module that can be dropped into this repository.

## Relevant lessons applied to FCT

1. **Keep training and inference prompts identical.** FCT's multi-turn trainer previously encoded the two characters `\\n` instead of actual newline characters between turns, while inference used real newlines. A shared prompt formatter now keeps the formats aligned.
2. **Preserve conversation context.** FCT inference previously discarded prior user/assistant turns. It now packs recent turns into its limited byte context instead of sending only the latest user message.
3. **Treat MoE as a measured experiment.** FCT 1.3's small top-k expert implementation is an educational experiment, not DeepSeekMoE. Router balance, expert utilization, quality, and speed need to be measured before making it the default.
4. **Use multi-token prediction as an auxiliary objective.** FCT now has optional future-byte prediction heads. This is a small parallel-head adaptation, not DeepSeek's sequential MTP module.\n5. **Prioritize data and evaluation.** FCT's byte tokenizer, small model, and tiny reviewed dataset are major limitations. More training steps alone cannot compensate for missing high-quality, varied data. Keep held-out validation/test conversations and review actual generations.
6. **Optimize only after profiling.** DeepSeek's inference stack uses hardware-specific optimizations and distributed execution. FCT should adopt simpler improvements only when benchmarks show a benefit on its actual Render hardware.

## Not copied or enabled

- No DeepSeek model weights, teacher calls, or external inference dependency.
- No MLA or FP8 implementation transplanted into FCT.
- No claim that FCT has DeepSeek-level capability.
- No automatic training or production checkpoint replacement.

## References

- Official source: https://github.com/deepseek-ai/DeepSeek-V3
- Code license: repository `LICENSE-CODE` (MIT).
- Model license: repository `LICENSE-MODEL` (separate from the code license).
