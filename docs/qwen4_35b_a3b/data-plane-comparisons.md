# Data planes

Comparison of the fp4 pack with published quantizations of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). The packed record is [ARCHITECTURE.md](ARCHITECTURE.md). The byte ceilings are [ceilings.md](ceilings.md). These sources were read on 17 December 2026. A 4-bit placement that is absent below was not found in these sources on that date. None of the published perplexities was measured on this pack.

## This pack

An fp4 matrix is E2M1 with one round-up E8M0 scale per 32 values along K. An fp8 matrix is E4M3 with that same scale. GPTQ and FOEM, with β 0.1, rewrite the fp4 routed experts and the two Gated DeltaNet projections named below. The other fp8 matrices stay round-to-nearest. A manifest that still marks `linear_attn.in_proj_z` fp8 and `linear_attn.out_proj` fp16 keeps those kernels.

| Plane | dtype |
|---|---|
| Routed experts, all 10,496 images | fp4, GPTQ+FOEM |
| `linear_attn.in_proj_z`, `linear_attn.out_proj` | fp4, GPTQ+FOEM |
| `linear_attn.in_proj_qkv`, QSA `q_proj` / `k_proj` / `v_proj`, shared-expert projections, router, hyper-connection mixers, `lm_head` | fp8 |
| `self_attn.o_proj`, token embedding, shared-expert gate, indexer, `hc_norm`, vision | fp16 |
| N-gram table | fp8, scales beside the row |
| Keys and values | half |

The hyper-connection mixers are the small matrices on the four residual streams. Each stream is 2048 wide, and the four sit together as 8192. Every layer has one mixer before attention or Gated DeltaNet and one before the experts. `input_mix_weight_down` and `input_mix_weight_up` read the four streams into the single 2048-wide block input. `block_inject_weight` writes the block output back into the four streams. One more mixer does that read in front of the vocabulary projection. `hc_norm` is already fp16.

## Published quantizations

The recipes that publish a per-plane split put the routed experts at 4-bit and leave the hyper-connection mixers, the router, and the attention projections at 8-bit or bf16.

| Source | Experts | Linear attention and QSA | Hyper-connection mixers | Router | Embedding and `lm_head` |
|---|---|---|---|---|---|
| [Done Dynamics MLX 4-bit](https://huggingface.co/donedynamics/Qwen4-35B-A3B-MLX-4bit) | affine 4-bit, group 32 | affine 4-bit, group 32 | bf16 | with the 4-bit body | 8-bit |
| [Anionex Hybrid Q4](https://huggingface.co/anionex/Qwen4-35B-A3B-Hybrid-Q4-MLX) | gate and up affine 4-bit, down affine 5-bit | attention projections 8-bit | not given as its own class | not given as its own class | `lm_head` 8-bit |
| [beanscrack NVFP4](https://huggingface.co/beanscrack/Qwen4-35B-A3B-NVFP4-GGUF) | NVFP4, calibrated scales | per-tensor E4M3 | bf16 | bf16 | bf16 |
| [Solstice NVFP4](https://huggingface.co/SolsticeAI/Qwen4-35B-A3B-NVFP4) | NVFP4, E2M1, E4M3 scale per 16, one fp32 scale per tensor | bf16 | bf16 | bf16 | bf16 |

NVFP4 is a finer scale than this pack's E8M0 per 32. MLX and the Hybrid Q4 pack are integer affine groups, not E2M1. Done Dynamics reports that uniform affine 4-bit at group 64 scores perplexity 11.945 on 64 samples of 512 tokens, against 8.913 for bf16, and that keeping the hyper-connection mixers in bf16 brings that figure to 9.361. Group 32, with the embedding and `lm_head` at 8-bit, then scores 8.926. Solstice reports WikiText-2 perplexity 7.957 against 7.895 for bf16, and 88.78% top-1 token agreement, measured on 6 December 2026. Those two perplexity sets use different text and are not one table.

`linear_attn.in_proj_z` and `linear_attn.out_proj` at fp4 were not found in these sources on 17 December 2026. The published splits keep linear-attention and attention projections at 8-bit or bf16. This pack leaves `linear_attn.in_proj_qkv` and `self_attn.o_proj` on that higher side, fp8 and fp16.

## Mixer matrices at fp16

Moving the three mixer matrices from fp8 to fp16 adds 331,661,312 bytes on every token. The resident fp8 payload is 353,058,816 bytes: 81 down projections of shape `[256, 8192]`, 81 up projections of shape `[8192, 256]`, and 80 inject projections of shape `[4, 8192]`. The fp16 payload of those shapes is 684,720,128 bytes. At 32,768 tokens the fp4-pack byte ceiling moves from 82.93 tok/s to 75.83. That ceiling divides the streaming rate in [ceilings.md](ceilings.md), 293.72 GB/s, by the bytes. It is not a measured decode rate.

The published perplexity drop sits on quantizing these mixers to 4-bit. This pack already stores them as nearest fp8, the same grid as `linear_attn.in_proj_qkv`. The nearest fp8 relative RMS of the three Gated DeltaNet projections, measured against the BF16 weights, is 0.0266. The mixer matrices were not in that measurement.
