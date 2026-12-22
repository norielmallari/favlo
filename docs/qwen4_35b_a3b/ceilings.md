# Ceilings

- Bandwidth ceiling for one decode token of the fp8-e50 pack, with `self_attn.o_proj` in fp16, `linear_attn.out_proj` in fp8, and the Gated DeltaNet state in float.
- The streaming rate is the earlier 2 GiB read, 7311.4 µs, 293.72 GB/s. It was not measured again. The ceiling divides the bytes below by that rate.
- Language projections and `lm_head` are fp8, including `linear_attn.out_proj` at 8,650,752 bytes. The token embedding, the shared-expert gate, the indexer, and `self_attn.o_proj` are fp16. The indexer is not read on this decode, so its bytes are not in the table.
- Routed experts are 10,496 images, 5,248 fp8 at 3,244,032 bytes and 5,248 fp4 at 1,671,168 bytes. The MTP block stays fp4, so 5,248 of the 10,240 language experts are fp8. A token draws eight images at that mix, 2,477,261 bytes expected, 792,723,456 bytes across the 40 layers.
- One token reads 2,458,678,528 bytes of those projections, including the fp8 head, plus one embedding row of 4,096 bytes and 4,096 bytes of n-gram payload. It reads and writes the float Gated DeltaNet state, 125,829,120 bytes, and the convolution history, 2,949,120 bytes.
- Attention bytes are the half cache already stored: ten layers, two key/value heads, one key and one value, 20,480 bytes per token of context.

| Context | Decode bytes | Decode tok/s |
|---|---:|---:|
| 512 | 3,390,674,176 | 86.63 |
| 1024 | 3,401,159,936 | 86.36 |
| 4096 | 3,464,074,496 | 84.79 |
| 10000 | 3,584,988,416 | 81.93 |
| 32768 | 4,051,277,056 | 72.50 |

- These are the byte floor for this pack. A keep is a higher prefill or decode tok/s than the last kept probe. A fraction of this table is not a stop. The row is the prompt length.
- The earlier table counted `linear_attn.out_proj` as fp16, so its 80.82 tok/s row is not this floor.
- The n-gram file stays on SSD. Sixteen fp16 rows are 4,096 bytes. The first-touch times below were measured on the earlier fp8 table, whose sixteen rows were 2,112 bytes. The first touch of 512 tokens took 0.165 s, of 1024 tokens 0.343 s, of 4096 tokens 1.264 s, and of 10000 tokens 2.976 s. With those pages resident, 512 tokens took 0.032 s and 10000 tokens took 0.649 s, about 33 MB/s. One resident token took 23 µs on one thread. That read sits in front of layer 1, and a later request uses the host cache.

## Decode kernels

- Decode attention is `attend_split` and `attend_combine`. A slice is 256 keys. Eight query heads share each key load, a slice stages eight keys, and each of those eight simdgroups loads one staged key and value.
- An fp8 GEMV with K of 8192 and up to 256 rows is `gemv_fp8_part` plus `gemv_fp8_reduce`. Every wider fp8 matrix stays on `gemv_fp8_half`.
- Context 1024, first token, the isolated dispatches that returned a GPU start. Three hundred seventy-one dispatches per token, including `gemv_fp8_reduce`, returned a zero GPU start and are absent from this table and from the totals. This table is that forward, before the fused Gated DeltaNet kernels and before `gemv_fp8_half` kept two partial sums, so it is not the current kernel ceiling.

| Kernel | Count | µs |
|---|---:|---:|
| `gemv_fp8_half` | 433 | 8375.4 |
| `gemv_mixed_x4` | 80 | 3297.7 |
| `gemv_fp8_f32` | 1 | 1790.0 |
| `copy_f16` | 727 | 1425.4 |
| `attend_split` | 10 | 1199.7 |
| `gemv_fp8_part` | 161 | 1192.5 |
| `rmsnorm4` | 161 | 1052.8 |
| `gdn_token` | 30 | 294.2 |

- The median totals, in µs, and the kernel ceiling in tok/s:

| Context | Median µs | Kernel tok/s |
|---|---:|---:|
| 512 | 21681.7 | 46.12 |
| 1024 | 21239.2 | 47.08 |
| 4096 | 21346.3 | 46.85 |
| 10000 | 21537.0 | 46.43 |

- `gemv_fp8_half` is the kernel time that remains above the byte floor. The head GEMV alone, 524,451,840 bytes in 1790.0 µs, is 293 GB/s.
- That sum was not measured again. It is the four-row simdgroup, taken before the fused Gated DeltaNet kernels and before the 32-row activation slice, and 371 dispatches are missing from it. It is not the kernel ceiling of the forward in the bandwidth table.

## All-fp4 experts

- Bandwidth ceiling for one decode token when every routed expert image is fp4, 1,671,168 bytes, and the 30 Gated DeltaNet `in_proj_z` and `out_proj` matrices are fp8, 8,650,752 bytes each. `in_proj_qkv` stays fp8. `self_attn.o_proj` is fp8, 8,650,752 bytes. The streaming rate is the same 293.72 GB/s.
- A token draws eight images, 13,369,344 bytes, 534,773,760 bytes across the 40 layers. That is 257,949,696 bytes under the e50 expert total. `in_proj_z` and `out_proj` are the same fp8 size as on the e50 pack. Decode of `in_proj_qkv`, `in_proj_z`, `in_proj_a`, and `in_proj_b` is one grid, `gemv_gdn_in`, when those shapes match. Attention `q_proj`, `k_proj`, and `v_proj` use that grid too. The shared gate and up projections use it as well. An fp8 matrix whose K is at most 512 uses `gemv_fp8_short`. A wider fp8 matrix, including `linear_attn.out_proj` and `self_attn.o_proj`, uses `gemv_fp8_half`. A pure-fp4 pack decodes an expert on `gemv_fp4_pure` and prefills it on `routed_gate_fp4` and `routed_down_fp4`. The default key/value plane on that pack is `fp8_e4m3`, 10,560 bytes per token of context.
- Isolated decode times on an M5 Pro with 48 GB, median of eight batches of 32 repeats in one command buffer, context 512. The composed listed kernels are 14,287 µs. Layer 0 is 391 µs and layer 3 is 403 µs. The head is 1,866 µs. `attend_split_fp8` dequantizes each staged key and value into float threadgroup tiles.

| Kernel | Count | µs |
|---|---:|---:|
| `gemv_gdn_in` | 30 | 77.9 |
| attention q/k/v grid | 10 | 59.5 |
| `linear_attn.out_proj` | 30 | 32.0 |
| `self_attn.o_proj` | 10 | 31.7 |
| mix down | 80 | 12.3 |
| mix up | 80 | 11.4 |
| inject | 80 | 8.4 |
| router | 40 | 9.7 |
| shared gate and up | 40 | 12.7 |
| shared down | 40 | 8.7 |
| `gemv_fp4_pure` gate | 40 | 33.0 |
| `gemv_fp4_pure` down | 40 | 20.2 |
| `gdn_fused` | 30 | 9.5 |
| `attend_split_fp8` | 10 | 45.9 |
| copy of 2048 halves | 200 | 4.9 |
| `rmsnorm4` | 80 | 7.0 |
| `lm_head` | 1 | 1866.3 |

| Context | Decode bytes | Decode tok/s |
|---|---:|---:|
| 512 | 3,046,378,816 | 96.42 |
| 1024 | 3,051,785,536 | 96.25 |
| 4096 | 3,084,225,856 | 95.23 |
| 10000 | 3,146,572,096 | 93.35 |
| 32768 | 3,387,002,176 | 86.72 |
