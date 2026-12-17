# Ceilings

- Bandwidth ceiling for one decode token of the fp8-e50 pack, with `self_attn.o_proj` and `linear_attn.out_proj` in fp16 and the Gated DeltaNet state in float.
- The streaming rate is the earlier 2 GiB read, 7311.4 µs, 293.72 GB/s. It was not measured again. The ceiling divides the bytes below by that rate.
- Language projections and `lm_head` are fp8. The token embedding, the shared-expert gate, the indexer, and the two output projections are fp16. The indexer is not read on this decode, so its bytes are not in the table.
- Routed experts are 10,496 images, 5,248 fp8 at 3,244,032 bytes and 5,248 fp4 at 1,671,168 bytes. The MTP block stays fp4, so 5,248 of the 10,240 language experts are fp8. A token draws eight images at that mix, 2,477,261 bytes expected, 792,723,456 bytes across the 40 layers.
- One token reads 2,702,472,448 bytes of those projections, including the fp8 head, plus one embedding row of 4,096 bytes and 2,112 bytes of n-gram payload. It reads and writes the float Gated DeltaNet state, 125,829,120 bytes, and the convolution history, 2,949,120 bytes.
- Attention bytes are the half cache already stored: ten layers, two key/value heads, one key and one value, 20,480 bytes per token of context.

| Context | Decode bytes | Decode tok/s |
|---|---:|---:|
| 512 | 3,634,466,112 | 80.82 |
| 1024 | 3,644,951,872 | 80.58 |
| 4096 | 3,707,866,432 | 79.22 |
| 10000 | 3,828,780,352 | 76.71 |
| 32768 | 4,295,068,992 | 68.39 |

- These are the byte floor for this pack. A keep is a higher prefill or decode tok/s than the last kept probe. A fraction of this table is not a stop. The row is the prompt length.
- The earlier table counted the e20 mix and counted the two output projections as fp8, so its 93 tok/s row is not this floor.
- The n-gram file stays on SSD. Sixteen rows are 2,112 bytes. The first touch of 512 tokens took 0.165 s, of 1024 tokens 0.343 s, of 4096 tokens 1.264 s, and of 10000 tokens 2.976 s. With those pages resident, 512 tokens took 0.032 s and 10000 tokens took 0.649 s, about 33 MB/s. One resident token took 23 µs on one thread. That read sits in front of layer 1, and a later request uses the host cache.

## Decode kernels

- Decode attention is `attend_split` and `attend_combine`. A slice is 256 keys. Eight query heads share each key load, and a slice stages eight keys.
- An fp8 GEMV with K of 8192 and more than 4 rows, up to 256, is `gemv_fp8_part` plus `gemv_fp8_reduce`. A 4-row matrix of that K, and every wider fp8 matrix, stays on `gemv_fp8_half`.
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

- Bandwidth ceiling for one decode token when every routed expert image is fp4, 1,671,168 bytes. Language projections stay the fp8 and fp16 mix in the table above. The streaming rate is the same 293.72 GB/s.
- A token draws eight images, 13,369,344 bytes, 534,773,760 bytes across the 40 layers. That is 257,949,696 bytes under the e50 expert total. The other bytes in the table above are unchanged. Decode of an all-fp4 pack stays on `gemv_mixed_x4`, and the fp4 scale is the E8M0 lookup. Prefill stays on `routed_fp4`. Those kernel times were not measured.

| Context | Decode bytes | Decode tok/s |
|---|---:|---:|
| 512 | 3,376,516,416 | 86.99 |
| 1024 | 3,387,002,176 | 86.72 |
| 4096 | 3,449,916,736 | 85.14 |
| 10000 | 3,570,830,656 | 82.26 |
| 32768 | 4,037,119,296 | 72.75 |
