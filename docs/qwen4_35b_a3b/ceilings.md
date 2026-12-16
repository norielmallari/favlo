# Ceilings

- Bandwidth and kernel ceilings for the `qwen4_35b_a3b` forward on the fp8-e20 record.
- Recompute this note when one of those kernels changes.
- Language projections and `lm_head` are fp8, except `self_attn.o_proj` and `linear_attn.out_proj`, which stay fp16. The token embedding, the shared-expert gate, and the indexer stay fp16. The bandwidth table below counted those two output projections as fp8.
- Routed experts are 10,496 images, 2,099 fp8 and 8,397 fp4. The 40 language layers draw eight images at the language mix, 18.02 percent fp8, 1,954,560 bytes expected, 625,459,200 bytes across the token.
- A 2 GiB streaming read finished in 7311.4 µs, 293.72 GB/s. The first sample was discarded and the median of the next four is the time.
- The bandwidth ceiling divides bytes by 293.72 GB/s.
- Each isolated kernel is one command buffer, then a wait. Overlapping command buffers are not added. The total is the median of four tokens after one discarded token.

## Bandwidth

- One decode token reads the resident projections the GEMVs name, the eight expert images, the fp8 head, the embedding row, and the 2,112-byte n-gram payload. It reads and writes the 30 Gated DeltaNet states.
- Attention bytes are the unique half cache: ten layers, two key/value heads, one key and one value, across the tokens already stored. A chunk loads each key and value once per key/value head.
- A prefill chunk reads every language projection and every language expert image once, writes the f32 matmul stage, and reads that stage back into half. Each of the eight assignments per token moves 30,720 bytes of expert activation. The n-gram payload is 16 rows of 132 bytes per token. Gated DeltaNet state is read and written once per chunk.

| Context | Decode bytes | Decode tok/s | Prefill bytes | Prefill tok/s |
|---|---:|---:|---:|---:|
| 512 | 3,140,504,896 | 93.53 | 39,414,134,016 | 3815.45 |
| 1024 | 3,150,990,656 | 93.21 | 61,677,729,024 | 4876.41 |
| 4096 | 3,213,905,216 | 91.39 | 329,992,645,120 | 3645.73 |
| 10000 | 3,334,819,136 | 88.08 | 1,412,030,506,240 | 2080.10 |

- These bandwidth ceilings are the design bound for one token. A keep is a higher prefill or decode tok/s than the last kept probe. A fraction of this table is not a stop. The row is the prompt length.
- The n-gram file stays on SSD. Sixteen rows are 2,112 bytes. The first touch of 512 tokens took 0.165 s, of 1024 tokens 0.343 s, of 4096 tokens 1.264 s, and of 10000 tokens 2.976 s. With those pages resident, 512 tokens took 0.032 s and 10000 tokens took 0.649 s, about 33 MB/s. One resident token took 23 µs on one thread.
- Those SSD seconds sit on the first touch of a row, in front of layer 1. Rows that still fit after the full key cache is reserved stay in a host cache, and a later request does not read them again. A resident 10000-token read is 0.65 s against a 4.81 s byte floor, so the GPU bytes still set the prefill ceiling. A decode token's resident read is inside the 23 µs figure.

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
- The table above is the four-row simdgroup. The kernel now stages one activation slice for 32 rows. Recompute this table before using it as the current kernel ceiling.
- This kernel ceiling is the isolated dispatch sum at the same prompt length. The bandwidth ceilings above are the higher design bound. A fraction of either one is not a stop.
