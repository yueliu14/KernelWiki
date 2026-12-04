---
semantic_chain: decoder_stack
model: Qwen3.8-Flash-Next
phase: [target_verify, draft_decode]
topics: [scheduling, dispatch, memory, fusion, measurement]
evidence: source_inspection_and_local_reports
source_set: ../../_sources/sgl_amd_mono_afbb25a.yaml
---

# Qwen3.8-Flash-Next: optimizing the verify monokernel

This case starts from the persistent stack in [the base case](qwen38_flash_next_verify.md). It
compares two independent optimizations of the same `gfx950/kernel.py` on MI355X TP1 at one or two
requests:

- an expert revision of sgl-amd-mono, shipped by InferenceX as a recipe patch;
- an internal GEAK campaign.

Both serving results below are recorded reports, not measurements reproduced here.

## Expert revision (sgl-amd-mono `afbb25a`)

One generic kernel serves every batch width and TP 1/2/4. Its changes reorganize the dataflow
across stages:

| Mechanism | What it saves | Applies | Source |
|---|---|---|---|
| Stage placement: a stage's tasks start at a CTA offset | Idle CTAs fetch the next stage's weights while the stage runs | All placed stages | [placement](../../_sources/sgl_amd_mono_afbb25a.md#qwen_stage_placement) |
| QSA index-chain hoist, index prep inlined into scores | The serial prep → scores → select chain starts right after its round-0 tiles, off the critical path of later projection rounds | Hoist when it adds no projection round; inline at ≤ 8 rows | [hoist](../../_sources/sgl_amd_mono_afbb25a.md#qwen_qsa_hoist) |
| Nontemporal loads for one-touch weights | MXFP4 experts and FP8 projections stop evicting mailbox lines and reused data from L2/MALL | FP8/MXFP4 streams; BF16 mixer/router/PLE/MTP stay cached (nontemporal measured slower in the author's note) | [cache policy](../../_sources/sgl_amd_mono_afbb25a.md#qwen_cache_policy) |
| Gated RMS norm moved into out_proj | Removes a core-to-core hop; the same partials give the FP8 scale | ≤ 8 rows; neutral at ≥ 16 per the source note | [norm](../../_sources/sgl_amd_mono_afbb25a.md#qwen_norm_in_out_proj) |
| Branch-aligned mixer K split, RMS scale after the GEMV | One K slice per hyper-connection branch | 4, 8 or 16 rows | [mixer](../../_sources/sgl_amd_mono_afbb25a.md#qwen_mix_branch) |
| FP8 copy of the draft lm_head | Half the draft head bytes per step | Off in the InferenceX recipe | [draft head](../../_sources/sgl_amd_mono_afbb25a.md#qwen_draft_head) |

The InferenceX recipe applies this revision as patch 10, alongside 23 other patches and recipe
changes ([recipe](../../_sources/sgl_amd_mono_afbb25a.md#ix_monokernel_recipe)). Run
[45469195361](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45469195361) reported, against
the published CI recipe:

| Point | Output throughput | P90 interactivity |
|---|---|---|
| c1 | +10.5% | +19.2% |
| c2 | +3.7% | +20.0% |

These results bundle every change. The c2 interactivity gain may come from
`hybrid-cache-checkpoints-level 3`, which reduces prompt recomputation, rather than from the
monokernel. This is untested.

## GEAK revision (internal)

The internal campaign used the CI image, an unchanged recipe, and the same kernel source
([environment](../../_sources/qwen38_geakx_1201.yaml)). It produced one specialized target variant
per serving point, dispatched by batch width, plus one shared draft variant. The changes stay mostly
inside stages:

- one FP8 scale per row shared across waves;
- quantized activations kept resident in the CTA;
- idle CTAs computing GDN b/a;
- residual kept in LDS across the mixer and MLP;
- LDS bank padding and batched polls;
- MoE route compaction, with waves cooperating on gate/up and down split by expert group.

Two mechanisms match the expert revision independently: stage placement onto other CTAs, and the
gated norm fused with the out_proj FP8 scale.

| Point | Cold task speedup (lower of two) | Output throughput vs same-node stock | vs CI |
|---|---|---|---|
| c1 | target 1.188×, draft 1.434× | +8.52% | +8.46% |
| c2 | target 1.623×, draft 1.434× | +5.27% | +5.08% |
| c8 | target 1.527× | +3.67% | +3.23% |

Each serving result is the median of two fresh placements with GPUs swapped, with no GSM8K loss on
either filter. Against the same-node stock, the P90 interactivity gain was +17.2% at c1 and +2.0% at c2
([report](../../_sources/qwen38_geakx_1201.yaml)).

## Reading

- Throughput is about even. Each mechanism's contribution is unknown on both sides: neither ran an
  ablation.
- **Per-width specialization versus one generic kernel.** Per-width variants reached similar
  throughput, but each width needs its own search and dispatch table.
- **Stage interiors versus cross-stage reorganization.** Cross-stage reorganization (hoisting a
  serial chain, cache policy) reaches dependencies that work inside a stage cannot.
- **Work outside the monokernel.** Only the expert recipe changed it: GDN prefill, MTP sampling and
  the checkpoint level. These may explain the interactivity gap.

Decisions: [stage placement](../corpus/decisions.md#stack-place-stages-to-prefetch),
[chain hoist](../corpus/decisions.md#stack-hoist-serial-chain),
[one-touch weights](../corpus/decisions.md#stack-nontemporal-one-touch-weights),
[norm into consumer](../corpus/decisions.md#stack-fuse-norm-into-consumer-quant).
Return to [decoder stacks](../README.md).
