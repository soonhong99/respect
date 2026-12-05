# References

The references below list the models, datasets, speculative-decoding methods, and numerical-execution sources cited in the repository documentation; the paper's full bibliography is in the manuscript.

| Source group | Used in |
|---|---|
| [Models and data](#models-and-data) | [Reference execution and M-RoPE](method_details.md#1-reference-execution-and-reference-decode), [data selection](../data/README.md#selection-and-frame-scope), [FlashDrive comparison](supplement.md#7-flashdrive-stage-comparison-and-output-differences) |
| [Speculative decoding and retrieval](#speculative-decoding-and-retrieval) | [Rounds](method_details.md#3-rounds-and-round-state), [continuation candidates](method_details.md#5-continuation-tries-from-draft-and-retrieved-candidates) |
| [Numerical execution and memory](#numerical-execution-and-memory) | [Batched verification](method_details.md#7-preserving-outputs-in-batched-verification) |

## Models and data

- NVIDIA. [Alpamayo 1.5](https://github.com/NVlabs/alpamayo1.5). Source repository, 2026.
- Y. Wang et al. [Alpamayo-R1: Bridging Reasoning and Action Prediction for Generalizable Autonomous Driving in the Long Tail](https://arxiv.org/abs/2511.00088). arXiv:2511.00088, 2025.
- P. Wang et al. [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191). arXiv:2409.12191, 2024. (M-RoPE)
- S. Bai et al. [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631). arXiv:2511.21631, 2025. (interleaved M-RoPE of the Alpamayo 1.5 backbone)
- NVIDIA. [PhysicalAI-Autonomous-Vehicles](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles). Dataset and OOD reasoning annotations, 2026.
- z-lab. [Alpamayo-1.5-10B-DFlash](https://huggingface.co/z-lab/Alpamayo-1.5-10B-DFlash). Draft-model repository, 2026.
- Z. Li et al. [FlashDrive: Flash Vision-Language-Action Inference for Autonomous Driving](https://arxiv.org/abs/2608.12932). arXiv:2608.12932, 2026.

## Speculative decoding and retrieval

- Y. Leviathan, M. Kalman, and Y. Matias. [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html). *Proc. ICML*, pp. 19274–19286, 2023.
- Z. He, Z. Zhong, T. Cai, J. Lee, and D. He. [REST: Retrieval-Based Speculative Decoding](https://aclanthology.org/2024.naacl-long.88/). *Proc. NAACL*, pp. 1582–1595, 2024.
- J. Chen, Y. Liang, and Z. Liu. DFlash: Block Diffusion for Flash Speculative Decoding. *Proc. ICML*, PMLR 306, pp. 15343–15355, 2026.
- I. Koziev, L. Sinev, and I. Oseledets. [Evaluating Losslessness in Speculative Decoding Under Finite-Precision Inference](https://arxiv.org/abs/2609.15504). arXiv:2609.15504v2, 2026.

## Numerical execution and memory

- H. He and Thinking Machines Lab. [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/). 2025. (Background on batch-invariant kernels; not cited in the paper.)
- Z. Zhang et al. [Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch](https://arxiv.org/abs/2511.17826). arXiv:2511.17826, 2025.
- PyTorch. [Numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html). Documentation.
- NVIDIA. [Floating Point and IEEE 754](https://docs.nvidia.com/cuda/floating-point/index.html). CUDA documentation.
- M. Milakov and N. Gimelshein. [Online Normalizer Calculation for Softmax](https://arxiv.org/abs/1805.02867). arXiv:1805.02867, 2018.
- P. Tillet, H. T. Kung, and D. Cox. [Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations](https://dl.acm.org/doi/10.1145/3315508.3329973). *Proc. MAPL*, pp. 10–19, 2019.
- W. Kwon et al. [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). *Proc. SOSP*, pp. 611–626, 2023. (Background for the preallocated KV buffer of `respect/decoding/kv_buffer.py`; not cited in the paper.)

The RESPECT implementation and result inventory are linked from the [repository README](../README.md) and [reproduction guide](../REPRODUCE.md).
