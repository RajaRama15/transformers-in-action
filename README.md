# Transformers in Action

Code reproduction, chapter summaries, and theoretical deep-dives for **all 10 chapters** of *Transformers in Action* (Nicole Koenigstein, Manning Publications, 2026) — prepared for **Tugas 3 (Deep Learning)**.

---

## Table of Contents & Chapter Summaries

### Part 1: Foundations of Modern Transformer Models

| Ch | Notebook | Colab | General Summary |
|---|---|---|---|
| 1 | [01_the_need_for_transformers.ipynb](ch01_need_for_transformers/01_the_need_for_transformers.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaRama15/transformers-in-action/blob/main/ch01_need_for_transformers/01_the_need_for_transformers.ipynb) | Contrasts sequential RNN/LSTM translation bottlenecks with parallel attention and multihead attention; demonstrates EN→FR translation, attention heatmaps, sentiment negation (`"not bad"`), zero-/few-shot prompting, and model memory footprints. |
| 2 | [02_a_deeper_look_into_transformers.ipynb](ch02_deeper_look_transformers/02_a_deeper_look_into_transformers.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaRama15/transformers-in-action/blob/main/ch02_deeper_look_transformers/02_a_deeper_look_into_transformers.ipynb) | Explains vanishing/exploding gradients (LSTM vs. self-attention), encoder/decoder stacks with residuals and LayerNorm, causal masking, sinusoidal positional encoding, scaled dot-product & multihead attention, and position-wise FFNs. |

### Part 2: Generative Transformers

| Ch | Notebook | Colab | General Summary |
|---|---|---|---|
| 3 | [03_model_families_and_architecture_variants.ipynb](ch03_model_families/03_model_families_and_architecture_variants.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaRama15/transformers-in-action/blob/main/ch03_model_families/03_model_families_and_architecture_variants.ipynb) | Compares encoder–decoder, decoder-only (BPE, causal masks, KV caching), encoder-only (MLM pretraining), dense embedding models (`Qwen3-Embedding-0.6B` cosine search), and sparse Mixture of Experts (MoE) with GShard top-2 load-balancing. |
| 4 | [04_text_generation_strategies_and_prompting_techniques.ipynb](ch04_text_generation/04_text_generation_strategies_and_prompting_techniques.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaRama15/transformers-in-action/blob/main/ch04_text_generation/04_text_generation_strategies_and_prompting_techniques.ipynb) | Covers greedy search, beam search, top-$k$, nucleus (top-$p$), and temperature sampling, plus zero-/few-shot, CoT, Structured CoT (Pydantic + self-consistency), Contrastive CoT, CoVe, Tree of Thoughts (BFS Game of 24), and Thread of Thought. |
| 5 | [05_preference_alignment_and_retrieval_augmented_generation.ipynb](ch05_alignment_rag/05_preference_alignment_and_retrieval_augmented_generation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaRama15/transformers-in-action/blob/main/ch05_alignment_rag/05_preference_alignment_and_retrieval_augmented_generation.ipynb) | Walks through RLHF/PPO (pure-PyTorch loop), LoRA SFT + DPO (plus IPO/ΨPO and KTO), GRPO with TRL, MixEval benchmarking, and a local RAG pipeline with ChromaDB, Flashrank, and cross-encoder reranking. |

### Part 3: Specialized Models

| Ch | Notebook | Colab | General Summary |
|---|---|---|---|
| 6 | [06_multimodal_models.ipynb](ch06_multimodal_models/06_multimodal_models.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaRama15/transformers-in-action/blob/main/ch06_multimodal_models/06_multimodal_models.ipynb) | Introduces MLLM alignment (converter vs. perceiver), ViT patching, video frame-first tokenization, STFT/mel spectrogram audio pipelines (Whisper + Librosa), and Multimodal RAG over the Qwen3 arXiv PDF using Table Transformer + Qwen2.5-VL. |
| 7 | [07_efficient_and_specialized_small_language_models.ipynb](ch07_small_language_models/07_efficient_and_specialized_small_language_models.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaRama15/transformers-in-action/blob/main/ch07_small_language_models/07_efficient_and_specialized_small_language_models.ipynb) | Motivates specialist SLMs and guard models; covers confusion matrices, accuracy vs. macro F1, ModernBERT fine-tuning on Financial PhraseBank, SFT for prosocial tone (with pad-masked perplexity), and EN→ES translation on OPUS-100. |
| 8 | [08_training_and_evaluating_llms.ipynb](ch08_training_evaluating/08_training_and_evaluating_llms.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaRama15/transformers-in-action/blob/main/ch08_training_evaluating/08_training_and_evaluating_llms.ipynb) | Explores hyperparameters vs. parameters, Ray Tune/ASHA HPO on SuperGLUE `cb`, W&B sweep config, LoRA/SVD, DoRA magnitude–direction decomposition, quantization savings (FP16/INT8/INT4), QLoRA NF4 double-quant benchmarks, QA-LoRA, and LQ-LoRA. |
| 9 | [09_optimizing_and_scaling_llms.ipynb](ch09_optimizing_scaling/09_optimizing_and_scaling_llms.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaRama15/transformers-in-action/blob/main/ch09_optimizing_scaling/09_optimizing_and_scaling_llms.ipynb) | Covers unstructured/structured pruning, knowledge distillation, model sharding with `accelerate`, KV-cache latency benchmarks, vLLM/PagedAttention, GPU tiling & online-softmax FlashAttention, and long-context extensions (RoPE, PI, YaRN, iRoPE). |
| 10 | [10_ethical_and_responsible_llms.ipynb](ch10_ethics_responsible_ai/10_ethical_and_responsible_llms.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RajaRama15/transformers-in-action/blob/main/ch10_ethics_responsible_ai/10_ethical_and_responsible_llms.ipynb) | Examines demographic bias & RoBERTa toxicity detection, Captum `LLMAttribution`, LIME local explanations, disclaimers, working `bad_words_ids` token suppression, Foundation Model Transparency Index, LLM Guard scanners, and prompt-injection defense. |

---

## Repository Structure

```text
transformers-in-action/
├── ch01_need_for_transformers/
│   └── 01_the_need_for_transformers.ipynb
├── ch02_deeper_look_transformers/
│   └── 02_a_deeper_look_into_transformers.ipynb
├── ch03_model_families/
│   └── 03_model_families_and_architecture_variants.ipynb
├── ch04_text_generation/
│   └── 04_text_generation_strategies_and_prompting_techniques.ipynb
├── ch05_alignment_rag/
│   └── 05_preference_alignment_and_retrieval_augmented_generation.ipynb
├── ch06_multimodal_models/
│   └── 06_multimodal_models.ipynb
├── ch07_small_language_models/
│   └── 07_efficient_and_specialized_small_language_models.ipynb
├── ch08_training_evaluating/
│   └── 08_training_and_evaluating_llms.ipynb
├── ch09_optimizing_scaling/
│   └── 09_optimizing_and_scaling_llms.ipynb
├── ch10_ethics_responsible_ai/
│   └── 10_ethical_and_responsible_llms.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Open-Source & Zero-Key Substitutes

To ensure every notebook runs on Google Colab without paid API keys or gated approvals, the following open defaults are used while keeping the book's exact reference code right beside them behind boolean toggles (e.g., `USE_GATED_LLAMA = False`, `USE_GATED_GEMMA = False`, `USE_WANDB = False`):

| Book Service / Gated Model | Chapters | Open Zero-Key Default |
|---|---|---|
| OpenAI `gpt-4` / `gpt-4o` / `OpenAIEmbeddings` | Ch 4, 5, 6 | `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-VL-3B-Instruct`, `BAAI/bge-small-en-v1.5` |
| Novita API (`Llama 4 Scout`) | Ch 6 | `Qwen/Qwen2.5-VL-3B-Instruct` (4-bit) |
| Jina AI `JinaRerank` | Ch 5 | Local `BAAI/bge-reranker-base` (`CrossEncoderReranker`) |
| `meta-llama/Llama-3.2-*` / `Meta-Llama-3-8B-Instruct` | Ch 4, 9, 10 | `Qwen/Qwen2.5-1.5B-Instruct` / `Qwen/Qwen3-1.7B` |
| `google/gemma-3-270m-it` / `gemma-3-4b-it` | Ch 7, 9 | `Qwen/Qwen2.5-0.5B-Instruct` / `Qwen/Qwen2.5-1.5B-Instruct` |
| `meta-llama/Llama-Prompt-Guard-2-86M` | Ch 10 | `protectai/deberta-v3-base-prompt-injection-v2` |
| Weights & Biases (`wandb`) | Ch 5, 8, 10 | `report_to="none"` + local pandas comparison tables |
| Legacy `trlX` | Ch 5 | Pure-PyTorch PPO RLHF loop with KL penalty |
| `llm-guard` (archived, Python `<3.13`) | Ch 10 | `LocalGuardrailPipeline` (RoBERTa-Toxicity + DeBERTa prompt injection + local scanners) |
| Legacy script datasets (`takala/financial_phrasebank`, `super_glue`) | Ch 5, 7, 8 | Parquet-native `mteb/financial_phrasebank`, `FinanceMTEB/financial_phrasebank`, `aps/super_glue` |

---

## How to Run

1. **Google Colab:** Click any **Open In Colab** badge above, select **Runtime → Change runtime type → T4 GPU** (or **L4 GPU** for faster runs on Chapters 5–8), and run cells top to bottom. Each notebook automatically installs only the dependencies it needs.
2. **Local Setup:**
   ```bash
   pip install -r requirements.txt
   jupyter notebook
   ```