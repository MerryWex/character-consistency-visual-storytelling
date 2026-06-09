# Character Consistency in Multi-Frame Visual Storytelling

This repository contains the source code, benchmark, evaluation pipeline, and experimental results associated with the Master's dissertation:

**"Improving Character Identity Consistency in Multi-Frame Visual Storytelling Using Diffusion Models"**

The project investigates the problem of maintaining character identity across multiple generated images and proposes a modular pipeline that combines identity conditioning, automatic candidate selection, and persistent identity memory mechanisms for visual storytelling.

---

## Overview

Modern diffusion models such as Stable Diffusion XL (SDXL) can generate highly detailed images from textual descriptions. However, when generating a sequence of images that form a visual story, maintaining a consistent character identity across frames remains challenging.

This work explores the limitations of existing approaches and introduces several mechanisms designed to improve identity preservation in cartoon-style visual storytelling:

- Character-specific LoRA adaptation
- IP-Adapter identity conditioning
- ControlNet pose guidance
- Best-of-K candidate generation
- Automatic reranking
- Persistent Identity Memory
- Automated benchmarking and evaluation

---

## Repository Structure

```text
.
├── figures/
│   ├── proposed_pipeline.png
│   ├── storydiff_original_vs_extended.png
│   └── ...
│
├── proposed_pipeline/
│   ├── data/
│   │   ├── characters/
│   │   ├── poses/
│   │   └── stories/
│   │
│   ├── src/
│   │   ├── appearance_encoder.py
│   │   ├── attribute_checker.py
│   │   ├── character_memory.py
│   │   ├── generator.py
│   │   ├── reranker.py
│   │   └── ...
│   │
│   ├── results_showcase/
│   │   ├── collages/
│   │   ├── plots/
│   │   └── tables/
│   │
│   └── train_lora_character.sh
│
├── storydiffusion_extension/
│   ├── benchmark/
│   ├── core/
│   ├── methods/
│   ├── evaluation/
│   └── master_comparison/
│
├── requirements.txt
└── README.md
```

---

## Proposed Pipeline

The proposed pipeline combines multiple identity-preserving mechanisms within a modular architecture.

### Main Components

1. **Character Representation**
   - Canonical reference images
   - Character profiles stored as JSON
   - Identity prompts
   - Visual attribute definitions

2. **Generation Layer**
   - Stable Diffusion XL (SDXL)
   - Character-specific LoRA models
   - IP-Adapter identity conditioning
   - ControlNet pose conditioning

3. **Best-of-K Generation**
   - Multiple candidate images are generated for each frame.
   - The final image is selected automatically.

4. **Reranking System**
   - Identity Score
   - Prompt Score
   - Attribute Score

5. **Identity Memory**
   - Persistent visual memory updated throughout the story.
   - Reduces identity drift across longer sequences.

---

## StoryDiffusion Extension

In addition to the proposed pipeline, this repository includes an extended version of StoryDiffusion adapted for reproducible benchmarking.

The extension introduces:

- Command-line execution
- Automated experiment management
- Best-of-K generation
- Identity Memory
- Automatic reranking
- Batch evaluation
- Result aggregation and plotting

Only the files modified or added as part of this research are included.

---

## Benchmark

A custom benchmark was developed for evaluating character consistency in multi-frame visual storytelling.

### Characters

The benchmark contains both:

- Original characters collected from publicly available online resources
- Well-known cartoon characters

### Difficulty Levels

Stories are organized into three difficulty categories:

| Level | Description |
|---------|---------|
| Easy | Small scene variations and simple backgrounds |
| Medium | Moderate pose, composition, and scene changes |
| Difficult | Large viewpoint, lighting, and narrative changes |

### Evaluation Metrics

The following external metrics are used for evaluation:

- CLIP Image Similarity
- CLIP Text Alignment
- DINO Similarity

In addition, the proposed pipeline uses:

- Identity Score
- Prompt Score
- Attribute Score

for candidate selection during generation.

---

## Experimental Results

The experiments compare:

- StoryDiffusion (text-only baseline)
- Extended StoryDiffusion
- Proposed Pipeline

Results show that:

- Identity drift increases as story complexity grows.
- Identity Memory improves long-range consistency.
- Automatic reranking reduces visual inconsistencies.
- The proposed pipeline achieves the best overall performance on the custom benchmark.

Example visual comparisons and quantitative results are available in:

```text
results_showcase/
```

---

## Reproducibility

The repository includes:

- Character profiles
- Story definitions
- Evaluation scripts
- Benchmark configurations
- Result aggregation utilities

allowing the experiments presented in the dissertation and accompanying paper to be reproduced.

---

## Dissertation and Paper

This repository accompanies the Master's dissertation and scientific paper developed within the Artificial Intelligence for Defense and National Security Master's Program.

The work focuses on character identity consistency in cartoon-style visual storytelling generated with diffusion models.

---

## Acknowledgements

This work builds upon several open-source projects, including:

- Stable Diffusion XL (SDXL)
- StoryDiffusion
- IP-Adapter
- ControlNet
- LoRA

The original authors retain all rights to their respective frameworks and implementations.