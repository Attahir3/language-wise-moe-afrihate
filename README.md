# Language-Wise Mixture-of-Experts for Multilingual Hate Speech Detection in African Languages

Official implementation of **Language-Wise Mixture-of-Experts (Language-Wise MoE)** for multilingual hate speech detection across 15 African languages using the AfriHate benchmark and AfroXLMR encoder variants.

This project investigates the trade-off between multilingual parameter sharing and language-specific specialization by comparing four different fine-tuning paradigms.

---

## Project Overview

Hate speech detection in African languages remains challenging due to limited annotated resources, linguistic diversity, class imbalance, dialectal variations, and the scarcity of language-specific computational models.

Although multilingual transformer models have improved cross-lingual representation learning, fully shared models may overlook language-specific characteristics.

To address these challenges, this research proposes a **Language-Wise Mixture-of-Experts (MoE)** framework that combines:

- A shared multilingual AfroXLMR encoder.
- Lightweight language-specific expert classifiers.
- Deterministic language-aware routing.
- Language-specific classification boundaries.
- Efficient multilingual representation learning.

The proposed framework enables language-level specialization while preserving shared multilingual knowledge.

## Research Objectives

The main objectives of this research are:

1. Investigate the impact of monolingual and multilingual fine-tuning on African multilingual hate speech detection.
2. Evaluate attention-level residual adapters for parameter-efficient multilingual adaptation.
3. Develop a Language-Wise Mixture-of-Experts architecture with language-specific expert classifiers.
4. Compare predictive performance and computational efficiency across different modeling paradigms.
5. Evaluate the stability of the proposed framework across multiple random seeds.

## Dataset

This research uses the **AfriHate dataset**, a multilingual hate speech benchmark covering 15 African languages.

**Dataset:** [AfriHate – Hugging Face](https://huggingface.co/datasets/afrihate/afrihate)

### Languages

The experiments cover the following 15 languages:

| No. | Language | Code |
|---|---|---|
| 1 | Amharic | amh |
| 2 | Moroccan Arabic | ary |
| 3 | Algerian Arabic | arq |
| 4 | Hausa | hau |
| 5 | Igbo | ibo |
| 6 | Kinyarwanda | kin |
| 7 | Oromo | orm |
| 8 | Nigerian Pidgin | pcm |
| 9 | Somali | som |
| 10 | Swahili | swa |
| 11 | Tigrinya | tir |
| 12 | Twi | twi |
| 13 | Xhosa | xho |
| 14 | Yoruba | yor |
| 15 | Zulu | zul |

### Classification Labels

Each dataset instance belongs to one of three categories:

| Label | Description |
|---|---|
| Hate | Content expressing hatred or hostility toward individuals or groups |
| Abusive | Offensive, insulting, or abusive language |
| Neutral | Non-hateful and non-abusive content |

### Dataset Distribution

| Class | Number of Samples |
|---|---:|
| Hate | 16,666 |
| Abusive | 36,802 |
| Neutral | 36,969 |
| **Total** | **90,437** |

The experiments use a stratified 90% training and 10% testing split to preserve class distributions.

**Note:** Please refer to the original AfriHate dataset for access conditions and licensing information. This repository does not redistribute the original dataset.

## Models and Experimental Approaches

Four modeling paradigms are investigated.

### 1. Monolingual Fine-Tuning

Independent models are trained for each language, allowing language-specific representation learning and classification.

### 2. Multilingual Fine-Tuning

A single shared model is trained using the combined datasets from all 15 languages, enabling cross-lingual knowledge transfer.

### 3. Attention-Level Residual Adapters

Lightweight adapter modules are incorporated into transformer attention layers to improve task-specific adaptation while maintaining parameter efficiency.

### 4. Language-Wise Mixture-of-Experts (Proposed)

The proposed architecture consists of:

- Shared AfroXLMR encoder for multilingual feature extraction.
- Language identity-based deterministic routing.
- Independent language-specific expert classification heads.
- Three-class prediction for Hate, Abusive, and Neutral categories.

Unlike conventional MoE architectures, the proposed framework does not depend on learned gating mechanisms.

Each expert operates on the shared encoder representation and produces language-specific classification logits.

## Proposed Architecture

The Language-Wise MoE architecture follows this workflow:

```text
             Input Text
                 |
                 v
          Tokenization
                 |
                 v
       Shared AfroXLMR Encoder
                 |
                 v
        [CLS] Representation
                 |
                 v
       Deterministic Language
              Router
                 |
       +---------+---------+
       |         |         |
       v         v         v
    Expert 1  Expert 2  Expert 15
       |         |         |
       v         v         v
    Linear    Linear    Linear
   Classifier Classifier Classifier
       |         |         |
       +---------+---------+
                 |
                 v
          Selected Expert
                 |
                 v
          Final Prediction
                 |
                 v
       Hate / Abusive / Neutral
```

Each expert is implemented as a lightweight linear classification head operating on the shared contextual representation.

## Experimental Configuration

The experiments were conducted using the following configuration:

| Parameter | Configuration |
|---|---|
| Dataset | AfriHate |
| Number of languages | 15 |
| Backbone models | AfroXLMR variants |
| Optimizer | AdamW |
| Learning rate | 1e-5 |
| Weight decay | 0.01 |
| Training epochs | 5 |
| Training batch size | 16 |
| Evaluation batch size | 32 |
| Maximum sequence length | 256 |
| Train-test split | 90:10 |
| Evaluation metric | Macro-F1 |
| Random seeds | 1, 7, 21, 42, 84 |
| GPU | NVIDIA Tesla P100 (16 GB) |
| Framework | PyTorch and Hugging Face Transformers |

Inverse-frequency weighted sampling is used to address class imbalance during training.

## Experimental Results

The proposed Language-Wise MoE framework achieves the highest average Macro-F1 score among the evaluated approaches when using the AfroXLMR-76L encoder.

### Overall Performance Comparison

| Encoder | Monolingual | Multilingual | Adapters | MoE |
|---|---:|---:|---:|---:|
| AfroXLMR-Base | 70.6 | 72.9 | 72.7 | 73.3 |
| AfroXLMR-76L | 73.1 | 75.9 | 75.3 | **76.5** |
| AfroXLMR-Social | 76.4 | 75.3 | 76.1 | 76.1 |
| **Average** | **73.4** | **74.7** | **74.7** | **75.3** |

*Results are reported as Macro-F1 (%).*

### Training Time Comparison

| Approach | Base | 76L | Social |
|---|---:|---:|---:|
| Monolingual | 115 min | 323 min | 325 min |
| Multilingual | 180 min | 567 min | 566 min |
| Adapters | 196 min | 642 min | 612 min |
| MoE | 170 min | 546 min | 551 min |

The findings demonstrate that language-specific specialization improves multilingual hate speech detection while maintaining a competitive training-time profile.

### Key Findings

- Language-Wise MoE achieves the highest overall Macro-F1 of **76.5%** with AfroXLMR-76L.
- Language-specific expert classifiers improve specialization while preserving shared multilingual representations.
- MoE offers a favorable balance between predictive performance and training efficiency.
- Experiments across five random seeds demonstrate stable optimization behavior.

## Technologies and Libraries

The project uses the following technologies:

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- AfroXLMR
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook
- Kaggle


## Running the Experiments

1. Obtain access to the AfriHate dataset through Hugging Face.
2. Download and prepare the language-specific datasets.
3. Run the data preprocessing notebooks.
4. Execute the monolingual fine-tuning experiments.
5. Execute multilingual fine-tuning experiments.
6. Run attention-level residual adapter experiments.
7. Train and evaluate the proposed Language-Wise MoE framework.
8. Compare Macro-F1 scores and training times.

Refer to the individual experiment directories for their respective implementation notebooks and instructions.

## Evaluation Metrics

The primary evaluation metric is **Macro-F1**, which provides equal importance to all three classification categories.

Additional evaluation considers:

- Hate-class F1-score.
- Abusive-class F1-score.
- Neutral-class F1-score.
- Overall Macro-F1.
- Training time.
- Performance stability across random seeds.

## Reproducibility

To support reproducible experimentation:

- Consistent experimental configurations are used across modeling approaches.
- Stratified sampling is applied to preserve class distributions.
- Fixed random seeds are used.
- The same dataset benchmark and evaluation metrics are maintained.
- Training time is recorded for computational comparison.

## Limitations and Future Work

The study has several limitations:

- Dependence on deterministic language-aware routing.
- Evaluation on a single benchmark dataset.
- Dependence on AfroXLMR encoder variants.

Future research will investigate:

- Adaptive routing mechanisms without explicit language labels.
- Evaluation on additional multilingual datasets.
- Application to other pretrained multilingual language models.
- Inference efficiency and memory consumption.
- Scalability to larger language sets.
- Robustness under code-switching and domain-shift conditions.

## Citation

If you use this implementation in your research, please cite the associated research paper:

**Language-Wise Mixture-of-Experts Classifier for Multilingual Hate Speech Detection in African Languages.**

Authors: Attahir Bashir Ironbaba, Maitrik Shah, Pragneshkumar Patel, Zishan Noorani, Kalpeshkumar Patel, and Tushar Champaneria.

Submitted to Journal of Engineering and Technology for Industrial Applications (ITEGAM-JETIA), 2026.

## Authors

**Attahir Bashir Ironbaba**  
Department of Computer Engineering  
L. D. College of Engineering  
Ahmedabad, Gujarat, India.

**Research Supervisor:** Prof. Dr. Maitrik Shah

## License

The source code in this repository is intended to be distributed under the MIT License, subject to the repository's LICENSE file.

Please consult the original dataset license and access conditions before using the AfriHate dataset.


**Keywords:** African Languages, Hate Speech Detection, Multilingual NLP, Mixture-of-Experts, Language-Wise Routing, AfroXLMR, AfriHate, Low-Resource Languages, Natural Language Processing.
