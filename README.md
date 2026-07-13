# MDL-GBG

> **MDL-GBG: A Non-parametric and Interpretable Granular-Ball Generation Method for Clustering**

MDL-GBG is a granular-ball generation framework that formulates local ball generation as a model-selection problem under the Minimum Description Length (MDL) principle. Rather than relying on dataset-specific purity, density, overlap, or neighborhood thresholds, MDL-GBG compares explicit local structural models through their description lengths and selects the model with the lowest coding cost.

The repository provides a compact reference implementation of MDL-GBG, an agglomerative-clustering interface, and a self-contained demo.

---

## Framework

<p align="center">
  <img src="Framework.png" width="100%" alt="Framework of MDL-GBG">
</p>

<p align="center">
  <em>Figure 1. Framework of MDL-GBG.</em>
</p>

---

## Overview

Granular-ball computing represents data through adaptive local regions rather than isolated samples. This representation can reduce sample-level computation and provide a structured interface for downstream learning, but its effectiveness depends strongly on how the granular balls are generated.

Existing granular-ball generation methods commonly rely on empirical criteria involving purity, compactness, density, overlap, radius variation, neighborhood relations, or recursive stopping rules. Although these criteria may be effective in particular settings, they do not provide a unified basis for deciding whether a local region should be retained, divided, or partially refined.

MDL-GBG addresses this problem by casting local granular-ball generation as model competition. For each current granular ball, several candidate structural models are evaluated under a common coding objective. The selected model determines the next local operation, making each generation decision traceable to an explicit description-length comparison.

The resulting stable granular balls can be used as an upstream representation for downstream clustering. The minimal implementation in this repository includes agglomerative clustering (AC); other ball-level clustering procedures, such as KMeans++, can be integrated in the same manner.

---

## Main Idea

MDL-GBG follows a simple principle:

> A local granular-ball structure is preferred when it provides the shortest description of the samples represented by the current ball.

For each current granular ball, MDL-GBG compares three local models:

1. **Single-ball model (`M1`)**  
   The current local region is adequately represented by one granular ball and is retained as a stable ball.

2. **Two-ball model (`M2`)**  
   The current local region is better represented by two sub-balls and is divided accordingly.

3. **Core-ball-plus-residual model (`M3`)**  
   The main body of the current region remains compact, while a subset of peripheral samples is represented separately as residuals.

The model with the minimum description length is selected. The process continues until all active regions have been resolved into stable granular balls, after which the residual samples are reconsidered against the generated stable-ball structure.

---

## Method Pipeline

### 1. Data Normalization and Coarse Initialization

Min-Max normalization is applied internally by default to place numerical features on a comparable scale. A coarse set of initial granular balls is then generated through deterministic farthest-point bisection. These initial balls only provide starting regions for the subsequent MDL-based local model competition.

### 2. Local MDL Model Competition

For each current granular ball, MDL-GBG evaluates the description lengths of `M1`, `M2`, and `M3`. The selected model determines whether the current ball is retained, divided into two sub-balls, or represented by a compact core together with residual samples.

### 3. Granular-Ball Regeneration

When `M2` is selected, both sub-balls are returned to the processing queue for further evaluation. When `M3` is selected, the core ball is returned to the queue and the separated samples are stored in a residual pool. When `M1` is selected, the current ball is retained as stable.

### 4. Residual Reassignment

After the stable granular balls have been generated, each residual sample is evaluated against the current stable balls. The sample is attached to the ball that produces the smallest increase in coding cost when this increase is lower than the cost of retaining the sample in the residual background. Samples that do not satisfy this condition remain in the residual background.

### 5. Downstream Clustering

The stable granular balls form an intermediate representation for downstream clustering. In the included AC pipeline, the stable-ball centers are clustered when the number of generated balls exceeds the requested number of clusters, and the resulting ball-level labels are mapped back to the original samples.

The number of clusters `K` is used only by the downstream clustering procedure and does not participate in granular-ball generation.

---

## Repository Structure

```text
MDL-GBG/
├── Framework.png          # Framework figure
├── mdl_gbg.py             # Core MDL-GBG implementation and AC interface
├── demo.py                # Minimal runnable demo on Iris
├── requirements.txt       # Runtime dependencies
├── pyproject.toml         # Package configuration
└── README.md
```

---

## Run the Demo

```bash
python demo.py
```

The demo uses the Wine dataset bundled with scikit-learn and therefore does not require an internet connection. It reports ARI, ACC, and NMI for the MDL-GBG+AC pipeline.

---

## Basic Usage

### Generate Stable Granular Balls

```python
from mdl_gbg import MDLGBG

model = MDLGBG(scale_data=True)
ball_labels = model.fit_predict(X)
stable_balls = model.get_stable_balls()

print(f"Number of stable balls: {len(stable_balls)}")
```

By default, Min-Max normalization is performed inside `MDLGBG`. When the input has already been normalized, disable internal scaling:

```python
model = MDLGBG(scale_data=False).fit(X_scaled)
```

### MDL-GBG with Agglomerative Clustering

```python
from mdl_gbg import cluster_with_ac

labels = cluster_with_ac(
    X,
    K=n_clusters,
    scale_data=True,
)
```

### Clustering Accuracy

```python
from mdl_gbg import clustering_accuracy

acc = clustering_accuracy(y_true, labels)
```

The accuracy implementation supports both numerical and string-valued class labels.

---

## Key Features

- **MDL-based granular-ball generation**  
  Local generation decisions are determined by description-length comparison rather than dataset-specific quality thresholds.

- **Unified local model competition**  
  Ball retention, binary division, and core-residual modeling are evaluated under the same coding objective.

- **Core-ball-plus-residual modeling**  
  Peripheral samples can be separated from a compact local body without forcing the entire region into a larger ball or an unnecessary binary division.

- **Residual reassignment**  
  Residual samples are reconsidered after the stable-ball structure has been formed, allowing their final placement to be determined in relation to the generated representation.

- **Decision-level interpretability**  
  Each local operation follows from a comparison among explicit structural hypotheses and their coding costs.

- **Non-parametric generation process**  
  The default generation procedure does not require dataset-specific purity thresholds, density cutoffs, overlap thresholds, neighborhood sizes, or a user-specified number of granular balls.

- **Deterministic implementation**  
  For a fixed input matrix and fixed settings, the reference implementation does not rely on random initialization.

---

## Reproducibility Notes

- Min-Max normalization is performed internally by default through `scale_data=True`.
- Do not normalize the data externally and also retain `scale_data=True`; use one preprocessing path only.
- The default implementation evaluates all admissible split positions and residual sizes.
- The granular-ball center is the arithmetic mean of its member samples.
- The granular-ball radius is the maximum Euclidean distance from a member sample to the ball center.
- The default shell-radius factor used by `M3` is `2.0`.
- Class labels are used only for external evaluation and for determining `K` in supervised benchmarking of the downstream clustering procedure; they are not used by MDL-GBG during ball generation.

---

## Citation

```bibtex
@article{xian2026mdlgbg,
  title   = {MDL-GBG: A Non-parametric and Interpretable Granular-Ball Generation Method for Clustering},
  author  = {Xian, Zeqiang and Liu, Caihui and Zhang, Yong and Qiu, Wenjing and Miao, Duoqian and Pedrycz, Witold},
  journal = {arXiv preprint arXiv:2605.08759},
  year    = {2026}
}
```

---

## Related MDL Granular-Ball Works

MDL-GBG is part of an ongoing line of research on MDL-based granular-ball learning.

1. **MDL-GBTRSC: Minimum Description Length based Granular-Ball Tree Regularization for Spectral Clustering**  
   Zeqiang Xian, Caihui Liu, Yong Zhang, Wenjing Qiu  
   <https://doi.org/10.48550/arXiv.2605.22410>

2. **A Boundary-Aware Non-parametric Granular-Ball Classifier Based on Minimum Description Length**  
   Zeqiang Xian, Caihui Liu, Yong Zhang, Wenjing Qiu, Duoqian Miao, Witold Pedrycz  
   <https://doi.org/10.48550/arXiv.2605.11406>

Researchers interested in interpretable, non-parametric, and MDL-based granular-ball learning are welcome to follow the project and discuss related ideas.

---

## Contact

```text
Zeqiang Xian
Gannan Normal University
Email: xianzeqiang@gnnu.edu.cn
```

```text
Caihui Liu
Gannan Normal University
Email: liucaihui@gnnu.edu.cn
```
