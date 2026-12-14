<div align="center">

# 🧊 Semantic-Guided Density Control for Compact Semantic 3D Gaussian Splatting

<p>
  <img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-green.svg">
  <img alt="Computers & Graphics 2026" src="https://img.shields.io/badge/Computers_%26_Graphics-2026-red.svg">
  <img alt="visitors" src="https://komarev.com/ghpvc/?username=yuweidong&repo=sgdc-gs&label=Visitors&color=blue">
</p>

<div align="center">

**⭐ Star this repo if it helps your research! ⭐**

</div>

> **Note on implementations:** This repo is the **primitive-based** instantiation of SGDC, built on top of [Gaussian Grouping](https://github.com/lkeab/gaussian-grouping/). An **anchor-based** instantiation of SGDC on [ObjectGS](https://github.com/RuijieZhu94/ObjectGS/) lives at [sgdc-objectgs](https://github.com/ZehuiWU2009/sgdc-objectgs/).

</div>
<p align="center">
  <img src="assets/pipline.jpg" alt="SGDC Pipeline" width="80%">
</p>

> **Framework overview:** The framework is illustrated with Gaussian Grouping as a representative primitive-based backbone. It first performs confidence-guided semantic labelling, which partitions representation units into reliable and uncertain groups. It then applies asymmetric per-instance quantile splitting with annealing, using a low threshold for reliable units to encourage detail densification and a high threshold for uncertain units to suppress redundant growth. Finally, gradient-aware pruning removes low-contribution units.

---



## ✨ Highlights

| | |
|:---|:---|
| 🧠 **Semantic-Guided** | Semantic confidence guides unit densification and pruning |
| 🧊 **Compact Representation** | 33.5-61.0% fewer units with comparable rendering quality |
| 🔧 **Backbone-Agnostic** | One formulation for Gaussian Grouping and ObjectGS |
| 📊 **Comprehensive Evaluation** | Validated on LERF-Mask, Replica, and Mip-NeRF 360 |

---

## 📦 Installation

Clone the repository locally and install dependencies:

```bash
# 1. Clone
git clone https://github.com/yuweidong/sgdc-gs.git
cd sgdc-gs

# 2. Create & activate conda environment
conda create -n SGDC_GS python=3.8 -y
conda activate SGDC_GS

# 3. Install PyTorch (CUDA 11.3)
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch

# 4. Install Python packages
pip install plyfile==0.8.1 tqdm scipy wandb opencv-python scikit-learn lpips

# 5. Install local CUDA submodules
pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
```

> 💡 **Tip:** The CUDA submodules require a working NVCC toolchain matching CUDA 11.3. Verify with `nvcc --version` before step 5.

---

## 🗂️ Preparing the Data

Download the **LERF-Mask** dataset from
[Hugging Face](https://huggingface.co/mqye/Gaussian-Grouping/tree/main/data/lerf_mask)
and place it under the expected data directory before training.

---

## 🏋️ Training & Evaluation

### 🍜 LERF-Mask

Each scene follows the same four-step flow: **train → render → evaluate → metrics**.

#### Ramen scene
```bash
bash script/train_lerf.sh lerf/ramen 1
```
```bash
python render_lerf_mask.py -m output/lerf/ramen --skip_train
```
```bash
python script/eval_lerf_mask.py ramen
```
```bash
python metrics.py -m output/lerf/ramen
```

#### Figurines scene
```bash
bash script/train_lerf.sh lerf/figurines 1
```
```bash
python render_lerf_mask.py -m output/lerf/figurines --skip_train
```
```bash
python script/eval_lerf_mask.py figurines
```
```bash
python metrics.py -m output/lerf/figurines
```

#### Teatime scene
```bash
bash script/train_lerf.sh lerf/teatime 1
```
```bash
python render_lerf_mask.py -m output/lerf/teatime --skip_train
```
```bash
python script/eval_lerf_mask.py teatime
```
```bash
python metrics.py -m output/lerf/teatime
```

### 📷 Mip-NeRF 360

```bash
bash script/train.sh mipnerf360/counter 4
```
```bash
python metrics.py -m output/lerf/counter
```

---

## 🙏 Acknowledgements

This project is built upon[**3D Gaussian Splatting**](https://github.com/graphdeco-inria/gaussian-splatting) and [**Gaussian Grouping**](https://github.com/lkeab/gaussian-grouping/). We gratefully acknowledge the authors for open-sourcing their code and making this research possible.

---

## 📜 Citation

If you find this work useful, please consider citing:

```bibtex
@article{yu2026semantic,
  title     = {Semantic-guided density control for compact semantic {3D} {G}aussian splatting},
  author    = {Yu, Weidong and Wu, Zehui and Lu, Jing},
  journal   = {Computers \& Graphics},
  year      = {2026},
  doi       = {10.1016/j.cag.2026.104860},
  publisher = {Elsevier}
}
```

---
