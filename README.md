<div align="center">

# 🧊 Semantic-Guided Density Control for Compact Semantic 3D Gaussian Splatting

<p>
  <img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-green.svg">
  <img alt="python" src="https://img.shields.io/badge/Python-3.8-blue.svg">
  <img alt="pytorch" src="https://img.shields.io/badge/PyTorch-1.12.1-ee4c2c.svg">
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-11.3-76B900.svg">
  <img alt="3DGS" src="https://img.shields.io/badge/3D%20Gaussian%20Splatting-orange.svg">
</p>

<p align="center">
  🚀 Primitive-based instantiation of SGDC, built on top of
  <a href="https://github.com/lkeab/gaussian-grouping/">Gaussian Grouping</a>.
</p>

<p align="center">
  🎯 The anchor-based instantiation on <b>ObjectGS</b> is available at
  <a href="https://github.com/ZehuiWU2009/sgdc-objectgs/">sgdc-objectgs</a>.
</p>

</div>

---

## 📑 Table of Contents

- [✨ Highlights](#-highlights)
- [📦 Installation](#-installation)
- [🗂️ Preparing the Data](#️-preparing-the-data)
- [🏋️ Training & Evaluation](#️-training--evaluation)
  - [🍜 LERF-Mask](#-lerf-mask)
  - [📷 Mip-NeRF 360](#-mip-nerf-360)
- [🙏 Acknowledgements](#-acknowledgements)
- [📜 Citation](#-citation)

---

## ✨ Highlights

| | |
|:---|:---|
| 🧠 **Semantic-Guided** | Density control driven by scene semantics |
| 🧊 **Compact Representation** | Fewer, better-placed Gaussians for smaller models |
| 🔧 **Drop-in Pipeline** | Built on Gaussian Grouping & 3DGS toolchains |
| 📊 **Benchmarked** | Reproducible results on LERF-Mask & Mip-NeRF 360 |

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

Each scene follows the same four-step flow: **train → metrics → render → evaluate**.

#### Ramen scene
```bash
bash script/train_lerf.sh lerf/ramen 1
python metrics.py -m output/lerf/ramen
python render_lerf_mask.py -m output/lerf/ramen --skip_train
python script/eval_lerf_mask.py ramen
```

#### Figurines scene
```bash
bash script/train_lerf.sh lerf/figurines 1
python metrics.py -m output/lerf/figurines
python render_lerf_mask.py -m output/lerf/figurines --skip_train
python script/eval_lerf_mask.py figurines
```

#### Teatime scene
```bash
bash script/train_lerf.sh lerf/teatime 1
python metrics.py -m output/lerf/teatime
python render_lerf_mask.py -m output/lerf/teatime --skip_train
python script/eval_lerf_mask.py teatime
```

### 📷 Mip-NeRF 360

```bash
bash script/train.sh mipnerf360/counter 4
python metrics.py -m output/lerf/counter
```

---

## 🙏 Acknowledgements

This project is built upon:

- 🧊 [**3D Gaussian Splatting**](https://github.com/graphdeco-inria/gaussian-splatting)
- 🎭 [**Gaussian Grouping**](https://github.com/lkeab/gaussian-grouping/)

We gratefully acknowledge the authors for open-sourcing their code and making this research possible.

---

## 📜 Citation

If you find this work useful, please consider citing:

```bibtex
@article{sgdc2026,
  title  = {Semantic-Guided Density Control for Compact Semantic 3D Gaussian Splatting},
  author = {Yu, Weidong and others},
  year   = {2026}
}
```

---

<div align="center">

**⭐ Star this repo if it helps your research! ⭐**

</div>
