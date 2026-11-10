## Semantic-Guided Density Control for Compact Semantic 3D Gaussian Splatting

Primitive-based instantiation of SGDC, built on top of [gaussian grouping](https://github.com/lkeab/gaussian-grouping/). The anchor-based instantiation on ObjectGS is available at [sgdc-objectgs](https://github.com/ZehuiWU2009/sgdc-objectgs/).

---

### Installation

Clone the repository locally and install dependencies:

```bash
git clone https://github.com/yuweidong/sgdc-gs.git
cd sgdc-gs

conda create -n SGDC_GS python=3.8 -y
conda activate SGDC_GS

conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch
pip install plyfile==0.8.1 tqdm scipy wandb opencv-python scikit-learn lpips

pip install submodules/diff-gaussian-rasterization
pip install submodules/simple-knn
``` 

### Preparing the data

You can download the LERF-Mask dataset from this [link](https://huggingface.co/mqye/Gaussian-Grouping/tree/main/data/lerf_mask).

### Training and Evaluation
#### LERF-Mask
##### Ramen scene

```bash
bash script/train_lerf.sh lerf/ramen 1
python metrics.py -m output/lerf/ramen
python render_lerf_mask.py -m output/lerf/ramen --skip_train
python script/eval_lerf_mask.py ramen
``` 
##### Figurines scene
```bash
bash script/train_lerf.sh lerf/figurines 1
python metrics.py -m output/lerf/figurines
python render_lerf_mask.py -m output/lerf/figurines --skip_train
python script/eval_lerf_mask.py figurines
``` 
##### Teatime scene
```bash
bash script/train_lerf.sh lerf/teatime 1
python metrics.py -m output/lerf/teatime
python render_lerf_mask.py -m output/lerf/teatime --skip_train
python script/eval_lerf_mask.py teatime
``` 

#### Mip-NeRF 360
```bash
bash script/train.sh mipnerf360/counter 4
python metrics.py -m output/lerf/counter
``` 

### Acknowledgements
This project is built upon [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [Gaussian Grouping](https://github.com/lkeab/gaussian-grouping/) . We gratefully acknowledge the authors for open-sourcing their code and making this research possible.
