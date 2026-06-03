# Semantic-Guided Density Control for Compact and Efficient 3D Gaussian Scene Representation



# 1. 克隆仓库（submodules 已经在里面了）
git clone https://github.com/yuweidong/sgdc-gs.git
cd sgdc-gs

# 2. 安装依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# 3. 编译 submodules（关键！）
cd submodules/diff-gaussian-rasterization
pip install -e .
cd ../simple-knn
pip install -e .
cd ../..



bash script/train_lerf.sh lerf/ramen 1

cd ~/Projects/SGDC
python metrics.py -m output/lerf/ramen

python render_lerf_mask.py -m output/lerf/ramen --skip_train

python script/eval_lerf_mask.py ramen

bash script/train.sh mipnerf360/counter 2

cd ~/Projects/SGDC
python metrics.py -m output/mipnerf360/counter

python train.py --dataset data/lerf/ramen --output output/train

bash script/train_lerf.sh lerf/figurines 1

```
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

cd ~/Projects/study
python remove_semantic.py
    /home/yuweidong/Projects/SGDC/output/lerf/ramen/point_cloud/iteration_30000/point_cloud.ply
\

   /home/yuweidong/Projects/SGDC/output/lerf/ramen/point_cloud_standard.ply

cd /home/yuweidong/Projects/gaussian-splatting/SIBR_viewers
./install/bin/SIBR_gaussianViewer_app -m /home/yuweidong/Projects/SGDC/output/lerf/ramen

```bash
python replica_miou.py \
    output/replica/room_0/train/ours_30000/objects_pred_raw \
    data/replica/room_0/semantic_class
```

```
# 4. 训练（使用 --eval 参数）
python train.py -s data/ramen -m output/vanilla_3dgs --eval

# 5. 渲染测试集
python render.py -m output/vanilla_3dgs --skip_train

# 6. 评估 PSNR
python metrics.py -m output/vanilla_3dgs
```
