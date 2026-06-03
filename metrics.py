from pathlib import Path
import os
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from utils.loss_utils import ssim
import json
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser
import gc

def process_batch(renders_dir, gt_dir, batch_size=20):
    files = sorted([f for f in os.listdir(renders_dir) if f.endswith('.png')])
    
    all_results = {
        'ssim': [],
        'psnr': [],
        'lpips': [],
        'image_names': []
    }
    
    try:
        import lpips
        loss_fn = lpips.LPIPS(net='vgg').cuda()
        lpips_available = True
    except ImportError:
        lpips_available = False
    
    for i in range(0, len(files), batch_size):
        batch_files = files[i:i+batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(files)-1)//batch_size + 1} ({len(batch_files)} images)")
        
        for fname in tqdm(batch_files, desc=f"Batch {i//batch_size + 1}"):
            try:
                torch.cuda.empty_cache()
                
                render = Image.open(os.path.join(renders_dir, fname))
                gt = Image.open(os.path.join(gt_dir, fname))
                
                if render.mode != 'RGB':
                    render = render.convert('RGB')
                if gt.mode != 'RGB':
                    gt = gt.convert('RGB')
                
                render_tensor = tf.to_tensor(render).unsqueeze(0).cuda()
                gt_tensor = tf.to_tensor(gt).unsqueeze(0).cuda()
                
                render_tensor = render_tensor[:, :3, :, :]
                gt_tensor = gt_tensor[:, :3, :, :]
                
                ssim_val = ssim(render_tensor, gt_tensor)
                
                psnr_val = psnr(render_tensor, gt_tensor)
                
                lpips_val = 0
                if lpips_available:
                    render_lpips = render_tensor * 2 - 1 
                    gt_lpips = gt_tensor * 2 - 1
                    lpips_val = loss_fn(render_lpips, gt_lpips).item()
                
                all_results['ssim'].append(ssim_val.item() if isinstance(ssim_val, torch.Tensor) else ssim_val)
                all_results['psnr'].append(psnr_val.item() if isinstance(psnr_val, torch.Tensor) else psnr_val)
                all_results['lpips'].append(lpips_val)
                all_results['image_names'].append(fname)
                
                del render_tensor, gt_tensor
                
            except Exception as e:
                print(f"Error processing {fname}: {e}")
                all_results['ssim'].append(0.0)
                all_results['psnr'].append(0.0)
                all_results['lpips'].append(0.0)
                all_results['image_names'].append(fname)
        
        gc.collect()
        torch.cuda.empty_cache()
    
    return all_results

def evaluate(model_paths):
    for scene_dir in model_paths:
        try:
            print(f"\nEvaluating: {scene_dir}")
            
            test_dir = Path(scene_dir) / "test"
            
            for method in os.listdir(test_dir):
                print(f"Method: {method}")
                
                method_dir = test_dir / method
                renders_dir = method_dir / "renders"
                gt_dir = method_dir / "gt"
                
                if not renders_dir.exists() or not gt_dir.exists():
                    print(f"Missing renders or gt directory")
                    continue
                
                results = process_batch(renders_dir, gt_dir, batch_size=10)
                
                if not results['ssim']:
                    print("No results computed")
                    continue
                
                ssim_avg = sum(results['ssim']) / len(results['ssim'])
                psnr_avg = sum(results['psnr']) / len(results['psnr'])
                lpips_avg = sum(results['lpips']) / len(results['lpips'])
                
                print(f"  SSIM : {ssim_avg:>12.7f}")
                print(f"  PSNR : {psnr_avg:>12.7f}")
                print(f"  LPIPS: {lpips_avg:>12.7f}")
                
                full_results = {
                    method: {
                        "SSIM": ssim_avg,
                        "PSNR": psnr_avg,
                        "LPIPS": lpips_avg
                    }
                }
                
                per_view_results = {
                    method: {
                        "SSIM": {name: val for name, val in zip(results['image_names'], results['ssim'])},
                        "PSNR": {name: val for name, val in zip(results['image_names'], results['psnr'])},
                        "LPIPS": {name: val for name, val in zip(results['image_names'], results['lpips'])}
                    }
                }
                
                with open(os.path.join(scene_dir, "results_fixed.json"), 'w') as f:
                    json.dump(full_results, f, indent=True)
                
                with open(os.path.join(scene_dir, "per_view_fixed.json"), 'w') as f:
                    json.dump(per_view_results, f, indent=True)
                
                print(f"Results saved to {scene_dir}/results_fixed.json")
                
        except Exception as e:
            print(f"Error evaluating {scene_dir}: {e}")

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument('--model_paths', '-m', required=True, nargs="+", type=str, default=[])
    args = parser.parse_args()
    
    evaluate(args.model_paths)