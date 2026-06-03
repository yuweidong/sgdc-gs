import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple
import warnings

class SemanticDensityController:
    
    def __init__(self, 
                 classifier: torch.nn.Module,
                 fixed_split_threshold: float = 0.0002,
                 split_quantile: float = 0.75,
                 prune_quantile: float = 0.05,
                 prune_abs_threshold: float = 0.00005,
                 min_points_per_instance: int = 10,
                 filter_low_confidence: int = 1,
                 confidence_threshold: float = 0.7,
                 anneal_enable: int = 1,
                 anneal_start_iter: int = 5000,
                 anneal_end_iter: int = 15000,
                 anneal_target_factor: float = 0.5,
                 device: str = 'cuda',
                 ablation_semantic: int = 1,
                 ablation_instance_split: int = 1,
                 ablation_gradient_prune: int = 1,
                 bg_split_quantile: float = 0.95):
        
        self.classifier = classifier
        self.device = device
        
        self.fixed_split_threshold = fixed_split_threshold
        self.split_quantile = split_quantile
        self.prune_quantile = prune_quantile
        self.prune_abs_threshold = prune_abs_threshold
        self.min_points_per_instance = min_points_per_instance
        self.filter_low_confidence = bool(filter_low_confidence)
        self.confidence_threshold = confidence_threshold
        
        self.anneal_enable = bool(anneal_enable)
        self.anneal_start_iter = anneal_start_iter
        self.anneal_end_iter = anneal_end_iter
        self.anneal_target_factor = anneal_target_factor
        
        self.ablation_semantic = bool(ablation_semantic)
        self.ablation_instance_split = bool(ablation_instance_split)
        self.ablation_gradient_prune = bool(ablation_gradient_prune)
        
        self.bg_split_quantile = bg_split_quantile
        
        self.statistics_history = []
        
        print(f"[SGDC] Initialized: fixed_split={fixed_split_threshold}, "
              f"split_q={split_quantile}, prune_q={prune_quantile}, prune_abs={prune_abs_threshold}")
        print(f"[SGDC] Ablation flags: semantic={self.ablation_semantic}, instance_split={self.ablation_instance_split}, gradient_prune={self.ablation_gradient_prune}")
        if self.anneal_enable:
            print(f"[SGDC] Annealing enabled: start={anneal_start_iter}, end={anneal_end_iter}, target_factor={anneal_target_factor}")
        print(f"[SGDC] Background split quantile: {self.bg_split_quantile}")

    def _get_current_split_threshold(self, iteration):
        if not self.anneal_enable or iteration < self.anneal_start_iter:
            return self.fixed_split_threshold
        if iteration >= self.anneal_end_iter:
            return self.fixed_split_threshold * self.anneal_target_factor
        t = (iteration - self.anneal_start_iter) / (self.anneal_end_iter - self.anneal_start_iter)
        current = self.fixed_split_threshold * (1 - (1 - self.anneal_target_factor) * t)
        return current

    def compute_semantic_labels(self, gaussians, iteration: int) -> torch.Tensor:
 
        if not self.ablation_semantic:
            N = gaussians.get_xyz.shape[0]
            return torch.zeros(N, dtype=torch.long, device=self.device)
        
        with torch.no_grad():
            try:
                obj_features = gaussians._objects_dc  # [N, 1, num_objects]
                
                if obj_features.dim() == 3:
                    obj_features = obj_features.transpose(0, 2)  # [num_objects, 1, N]
                    obj_features = obj_features.transpose(1, 2)  # [num_objects, N, 1]
                    obj_features = obj_features.unsqueeze(0)     # [1, num_objects, N, 1]
                
                logits = self.classifier(obj_features)  # [1, num_classes, N, 1]
                
                if logits.dim() == 4:
                    logits = logits.squeeze(0).squeeze(-1)  # [num_classes, N]
                    logits = logits.transpose(0, 1)         # [N, num_classes]
                
                labels = torch.argmax(logits, dim=1)
                
                if self.filter_low_confidence:
                    probs = torch.softmax(logits, dim=1)
                    max_probs, _ = torch.max(probs, dim=1)
                    low_conf_mask = max_probs < self.confidence_threshold
                    labels[low_conf_mask] = -1
                    
                    if iteration % 500 == 0 and low_conf_mask.any():
                        low_count = low_conf_mask.sum().item()
                        total = labels.shape[0]
                        print(f"[SGDC] Low confidence: {low_count}/{total} ({low_count/total*100:.1f}%)")
                
                return labels
                
            except Exception as e:
                warnings.warn(f"Classifier failed: {e}, using fallback labels (all 0)")
                return torch.zeros(gaussians.get_xyz.shape[0], dtype=torch.long, device=self.device)

    def compute_split_prune_masks(self,
                                 gaussians,
                                 instance_labels: torch.Tensor,
                                 iteration: int) -> Tuple[torch.Tensor, torch.Tensor]:
        
        N = gaussians.get_xyz.shape[0]
        device = self.device
        
        grad = gaussians.xyz_gradient_accum / (gaussians.denom + 1e-7)  # [N, 1]
        grad = grad.squeeze()  # [N]
        smooth_grad = grad  
        
        current_fixed_split = self._get_current_split_threshold(iteration)
        
        split_mask = torch.zeros(N, dtype=torch.bool, device=device)
        prune_mask = torch.zeros(N, dtype=torch.bool, device=device)
        
        if self.ablation_instance_split:
            unique_labels = torch.unique(instance_labels)
            
            valid_grads = smooth_grad[instance_labels != -1]
            if len(valid_grads) > 0:
                global_split_threshold = torch.quantile(valid_grads, self.split_quantile).item()
            else:
                global_split_threshold = current_fixed_split
            
            bg_mask = instance_labels == -1
            bg_grads = smooth_grad[bg_mask]
            if bg_grads.numel() > 0:
                bg_split_thresh = torch.quantile(bg_grads, self.bg_split_quantile).item()
                effective_bg_split_thresh = max(bg_split_thresh, current_fixed_split)
                bg_split = bg_grads > effective_bg_split_thresh
                bg_indices = torch.where(bg_mask)[0]
                split_mask[bg_indices[bg_split]] = True
            
            for label in unique_labels:
                if label == -1:
                    continue
                mask = instance_labels == label
                num_points = mask.sum().item()
                if num_points == 0:
                    continue
                inst_grads = smooth_grad[mask]
                if num_points >= self.min_points_per_instance:
                    split_thresh = torch.quantile(inst_grads, self.split_quantile).item()
                else:
                    split_thresh = global_split_threshold
                effective_split_thresh = max(split_thresh, current_fixed_split)
                inst_split = inst_grads > effective_split_thresh
                indices = torch.where(mask)[0]
                split_mask[indices[inst_split]] = True
        
        else:
            split_mask = smooth_grad > current_fixed_split

        if self.ablation_gradient_prune:
            if self.ablation_instance_split:
                unique_labels = torch.unique(instance_labels)
                valid_grads = smooth_grad[instance_labels != -1]
                if len(valid_grads) > 0:
                    global_prune_threshold = torch.quantile(valid_grads, self.prune_quantile).item()
                else:
                    global_prune_threshold = 0.0
                
                bg_mask = instance_labels == -1
                bg_grads = smooth_grad[bg_mask]
                if bg_grads.numel() > 0:
                    bg_prune_thresh = torch.quantile(bg_grads, self.prune_quantile).item()
                    bg_prune = (bg_grads < bg_prune_thresh) & (bg_grads < self.prune_abs_threshold)
                    bg_indices = torch.where(bg_mask)[0]
                    prune_mask[bg_indices[bg_prune]] = True
                
                for label in unique_labels:
                    if label == -1:
                        continue
                    mask = instance_labels == label
                    num_points = mask.sum().item()
                    if num_points == 0:
                        continue
                    inst_grads = smooth_grad[mask]
                    if num_points >= self.min_points_per_instance:
                        prune_thresh = torch.quantile(inst_grads, self.prune_quantile).item()
                    else:
                        prune_thresh = global_prune_threshold
                    inst_prune = (inst_grads < prune_thresh) & (inst_grads < self.prune_abs_threshold)
                    indices = torch.where(mask)[0]
                    prune_mask[indices[inst_prune]] = True
            else:
                prune_thresh = torch.quantile(smooth_grad, self.prune_quantile).item()
                prune_mask = (smooth_grad < prune_thresh) & (smooth_grad < self.prune_abs_threshold)
        else:
            prune_mask = torch.zeros(N, dtype=torch.bool, device=device)
        
        if iteration % 500 == 0:
            split_count = split_mask.sum().item()
            prune_count = prune_mask.sum().item()
            num_instances = len(torch.unique(instance_labels)) - (1 if (instance_labels == -1).any() else 0)
            print(f"[SGDC] Iter {iteration}: split={split_count}, prune={prune_count}, instances={num_instances}, current_split_th={current_fixed_split:.6f}")
            self.statistics_history.append({
                'iter': iteration,
                'split': split_count,
                'prune': prune_count,
                'instances': num_instances
            })
        
        return split_mask, prune_mask
    
    def reset(self):
        self.statistics_history.clear()
        print("[SGDC] Reset")