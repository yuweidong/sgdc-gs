# Copyright (C) 2023, Gaussian-Grouping
# Gaussian-Grouping research group, https://github.com/lkeab/gaussian-grouping
# All rights reserved.
#
# ------------------------------------------------------------------------
# Modified from codes in Gaussian-Splatting 
# GRAPHDECO research group, https://team.inria.fr/graphdeco
#
# ------------------------------------------------------------------------
# Modified by Weidong Yu
# Modifications: Semantic-guided density control module




import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim, loss_cls_3d
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import wandb
import json

from semantic_density_control import SemanticDensityController

def training(dataset, opt, pipe, testing_iterations, saving_iterations,
             checkpoint_iterations, checkpoint, debug_from, use_wandb):
    first_iter = 0
    prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    num_classes = dataset.num_classes
    print("Num classes: ", num_classes)
    classifier = torch.nn.Conv2d(gaussians.num_objects, num_classes, kernel_size=1)
    cls_criterion = torch.nn.CrossEntropyLoss(reduction='none')
    cls_optimizer = torch.optim.Adam(classifier.parameters(), lr=5e-4)
    classifier.cuda()
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1,1,1] if dataset.white_background else [0,0,0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)
    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    semantic_controller = None
    if opt.semantic_density_control_start > 0:
        print("[SGDC] Initializing Semantic Density Controller...")
        semantic_controller = SemanticDensityController(
            classifier=classifier,
            fixed_split_threshold=opt.fixed_split_threshold,
            split_quantile=opt.split_quantile,
            prune_quantile=opt.prune_quantile,
            prune_abs_threshold=opt.prune_abs_threshold,
            min_points_per_instance=opt.min_points_per_instance,
            filter_low_confidence=opt.filter_low_confidence,
            confidence_threshold=opt.confidence_threshold,
            anneal_enable=opt.anneal_enable,
            anneal_start_iter=opt.anneal_start_iter,
            anneal_end_iter=opt.anneal_end_iter,
            anneal_target_factor=opt.anneal_target_factor,
            device="cuda",
            ablation_semantic=opt.ablation_semantic,
            ablation_instance_split=opt.ablation_instance_split,
            ablation_gradient_prune=opt.ablation_gradient_prune
        )
        print(f"[SGDC] Will start at iteration {opt.semantic_density_control_start}, interval {opt.semantic_density_interval}")

    for iteration in range(first_iter, opt.iterations+1):
        if network_gui.conn is None:
            network_gui.try_connect()
        while network_gui.conn is not None:
            try:
                net_image_bytes = None
                (custom_cam, do_training, pipe.convert_SHs_python,
                 pipe.compute_cov3D_python, keep_alive, scaling_modifer) = network_gui.receive()
                if custom_cam is not None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0)*255).byte().permute(1,2,0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()
        gaussians.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        if (iteration - 1) == debug_from:
            pipe.debug = True

        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]
        objects = render_pkg["render_object"]

        # Object loss
        gt_obj = viewpoint_cam.objects.cuda().long()
        logits = classifier(objects)
        loss_obj = cls_criterion(logits.unsqueeze(0), gt_obj.unsqueeze(0)).squeeze().mean()
        loss_obj = loss_obj / torch.log(torch.tensor(num_classes))

        # Image loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)

        loss_obj_3d = None
        if iteration % opt.reg3d_interval == 0:
            logits3d = classifier(gaussians._objects_dc.permute(2,0,1))
            prob_obj3d = torch.softmax(logits3d, dim=0).squeeze().permute(1,0)
            loss_obj_3d = loss_cls_3d(gaussians._xyz.squeeze().detach(), prob_obj3d,
                                       opt.reg3d_k, opt.reg3d_lambda_val,
                                       opt.reg3d_max_points, opt.reg3d_sample_size)
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image)) + loss_obj + loss_obj_3d
        else:
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image)) + loss_obj

        loss.backward()
        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.7f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            if iteration % 500 == 0 and iteration < 15000:
                print(f"[ITER {iteration}] Gaussians: {gaussians.get_xyz.shape[0]}")

            training_report(iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end),
                            testing_iterations, scene, render, (pipe, background), loss_obj_3d, use_wandb)
            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
                torch.save(classifier.state_dict(), os.path.join(scene.model_path,
                           f"point_cloud/iteration_{iteration}",'classifier.pth'))

            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

            should_do = (semantic_controller is not None and
                         iteration >= opt.semantic_density_control_start and
                         iteration % opt.semantic_density_interval == 0 and
                         iteration < opt.densify_until_iter)
            if should_do:
                try:
                    instance_labels = semantic_controller.compute_semantic_labels(gaussians, iteration)
                    split_mask, prune_mask = semantic_controller.compute_split_prune_masks(
                        gaussians, instance_labels, iteration)
                    if split_mask.sum() > 0 or prune_mask.sum() > 0:
                        size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                        old_cnt = gaussians.get_xyz.shape[0]
                        gaussians.semantic_densify_and_prune(
                            split_mask, prune_mask, scene.cameras_extent, max_screen_size=size_threshold)
                        new_cnt = gaussians.get_xyz.shape[0]
                        print(f"[Iter {iteration}] SGDC applied: split={split_mask.sum().item()}, "
                              f"prune={prune_mask.sum().item()}, points: {old_cnt}->{new_cnt}")
                        if use_wandb:
                            wandb.log({"semantic_control/split": split_mask.sum().item(),
                                       "semantic_control/prune": prune_mask.sum().item(),
                                       "semantic_control/points": new_cnt, "iter": iteration})
                except Exception as e:
                    print(f"[Warning] SGDC failed: {e}")
                    import traceback
                    traceback.print_exc()
                    semantic_controller.reset()

            if iteration < opt.densify_until_iter and iteration < opt.semantic_density_control_start:
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005,
                                                scene.cameras_extent, size_threshold)

            if iteration < opt.densify_until_iter and iteration % opt.opacity_reset_interval == 0:
                gaussians.reset_opacity()
            if dataset.white_background and iteration == opt.densify_from_iter:
                gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
                cls_optimizer.step()
                cls_optimizer.zero_grad()

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians.capture(), iteration), scene.model_path + f"/chkpnt{iteration}.pth")

def prepare_output_and_logger(args):
    if not args.model_path:
        unique_str = os.getenv('OAR_JOB_ID', str(uuid.uuid4()))
        args.model_path = os.path.join("./output/", unique_str[:10])
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as f:
        f.write(str(Namespace(**vars(args))))

def training_report(iteration, Ll1, loss, l1_loss, elapsed, testing_iterations,
                    scene, renderFunc, renderArgs, loss_obj_3d, use_wandb):
    if use_wandb:
        if loss_obj_3d:
            wandb.log({"train_loss_patches/l1_loss": Ll1.item(),
                       "train_loss_patches/total_loss": loss.item(),
                       "train_loss_patches/loss_obj_3d": loss_obj_3d.item(),
                       "iter_time": elapsed, "iter": iteration})
        else:
            wandb.log({"train_loss_patches/l1_loss": Ll1.item(),
                       "train_loss_patches/total_loss": loss.item(),
                       "iter_time": elapsed, "iter": iteration})
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        val_cfgs = [{'name':'test','cameras':scene.getTestCameras()},
                    {'name':'train','cameras':[scene.getTrainCameras()[i%len(scene.getTrainCameras())]
                                               for i in range(5,30,5)]}]
        for cfg in val_cfgs:
            if cfg['cameras']:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, cam in enumerate(cfg['cameras']):
                    image = torch.clamp(renderFunc(cam, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt = torch.clamp(cam.original_image.to("cuda"), 0.0, 1.0)
                    if use_wandb and idx < 5:
                        wandb.log({f"{cfg['name']}_view_{cam.image_name}/render": [wandb.Image(image)]})
                        if iteration == testing_iterations[0]:
                            wandb.log({f"{cfg['name']}_view_{cam.image_name}/ground_truth": [wandb.Image(gt)]})
                    l1_test += l1_loss(image, gt).mean().double()
                    psnr_test += psnr(image, gt).mean().double()
                psnr_test /= len(cfg['cameras'])
                l1_test /= len(cfg['cameras'])
                print(f"\n[ITER {iteration}] Evaluating {cfg['name']}: L1 {l1_test} PSNR {psnr_test}")
                if use_wandb:
                    wandb.log({f"{cfg['name']}/loss_viewpoint - l1_loss": l1_test,
                               f"{cfg['name']}/loss_viewpoint - psnr": psnr_test})
        if use_wandb:
            wandb.log({"scene/opacity_histogram": scene.gaussians.get_opacity,
                       "total_points": scene.gaussians.get_xyz.shape[0],
                       "iter": iteration})
        torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = ArgumentParser()
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[1_000, 7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[1_000, 7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--config_file", type=str, default="config.json")
    parser.add_argument("--use_wandb", action='store_true', default=False)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    if os.path.exists(args.config_file):
        with open(args.config_file, 'r') as f:
            config = json.load(f)
        for k, v in config.items():
            if hasattr(args, k):
                setattr(args, k, v)

    print("Optimizing", args.model_path)
    if args.use_wandb:
        wandb.init(project="gaussian-splatting", config=args, name=args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args),
             args.test_iterations, args.save_iterations,
             args.checkpoint_iterations, args.start_checkpoint,
             args.debug_from, args.use_wandb)
    print("\nTraining complete.")