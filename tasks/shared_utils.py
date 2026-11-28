import copy
import logging
import os
import os.path as osp
from os.path import join

import torch
from torch.utils.data import ConcatDataset, DataLoader

from utils.optimizer import create_optimizer
from utils.scheduler import create_scheduler

logger = logging.getLogger(__name__)


def get_media_types(datasources):
    """get the media types for for all the dataloaders.

    Args:
        datasources (List): List of dataloaders or datasets.

    Returns: List. The media_types.

    """
    if isinstance(datasources[0], DataLoader):
        datasets = [dataloader.dataset for dataloader in datasources]
    else:
        datasets = datasources
    media_types = [
        dataset.datasets[0].media_type
        if isinstance(dataset, ConcatDataset)
        else dataset.media_type
        for dataset in datasets
    ]

    return media_types


def setup_model(
    config, model_cls, find_unused_parameters=False
):
    logger.info("Creating model")
    config = copy.deepcopy(config)

    model = model_cls(config=config)

    if getattr(config.model, 'low_resource', False):
        # 8-bit LLM is already on CUDA via device_map="auto"
        # Move non-LLM submodules to CUDA explicitly
        device = torch.device(config.device)
        for name, child in model.named_children():
            if name != 'llm':
                child.to(device)
    else:
        model = model.to(torch.device(config.device))
    model_without_ddp = model
    if config.distributed and not getattr(config.model, 'low_resource', False):
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[config.gpu],
            find_unused_parameters=find_unused_parameters,  # `False` for image-only task
            gradient_as_bucket_view=True
        )
    optimizer = create_optimizer(config.optimizer, model, config)
    scheduler = create_scheduler(config.scheduler, optimizer)
    scaler = torch.cuda.amp.GradScaler(enabled=config.optimizer.scaler_enable, growth_interval=100)

    start_epoch = 0
    global_step = 0

    # auto resume the latest checkpoint
    if config.get("auto_resume", False):
        logger.info("Auto resuming")
        model_latest = join(config.output_dir, "ckpt_latest.pth")
        model_best = join(config.output_dir, "ckpt_best.pth")
        large_num = -1
        for p in os.listdir(config.output_dir):
            if 'ckpt' in p:
                num = p.split('_')[1].split('.')[0]
                if str.isnumeric(num):
                    if int(num) > large_num:
                        large_num = int(num)
        if large_num != -1:
            model_latest = join(config.output_dir, f"ckpt_{large_num:02d}.pth")
        if osp.isfile(model_latest) and not config.pretrained_path:
            config.pretrained_path = model_latest
            config.resume = True
        elif osp.isfile(model_best) and not config.pretrained_path:
            config.pretrained_path = model_best
            config.resume = True
        else:
            logger.info(f"Not found checkpoint in {config.output_dir}")
    
    if osp.isfile(config.img_projector_path):
        img_projector_sd = torch.load(config.img_projector_path, map_location="cpu", weights_only=False)
        msg = model_without_ddp.object_img_proj.load_state_dict(img_projector_sd)
        logger.info(f"Loaded pretrained image projector from {config.img_projector_path}.")

    if osp.isfile(config.pretrained_path):
        checkpoint = torch.load(config.pretrained_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint["model"]

        if config.resume:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
            start_epoch = checkpoint["epoch"] + 1
            global_step = checkpoint["global_step"]
        keys_to_delete = []
        model_sd = model_without_ddp.state_dict()
        for name, param in state_dict.items():
            if name not in model_sd:
                continue
            if param.size() != model_sd[name].size():
                # For embedding/lm_head vocab size changes (e.g., max_obj_num change),
                # resize checkpoint param to match model, copying the matching prefix
                if ('embed_tokens' in name or 'lm_head' in name) and param.dim() == 2:
                    new_param = model_sd[name].clone()
                    min_rows = min(param.size(0), new_param.size(0))
                    new_param[:min_rows] = param[:min_rows]
                    state_dict[name] = new_param
                    logger.info(f"Resized {name}: {param.size(0)} -> {new_param.size(0)} (copied {min_rows} rows)")
                else:
                    keys_to_delete.append(name)
        for key in keys_to_delete:
            del state_dict[key]
        msg = model_without_ddp.load_state_dict(state_dict, strict=False)
        logger.info(msg)
        logger.info(f"Loaded checkpoint from {config.pretrained_path}.")
    else:
        logger.warning("No pretrained checkpoint provided, training from scratch.")

    return (
        model,
        model_without_ddp,
        optimizer,
        scheduler,
        scaler,
        start_epoch,
        global_step,
    )
