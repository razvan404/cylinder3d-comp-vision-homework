# -*- coding:utf-8 -*-
# author: Xinge
# @file: load_save_util.py 

import torch


def load_checkpoint(model_load_path, model):
    """Load checkpoint with support for multiple formats.

    Handles:
    - Direct state_dict files
    - Checkpoint files with 'state_dict' or 'model_state_dict' keys
    - DataParallel models with 'module.' prefix
    - spconv 1.x -> 2.x weight format conversion
    """
    my_model_dict = model.state_dict()
    checkpoint = torch.load(model_load_path, map_location='cpu', weights_only=False)

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            pre_weight = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            pre_weight = checkpoint['state_dict']
        else:
            pre_weight = checkpoint
    else:
        pre_weight = checkpoint

    part_load = {}
    match_size = 0
    convert_size = 0
    nomatch_size = 0

    for k in pre_weight.keys():
        value = pre_weight[k]

        # Remove 'module.' prefix from DataParallel models
        clean_key = k.replace('module.', '') if k.startswith('module.') else k

        if clean_key in my_model_dict:
            if my_model_dict[clean_key].shape == value.shape:
                # Direct match - shapes are identical
                match_size += 1
                part_load[clean_key] = value
            elif len(value.shape) == 5 and len(my_model_dict[clean_key].shape) == 5:
                # Try spconv weight conversion: [kD,kH,kW,in,out] -> [out,kD,kH,kW,in]
                converted = value.permute(4, 0, 1, 2, 3).contiguous()
                if my_model_dict[clean_key].shape == converted.shape:
                    convert_size += 1
                    part_load[clean_key] = converted
                else:
                    nomatch_size += 1
            else:
                nomatch_size += 1
        else:
            nomatch_size += 1

    print(f"Loaded weights: {match_size} direct, {convert_size} converted (spconv), {nomatch_size} skipped")

    my_model_dict.update(part_load)
    model.load_state_dict(my_model_dict)

    return model


def load_checkpoint_1b1(model_load_path, model):
    my_model_dict = model.state_dict()
    pre_weight = torch.load(model_load_path)

    part_load = {}
    match_size = 0
    nomatch_size = 0

    pre_weight_list = [*pre_weight]
    my_model_dict_list = [*my_model_dict]

    for idx in range(len(pre_weight_list)):
        key_ = pre_weight_list[idx]
        key_2 = my_model_dict_list[idx]
        value_ = pre_weight[key_]
        if my_model_dict[key_2].shape == pre_weight[key_].shape:
            # print("loading ", k)
            match_size += 1
            part_load[key_2] = value_
        else:
            print(key_)
            print(key_2)
            nomatch_size += 1

    print("matched parameter sets: {}, and no matched: {}".format(match_size, nomatch_size))

    my_model_dict.update(part_load)
    model.load_state_dict(my_model_dict)

    return model
