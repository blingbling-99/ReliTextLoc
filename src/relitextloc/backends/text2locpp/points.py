"""Extracted frozen inference-only point batching and coarse cell dataset.

No query poses, GT, data augmentation or language regeneration is included.
"""
from typing import List
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch
from .types import Object3d, Cell
from .config import CLASS_TO_COLOR, COLOR_NAMES, CLASS_TO_INDEX

def batch_object_points(objects: List[Object3d], transform, use_fps=False, use_gather=False, use_knn=False,
                        keep_num=0, replace_color = False, replace_random = False, constraint_all=False):
    """Generates a PyG-Batch for the objects of a single cell.
    Note: Aggregating an entire batch of cells into a single PyG-Batch would exceed the limit of 256 sub-graphs.
    Note: The objects can be transformed / augmented freely, as their center-points are encoded separately.

    Args:
        objects (List[Object3d]): Cell objects
        transform: PyG-Transform
    """

    # CARE: Transforms not working with batches?! Doing it object-by-object here!
    if use_knn:
        assert use_fps
        rgb = [torch.tensor(obj.rgb, dtype=torch.float).cuda() for obj in objects]
        xyz = [torch.tensor(obj.xyz, dtype=torch.float).cuda() for obj in objects]


        if use_gather:
            xyz, rgb = zip(*[fps(xyz_i.unsqueeze(0), keep_num, rgb_i.unsqueeze(0)) for xyz_i, rgb_i in zip (xyz, rgb)])
        else:
            xyz, rgb = zip(*[fps2(xyz_i.unsqueeze(0), keep_num, rgb_i.unsqueeze(0)) for xyz_i, rgb_i in zip (xyz, rgb)])

        return torch.cat(xyz)

    else:
        
        if use_fps:
            rgb = [torch.tensor(obj.rgb, dtype=torch.float).cuda() for obj in objects]
            xyz = [torch.tensor(obj.xyz, dtype=torch.float).cuda() for obj in objects]


            if use_gather:
                xyz, rgb = zip(*[fps(xyz_i.unsqueeze(0), keep_num, rgb_i.unsqueeze(0)) for xyz_i, rgb_i in zip (xyz, rgb)])
            else:
                xyz, rgb = zip(*[fps2(xyz_i.unsqueeze(0), keep_num, rgb_i.unsqueeze(0)) for xyz_i, rgb_i in zip (xyz, rgb)])

            data_list = [
                Data(
                    x=rgb_i.squeeze(0), pos=xyz_i.squeeze(0)
                )
                for rgb_i, xyz_i in zip(rgb, xyz)
            ]

        else:
            if replace_color:
                data_list = [
                    Data(
                        x=torch.tensor(CLASS_TO_COLOR[obj.label], dtype=torch.float).unsqueeze(0).repeat(len(obj.rgb), 1) / 255, pos=torch.tensor(obj.xyz, dtype=torch.float)
                    )
                    for obj in objects
                ]

            else:
                if constraint_all:
                    data_list = [
                            Data(
                                x=torch.tensor(obj.rgb, dtype=torch.float), pos=torch.tensor(obj.xyz, dtype=torch.float),
                                y=torch.tensor([CLASS_TO_INDEX[obj.label]], dtype=torch.float),
                                y_color=torch.tensor([COLOR_NAMES.index(obj.get_color_text())], dtype=torch.float),
                            )
                            for obj in objects
                        ]
                else:
                    data_list = [
                        Data(
                            x=torch.tensor(obj.rgb, dtype=torch.float), pos=torch.tensor(obj.xyz, dtype=torch.float),

                        )
                        for obj in objects
                    ]
        
        for i in range(len(data_list)):
            data_list[i] = transform(data_list[i])

        assert len(data_list) >= 1
        batch = Batch.from_data_list(data_list)
    return batch

class Kitti360CoarseCellOnlyDataset(Dataset):
    def __init__(self, cells: List[Cell], transform, is_global = False, replace_color = False):
        """Dataset to return only the cells for encoding during evaluation
        NOTE: The way the cells are read from the Cells-Only-Dataset, they may have been augmented differently during the actual training. Cells-Only does not flip and shuffle!
        """
        super().__init__()

        self.cells = cells
        self.transform = transform
        self.is_global = is_global
        self.replace_color = replace_color
        self.multiple = 0

    def __getitem__(self, idx):
        cell = self.cells[idx]
        assert len(cell.objects) >= 1
        object_points = batch_object_points(cell.objects, self.transform, replace_color=self.replace_color) #, replace_random=self.replace_random)
        if self.multiple != 0:

            object_points_list = []
            objects_list = []
            for _ in range(self.multiple):
                cell_objects = []
                while len(cell_objects) == 0:
                    cell_objects = [obj for obj in cell.objects if np.random.rand() > 0.25]
                mul_object_points = batch_object_points(cell_objects, self.transform, replace_color=self.replace_color)
                object_points_list.append(mul_object_points)
                objects_list.append(cell_objects)

        else:
            object_points_list = None
            objects_list = None


        if self.is_global:
            x = object_points.x
            pos = object_points.pos
            ind = torch.zeros(len(x))
            for i in range(len(object_points.ptr)):
                ind[i:(i+1)] = i
            ind = ind / len(x)
            x = torch.cat([x, ind.unsqueeze(-1)], dim = -1)
            global_points = Batch.from_data_list([Data(x=x, pos=pos)])
        else:
            global_points = None

        return {
            "cells": cell,
            "cell_ids": cell.id,
            "objects": cell.objects,
            "object_points": object_points,
            "objects_list": objects_list,
            "object_points_list":object_points_list,
            "global_points": global_points,
        }

    def __len__(self):
        return len(self.cells)

def collate_fn(data):
        batch = {}
        for key in data[0].keys():
            batch[key] = [data[i][key] for i in range(len(data))]
        return batch
