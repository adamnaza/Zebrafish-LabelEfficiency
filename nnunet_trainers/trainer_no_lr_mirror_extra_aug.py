"""nnU-Net trainer for the augmentation ablation: no left-right mirroring plus two extra augmentations.

1. Elastic deformation. A smooth random warp of the image and the labels together.
   It moves a voxel by up to 10 voxels and is applied to 30% of the training patches.
2. Coarse dropout. One box of the image is set to 0 and the labels stay the same.
   The box covers about 2-8% of the patch and is applied to 30% of the training patches.

Everything else is the same as trainer_no_lr_mirror.py.
"""
import torch
from batchgeneratorsv2.transforms.noise.blank_rectangle import BlankRectangleTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform

from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.trainer_no_lr_mirror import \
    nnUNetTrainer_NoLRMirror


class nnUNetTrainer_NoLRMirror_ExtraAug(nnUNetTrainer_NoLRMirror):
    """No left-right mirroring, plus elastic deformation and coarse dropout."""

    p_elastic = 0.3
    elastic_scale = (0.05, 0.15)        # smoothness, as a share of the patch edge
    elastic_magnitude_voxels = (0, 10)  # largest move of a voxel
    p_erase = 0.3
    erase_side_share = (0.27, 0.43)     # box side / patch edge. 0.27^3 is 2% and 0.43^3 is 8% of the patch.

    @staticmethod
    def get_training_transforms(patch_size, *args, **kwargs):
        pipeline = nnUNetTrainer_NoLRMirror.get_training_transforms(patch_size, *args, **kwargs)
        transforms = pipeline.transforms
        cls = nnUNetTrainer_NoLRMirror_ExtraAug

        # 1. Turn on elastic deformation in the spatial transform of nnU-Net.
        spatial = [t for t in transforms if isinstance(t, SpatialTransform)]
        assert len(spatial) == 1, "expected one SpatialTransform in the default pipeline"
        spatial[0].p_elastic_deform = cls.p_elastic
        spatial[0].elastic_deform_scale = cls.elastic_scale
        spatial[0].elastic_deform_magnitude = cls.elastic_magnitude_voxels

        # 2. Add coarse dropout after the intensity augmentations and before mirroring.
        box_sizes = tuple((max(1, int(edge * cls.erase_side_share[0])), int(edge * cls.erase_side_share[1]) + 1)
                          for edge in patch_size)
        erase = RandomTransform(BlankRectangleTransform(rectangle_size=box_sizes, rectangle_value=0,
                                                        num_rectangles=1),
                                apply_probability=cls.p_erase)
        insert_before = next(i for i, t in enumerate(transforms)
                             if isinstance(t, (MirrorTransform, RemoveLabelTansform)))
        transforms.insert(insert_before, erase)
        return pipeline


class nnUNetTrainer_NoLRMirror_ExtraAug_500epochs(nnUNetTrainer_NoLRMirror_ExtraAug):
    """Same augmentation, 500 epochs. Used for every model of the ablation."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 500
