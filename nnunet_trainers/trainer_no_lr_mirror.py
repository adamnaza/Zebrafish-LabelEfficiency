"""nnU-Net trainer with the default augmentation, but no mirroring along the left-right axis of the fish.

In the scans the left and right eye sit at opposite ends of z (axis 0 of the exported arrays).
Mirroring along z would turn a left eye into a right eye while the label still says left eye.
So this trainer removes that axis from mirroring, in training and at test time.
All other augmentations are the nnU-Net defaults.
"""
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_NoLRMirror(nnUNetTrainer):
    """Default nnU-Net training without left-right mirroring."""

    left_right_axis_in_raw_data = 0  # z in the exported (z, y, x) arrays

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        # nnU-Net may reorder the axes. Find where the left-right axis ends up.
        left_right_axis = list(self.plans_manager.transpose_forward).index(self.left_right_axis_in_raw_data)
        dim = len(self.configuration_manager.patch_size)
        if dim == 3:
            mirror_axes = tuple(a for a in (0, 1, 2) if a != left_right_axis)
        else:
            # A 2D network sees slices along axis 0. Its two axes are axes 1 and 2.
            mirror_axes = tuple(a for a in (0, 1) if a + 1 != left_right_axis)
        self.print_to_log_file(f"NoLRMirror: left-right axis = {left_right_axis}, mirror_axes = {mirror_axes}")
        self.inference_allowed_mirroring_axes = mirror_axes
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes


class nnUNetTrainer_NoLRMirror_500epochs(nnUNetTrainer_NoLRMirror):
    """Same augmentation, 500 epochs. Used for every model of the main experiment."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 500
