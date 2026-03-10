from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import colorstr
from ultralytics.utils.torch_utils import unwrap_model
from ultralytics.data.augment import Compose, v8_transforms, Format, LetterBox
from ultralytics.models.yolo.detect.train import DetectionTrainer

import yaml

from utils.augmentation import RandomSpots
from utils.augmentation import RandomNoise

OWN_AUGMENT_PATH = 'own_augment.yaml'

class CustomizedDataset(YOLODataset):
    """A customized dataset class for image classification with enhanced data augmentation transforms."""

    def __init__(self, *args, data: dict | None = None, task: str = "detect", **kwargs):
        """Initialize a customized classification dataset with enhanced data augmentation transforms."""
        self.spots_cfg = {}
        self.noise_cfg = {}
        self.get_customaugment_cfg()
        super().__init__(*args, data=data, task=task, **kwargs)
    
    def get_customaugment_cfg(self):
        with open(OWN_AUGMENT_PATH, 'r', encoding='utf-8') as yaml_file:
            config = yaml.safe_load(yaml_file)
        self.spots_cfg = config.get("spots", {})
        self.noise_cfg = config.get("noise", {})

    def build_transforms(self, hyp: dict | None = None) -> Compose:
        """Build and append transforms to the list.

        Args:
            hyp (dict, optional): Hyperparameters for transforms.

        Returns:
            (Compose): Composed transforms.
        """
        if self.augment:
            hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
            hyp.mixup = hyp.mixup if self.augment and not self.rect else 0.0
            hyp.cutmix = hyp.cutmix if self.augment and not self.rect else 0.0
            transforms = v8_transforms(self, self.imgsz, hyp)
            transforms.append(RandomSpots(**self.spots_cfg))
            transforms.append(RandomNoise(**self.noise_cfg))

        else:
            transforms = Compose([LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False)])
        transforms.append(
            Format(
                bbox_format="xywh",
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                return_obb=self.use_obb,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask,
                bgr=hyp.bgr if self.augment else 0.0,  # only affect training.
            )
        )
        return transforms


class CustomizedTrainer(DetectionTrainer):
    """A customized trainer class for YOLO classification models with enhanced dataset handling."""

    def build_dataset(self, img_path: str, mode: str = "train", batch: int | None = None):
        """Build a customized dataset for classification training and the validation during training."""
        cfg = self.args
        rect = (mode == "val")
        stride = max(int(unwrap_model(self.model).stride.max() if self.model else 0), 32)
        return CustomizedDataset(
            img_path=img_path,
            imgsz=cfg.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=cfg,
            rect=cfg.rect or rect,
            cache=cfg.cache or None,
            single_cls=cfg.single_cls or False,
            stride=stride,
            pad=0.0 if mode == "train" else 0.5,
            prefix=colorstr(f"{mode}: "),
            task=cfg.task,
            classes=cfg.classes,
            data=self.data,
            fraction=cfg.fraction if mode == "train" else 1.0,
        )
