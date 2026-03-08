import random
import cv2
import numpy as np
from typing import Any

class RandomSpots:
    def __init__(
        self,
        p: float = 0.3,
        n_min: int = 2,
        n_max: int = 5,
        r_min: int = 10,
        r_max: int = 45,
        alpha_min: float = 0.06,
        alpha_max: float = 0.18,
        blur_k: int = 15,
        light_prob: float = 0.5,
    ):
        self.n_min = n_min
        self.n_max = n_max
        self.r_min = r_min
        self.r_max = r_max
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.blur_k = blur_k
        self.light_prob = light_prob
        self.p = p
    
    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        img = labels['img']
        if np.random.rand() > self.p:
            return labels

        dtype = img.dtype
        h, w = img.shape[:2]

        num = np.random.randint(self.n_min, self.n_max)
        cx = np.random.randint(0, w - 1, size=(num, 1, 1)).astype(np.float32)
        cy = np.random.randint(0, h - 1, size=(num, 1, 1)).astype(np.float32)
        r = np.random.randint(self.r_min, self.r_max, size=(num, 1, 1)).astype(np.float32)
        sign = np.where(np.random.rand(num, 1, 1) < self.light_prob, 1.0, -1.0).astype(np.float32)
        alpha = np.random.rand(num, 1, 1).astype(np.float32)

        xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        xx = np.expand_dims(xx, axis=0)
        yy = np.expand_dims(yy, axis=0)

        circles = (((xx - cx) ** 2 + (yy - cy) ** 2) <= (r ** 2)).astype(np.float32)
        mask = (circles * sign * alpha).sum(axis=0)

        if blur_k % 2 == 0:
            blur_k += 1
        mask = cv2.GaussianBlur(mask, (blur_k, blur_k), 0).astype(np.float32)

        out = img.astype(np.float32)
        m = np.expand_dims(mask, axis=-1)
        pos = np.clip(m, 0.0, 1.0)
        neg = np.clip(m, -1.0, 0.0)
        out = out + pos * (255.0 - out) + neg * out
        return out.astype(dtype)
