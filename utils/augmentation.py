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
    
    def __generate_mask(self, h, w) -> np.ndarray:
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
        return mask
    
    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]:
        img = labels['img']
        if np.random.rand() > self.p:
            return labels

        dtype = img.dtype
        h, w = img.shape[:2]

        mask = self.__generate_mask(h, w)

        m = np.expand_dims(mask, axis=-1)
        pos = np.clip(m, 0.0, 1.0)
        neg = np.clip(m, -1.0, 0.0)
        out = img.astype(np.float32)
        out = out + pos * (255.0 - out) + neg * out
        labels['img'] = out.astype(dtype)
        return labels

class RandomNoise:
    def __init__(
        self,
        gaussian_p: float = 0.1,
        gaussian_mean: float = 0.0,
        gaussian_var: float = 10.0,
        saltpepper_p: float = 0.1,
        saltpepper_amount: float = 0.05,
        saltpepper_rate: float = 0.5,
    ):
        self.gaussian_p = gaussian_p
        self.gaussian_mean = gaussian_mean
        self.gaussian_var = gaussian_var
        self.saltpepper_p = saltpepper_p
        self.saltpepper_amount = saltpepper_amount
        self.saltpepper_rate = saltpepper_rate

    def __add_gaussian_noise(self, img: np.ndarray) -> np.ndarray:
        dtype = img.dtype
        out = img.astype(np.float32)
        h, w, c = img.shape
        mask_gaussian = np.random.normal(self.gaussian_mean, self.gaussian_var, size=(h, w, c)).astype(np.float32)
        out = out + mask_gaussian
        return out.astype(dtype=dtype)

    def __add_saltpepper_noise(self, img: np.ndarray) -> np.ndarray:
        out = img.copy()
        h, w, c = out.shape
        num_salt = int(h * w * self.saltpepper_amount * self.saltpepper_rate)
        xx = np.random.randint(0, w, size=(num_salt,))
        yy = np.random.randint(0, h, size=(num_salt,))
        out[yy, xx] = 255
        num_pepper = int(h * w * self.saltpepper_amount * (1 - self.saltpepper_rate))
        xx = np.random.randint(0, w, size=(num_pepper,))
        yy = np.random.randint(0, h, size=(num_pepper,))
        out[yy, xx] = 0
        return out
        

    def __call__(self, labels: dict[str, Any]) -> dict[str, Any]: 
        img = labels['img']
        if np.random.rand() < self.gaussian_p:
            img = self.__add_gaussian_noise(img)
        if np.random.rand() < self.saltpepper_p:
            img = self.__add_saltpepper_noise(img)
        labels['img'] = img
        return labels
    