import os
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]


class VOC2007MultiLabel(Dataset):
    """PASCAL VOC 2007 multi-label dataset.

    Returns image tensor, multi-hot label vector and image id.
    """

    def __init__(self, data_root, split="trainval", transform=None):
        self.data_root = data_root
        self.split = split
        self.transform = transform
        self.img_dir = os.path.join(data_root, "JPEGImages")
        self.anno_dir = os.path.join(data_root, "Annotations")
        list_file = os.path.join(data_root, "ImageSets", "Main", split + ".txt")
        with open(list_file, "r") as f:
            self.ids = [line.strip().split()[0] for line in f if line.strip()]
        self.labels = self._load_labels()
        self.targets = torch.from_numpy(self.labels).float()

    def _load_labels(self):
        n = len(self.ids)
        labels = np.zeros((n, len(VOC_CLASSES)), dtype=np.float32)
        cls_to_idx = {c: i for i, c in enumerate(VOC_CLASSES)}
        for i, img_id in enumerate(self.ids):
            xml_path = os.path.join(self.anno_dir, img_id + ".xml")
            root = ET.parse(xml_path).getroot()
            for obj in root.findall("object"):
                name = obj.find("name").text.strip()
                if name in cls_to_idx:
                    labels[i, cls_to_idx[name]] = 1.0
        return labels

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        img_path = os.path.join(self.img_dir, img_id + ".jpg")
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx], idx


def build_transforms(train=True):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def sample_partial_mask(labels, prob, seed, epoch=0):
    """Sample the known-label mask for partial-label learning.

    Each label is observed independently with probability `prob`.
    prob >= 1.0 keeps all labels (fully supervised setting).
    Returns float tensor with 1 = observed, 0 = unknown.
    """
    if prob >= 1.0:
        return torch.ones_like(labels)
    g = torch.Generator()
    g.manual_seed(int(seed) * 100003 + int(epoch))
    known = (torch.rand(labels.shape, generator=g) < prob).float()
    return known
