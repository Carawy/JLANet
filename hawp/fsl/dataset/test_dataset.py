import torch
from torch.utils.data import Dataset
from torch.utils.data.dataloader import default_collate
import json
import copy
from PIL import Image
import os
import os.path as osp
import numpy as np
import cv2
class TestDatasetWithAnnotations(Dataset):
    '''
    Format of the annotation file
    annotations[i] has the following dict items:
    - filename  # of the input image, str 
    - height    # of the input image, int
    - width     # of the input image, int
    - lines     # of the input image, list of list, N*4
    - junc      # of the input image, list of list, M*2
    '''

    def __init__(self, root, ann_file, transform = None):
        self.root = root
        with open(ann_file, 'r') as _:
            self.annotations = json.load(_)
        self.transform = transform
    
    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = copy.deepcopy(self.annotations[idx])
        # image = Image.open(osp.join(self.root,ann['filename'])).convert('RGB')
        # image = io.imread(osp.join(self.root,ann['filename']))#.astype(float)[:,:,:3]
        image_path = osp.join(self.root, ann['filename'])
        # cv2.imread may corrupt non-ASCII Windows paths.  Reading bytes with
        # NumPy and decoding them keeps the Unicode path in Python.
        encoded = np.fromfile(image_path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"OpenCV could not decode image: {image_path}")
        image = image.astype(float)
        # image = cv2.imread(osp.join(self.root,ann['filename']))[:,:,::-1]
        if len(image.shape) == 2:
            image = np.stack((image,image,image),axis=-1)

        image = image.astype(float)[:,:,:3]
        # image = io.imread(osp.join(self.root,ann['filename'])).astype(float)[:,:,:3]
        for key, _type in (['junc',np.float32],
                            ['lines',  np.float32]):
            ann[key] = np.array(ann[key],dtype=_type)

        if self.transform is not None:
            return self.transform(image,ann)
        return image, ann
    def image(self, idx):
        ann = copy.deepcopy(self.annotations[idx])
        image = Image.open(osp.join(self.root,ann['filename'])).convert('RGB')
        return image
    @staticmethod
    def collate_fn(batch):
        return (default_collate([b[0] for b in batch]),
                [b[1] for b in batch])
