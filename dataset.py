# coding:utf8
import os
import glob
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils import data
from torchvision import transforms

from PIL import Image
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True


class GaussianBlur(object):
    """blur a single image on CPU"""

    def __init__(self, kernel_size):
        radias = kernel_size // 2
        kernel_size = radias * 2 + 1
        self.blur_h = nn.Conv2d(3, 3, kernel_size=(kernel_size, 1),
                                stride=1, padding=0, bias=False, groups=3)
        self.blur_v = nn.Conv2d(3, 3, kernel_size=(1, kernel_size),
                                stride=1, padding=0, bias=False, groups=3)
        self.k = kernel_size
        self.r = radias

        self.blur = nn.Sequential(
            nn.ReflectionPad2d(radias),
            self.blur_h,
            self.blur_v
        )

        self.pil_to_tensor = transforms.ToTensor()
        self.tensor_to_pil = transforms.ToPILImage()

    def __call__(self, img):
        img = self.pil_to_tensor(img).unsqueeze(0)

        sigma = np.random.uniform(0.1, 2.0)
        x = np.arange(-self.r, self.r + 1)
        x = np.exp(-np.power(x, 2) / (2 * sigma * sigma))
        x = x / x.sum()
        x = torch.from_numpy(x).view(1, -1).repeat(3, 1)

        self.blur_h.weight.data.copy_(x.view(3, 1, self.k, 1))
        self.blur_v.weight.data.copy_(x.view(3, 1, 1, self.k))

        with torch.no_grad():
            img = self.blur(img)
            img = img.squeeze()

        img = self.tensor_to_pil(img)

        return img


class TwoCropsTransform:
    """Take two random crops of one image as the query and key."""

    def __init__(self, base_transform):
        self.base_transform = base_transform

    def __call__(self, x):
        q = self.base_transform(x)
        k = self.base_transform(x)
        return torch.stack([q, k])


class DataSet(data.Dataset):

    def __init__(self, root, lists, mean, std, flag,
                 two_views=False, with_view_labels=False):
        with open(lists, 'r') as f:
            lines = f.readlines()
        imgs = []
        labels = []
        views = []

        for line in lines:
            imgs.append(os.path.join(root, line.split()[1]))
            labels.append(int(line.split()[2]))
            if with_view_labels:
                views.append(int(line.split()[3]))

        self.imgs = imgs
        self.labels = labels
        self.views = views

        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

        s = 1
        color_jitter = transforms.ColorJitter(0.5 * s, 0.5 * s, 0.5 * s, 0.05 * s)
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomChoice([
                transforms.RandomRotation(30),
                transforms.RandomPerspective(),
            ]),
            transforms.RandomApply([color_jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            GaussianBlur(kernel_size=11),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(scale=(0.02, 0.2))
        ])
        if flag == 'train':
            if two_views:
                transform_train = TwoCropsTransform(transform_train)
            self.transforms = transform_train
        else:
            self.transforms = transform_test

        self.view_label = with_view_labels

    def __getitem__(self, index):

        img_path = self.imgs[index]
        label = self.labels[index]

        data = Image.open(img_path)
        data = self.transforms(data)
        if self.view_label:
            view = self.views[index]
            return data, label, view
        return data, label

    def __len__(self):
        return len(self.imgs)


class TripletDataSet(data.Dataset):

    def __init__(self, root, lists, mean, std, flag, two_views=False):
        data = pd.read_csv(lists, sep='\t', header=None)
        data.columns = ['id', 'fn', 'class', 'view']
        data.fn = root + '/' + data.fn
        self.data = data

        self.classes = self.data['class'].unique()
        self.views = self.data['view'].unique()
#        self.make_triplet_list(len(self.imgs))

        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

        s = 1
        color_jitter = transforms.ColorJitter(0.5 * s, 0.5 * s, 0.5 * s, 0.05 * s)
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomChoice([
                transforms.RandomRotation(30),
                transforms.RandomPerspective(),
            ]),
            transforms.RandomApply([color_jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            GaussianBlur(kernel_size=11),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(scale=(0.02, 0.2))
        ])
        if flag == 'train':
            self.transforms = transform_train
        else:
            self.transforms = transform_test

    def make_triplet_list(self, ntriplets):
        print('Processing Triplet Generation ...')
        np_labels = np.asarray(self.labels)
        views = np.asarray(self.views)

        self.triplets = []
        for class_idx in np.unique(np_labels):
            idx = np.where(np_labels==class_idx)[0]
            a = np.random.choice(idx, idx.size, replace=True)
            b = np.random.choice(idx, idx.size, replace=True)
            while np.any((a-b)==0):
                np.random.shuffle(b)
            c = np.random.choice(np.where(np_labels!=class_idx)[0], idx.size, replace=True)
            self.triplets.extend(list(zip(*[a,b,c])))           

        print('Done!')

    def __getitem__(self, index):
        _, fn_a, label_a, view_a = self.data.iloc[index].values
        diff_label = np.random.choice(np.delete(self.classes, label_a))
        sample_sv = self.data.groupby(by='class').get_group(diff_label).groupby(by='view').get_group(view_a).sample()
        diff_view = self.views[np.random.choice(np.where(self.views!=view_a)[0])]
        sample_sa = self.data.groupby(by='class').get_group(label_a).groupby(by='view').get_group(diff_view).sample()
        _, fn_sa, label_sa, view_sa = sample_sa.values[0]
        _, fn_sv, label_sv, view_sv = sample_sv.values[0]

        img_a = self.transforms(Image.open(fn_a))
        img_sa = self.transforms(Image.open(fn_sa))
        img_sv = self.transforms(Image.open(fn_sv))

        return img_a, img_sa, img_sv, \
               label_a, label_sa, label_sv, \
               np.where(self.views==view_a)[0].item(), \
               np.where(self.views==view_sa)[0].item(), \
               np.where(self.views==view_sv)[0].item()

    def __len__(self):
        return len(self.data)


class SFD(data.Dataset):
    def __init__(self, root, lists, mean, std, flag):
        data = pd.read_csv(os.path.join(root, lists))
        mapping = {'c0': 0, 'c1': 6, 'c2': 4, 'c3': 5, 'c4': 3,
                   'c5': 17, 'c6': 16, 'c7': 19, 'c8': 7, 'c9': 21}
        data['Label'] = data.classname.apply(lambda x: mapping[x])

        self.root = os.path.join(root, 'imgs/train')
        self.imgs = data.img.values
        self.labels = data.Label.values
        self.subdir = data.classname.values

        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

        s = 1
        color_jitter = transforms.ColorJitter(0.5 * s, 0.5 * s, 0.5 * s, 0.05 * s)
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomChoice([
                transforms.RandomRotation(30),
                transforms.RandomPerspective(),
            ]),
            transforms.RandomApply([color_jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            GaussianBlur(kernel_size=11),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(scale=(0.02, 0.2))
        ])
        if flag == 'train':
            if two_views:
                transform_train = TwoCropsTransform(transform_train)
            self.transforms = transform_train
        else:
            self.transforms = transform_test

    def __getitem__(self, index):

        img_path = os.path.join(self.root, self.subdir[index], self.imgs[index])
        label = self.labels[index]

        data = Image.open(img_path)
        data = self.transforms(data)
        return data, label

    def __len__(self):
        return len(self.imgs)


class AUCDD_V1(data.Dataset):
    def __init__(self, root, lists, mean, std, flag):
        data = pd.read_csv(os.path.join(root, lists))
        data.Image = data.Image.str.replace("/distracted.driver", root)
        mapping = {0: 0, 1: 5, 2: 3, 3: 6, 4: 4, 5: 17, 6: 16,
                   7: 7, 8: 19, 9: 21}
        data.Label = data.Label.apply(lambda x: mapping[x])

        self.imgs = data.Image.values
        self.labels = data.Label.values

        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

        s = 1
        color_jitter = transforms.ColorJitter(0.5 * s, 0.5 * s, 0.5 * s, 0.05 * s)
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomChoice([
                transforms.RandomRotation(30),
                transforms.RandomPerspective(),
            ]),
            transforms.RandomApply([color_jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            GaussianBlur(kernel_size=11),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(scale=(0.02, 0.2))
        ])
        if flag == 'train':
            if two_views:
                transform_train = TwoCropsTransform(transform_train)
            self.transforms = transform_train
        else:
            self.transforms = transform_test

    def __getitem__(self, index):

        img_path = self.imgs[index]
        label = self.labels[index]

        data = Image.open(img_path)
        data = self.transforms(data)
        return data, label

    def __len__(self):
        return len(self.imgs)


class EZZ2021(data.Dataset):
    def __init__(self, root, lists, mean, std, flag):
        self.imgs = glob.glob(os.path.join(root, "*/*/*.jpg"))
        mapping = {'c0': 0, 'c1': 6, 'c2': 4, 'c3': 5, 'c4': 3,
                   'c5': 17, 'c6': 16, 'c7': 19, 'c8': 7, 'c9': 21}
        self.labels = [mapping[f.split("/")[-2]] for f in self.imgs]
        
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

        s = 1
        color_jitter = transforms.ColorJitter(0.5 * s, 0.5 * s, 0.5 * s, 0.05 * s)
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomChoice([
                transforms.RandomRotation(30),
                transforms.RandomPerspective(),
            ]),
            transforms.RandomApply([color_jitter], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            GaussianBlur(kernel_size=11),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(scale=(0.02, 0.2))
        ])
        if flag == 'train':
            if two_views:
                transform_train = TwoCropsTransform(transform_train)
            self.transforms = transform_train
        else:
            self.transforms = transform_test

    def __getitem__(self, index):

        img_path = self.imgs[index]
        label = self.labels[index]

        data = Image.open(img_path)
        data = self.transforms(data)
        return data, label

    def __len__(self):
        return len(self.imgs)


if __name__ == '__main__':

#    dataset = TripletDataSet('./data/night/cam1', 'data-splits/Leave-one-camera-out-setting/Day/Cam1_2_3_to_4/Cam1_2_3_train.txt', [], [], flag='train')
#    img, label = dataset[0]
#    for img, label in dataset:
#        print(img.size(), img.float().mean(), label)
#    dataset = AUCDD_V1('/mnt/Data/datasets/hpc/AUCDD-V2/v1_cam1_no_split',
#                       'Test_data_list.csv', [12,12,12], [1,1,1], flag='test')
#    dataset = SFD('/mnt/Data/datasets/hpc/state-farm-distracted-driver-detection',
#                       'driver_imgs_list.csv', [12,12,12], [1,1,1], flag='test')

    dataset = EZZ2021('/mnt/Data/datasets/hpc/EZZ2021/', None, [12,12,12], [1,1,1], flag='test')
    import ipdb ; ipdb.set_trace() 