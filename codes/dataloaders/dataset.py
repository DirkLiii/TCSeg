import itertools

import h5py
import numpy
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt as distance
from skimage import segmentation as skimage_seg
from skimage.transform import resize
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler


def random_rot_flip_dis(image, label, dis):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    dis = np.rot90(dis, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    dis = np.flip(dis, axis=axis).copy()
    return image, label, dis


class PancreasOverlapDis(Dataset):
    """ Pancreas Dataset """

    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = self._base_dir + '/train.list'
        test_path = self._base_dir + '/test.list'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        if num is not None:
            # random.shuffle(self.image_list)
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(self._base_dir + "/Pancreas_h5/" + image_name + "_norm.h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        dis = np.load('/data/dirk/SSL-Gen-Seg/SSL/data/Pancreas/Pancreas_h5_Dis/' + image_name + '_dis.npy')
        sample = {'data': image, 'label': label, 'dis': dis}
        if self.transform:
            sample = self.transform(sample)
        return sample



class LAHeartPreDis(Dataset):
    """ LA Dataset """

    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = self._base_dir + '/train.list'
        test_path = self._base_dir + '/test.list'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        self.num = num
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(self._base_dir + "/2018LA_Seg_Training Set/" + image_name + "/mri_norm2.h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        dis = np.load('/data/dirk/SSL-Gen-Seg/SSL/data/LA/2018LA_Seg_Training Set_Dis/' + image_name + '/dis.npy')
        # dis = np.load('/data/dirk/SSL-Gen-Seg/SSL/data/LA/2018LA_Seg_Training Set_Dis_Torch/' + image_name + '/dis.npy')
        sample = {'image': image, 'label': label, 'dis': dis}
        if self.transform:
            sample = self.transform(sample)
        return sample


class BratsPreDis(Dataset):
    def __init__(self, base_dir=None, split='train', num=None, transform=None):
        self._base_dir = base_dir
        self.transform = transform
        self.sample_list = []

        train_path = self._base_dir + '/train.txt'
        test_path = self._base_dir + '/test.txt'

        if split == 'train':
            with open(train_path, 'r') as f:
                self.image_list = f.readlines()
        elif split == 'test':
            with open(test_path, 'r') as f:
                self.image_list = f.readlines()

        self.image_list = [item.replace('\n', '') for item in self.image_list]
        self.num = num
        if num is not None:
            self.image_list = self.image_list[:num]
        print("total {} samples".format(len(self.image_list)))

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        image_name = self.image_list[idx]
        h5f = h5py.File(self._base_dir + "/data/" + image_name + ".h5", 'r')
        image = h5f['image'][:]
        label = h5f['label'][:]
        dis = np.load('/data/dirk/SSL-Gen-Seg/SSL/data/BraTS2019/BraTS2019_h5_Dis/' + image_name + '_dis.npy')
        sample = {'image': image, 'label': label, 'dis': dis}
        if self.transform:
            sample = self.transform(sample)
        return sample



class RandomCrop(object):
    """
    Crop randomly the image in a sample
    Args:
    output_size (int): Desired output size
    """

    def __init__(self, output_size, with_dis=False):
        self.output_size = output_size
        self.with_dis = with_dis

    def __call__(self, sample):
        image, label = sample['image'], sample['label']
        if self.with_dis:
            dis = sample['dis']

        # pad the sample if necessary
        if label.shape[0] <= self.output_size[0] or label.shape[1] <= self.output_size[1] or label.shape[2] <= \
                self.output_size[2]:
            pw = max((self.output_size[0] - label.shape[0]) // 2 + 3, 0)
            ph = max((self.output_size[1] - label.shape[1]) // 2 + 3, 0)
            pd = max((self.output_size[2] - label.shape[2]) // 2 + 3, 0)
            image = np.pad(image, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)
            label = np.pad(label, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)
            if self.with_dis:
                dis = np.pad(dis, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)

        (w, h, d) = image.shape

        w1 = np.random.randint(0, w - self.output_size[0])
        h1 = np.random.randint(0, h - self.output_size[1])
        d1 = np.random.randint(0, d - self.output_size[2])

        label = label[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        image = image[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        if self.with_dis:
            dis = dis[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
            return {'image': image, 'label': label, 'dis': dis}
        else:
            return {'image': image, 'label': label}


class RandomRotFlipDis(object):
    """
    Crop randomly flip the dataset in a sample
    Args:
    output_size (int): Desired output size
    """

    def __call__(self, sample):
        image, label, dis = sample['image'], sample['label'], sample['dis']
        image, label, dis = random_rot_flip_dis(image, label, dis)

        return {'image': image, 'label': label, 'dis': dis}



class ToTensorOverlapDis(object):
    """Convert ndarrays in sample to Tensors."""
    def __call__(self, sample):
        image = sample['data']
        image = image.reshape(1, image.shape[0], image.shape[1], image.shape[2]).astype(numpy.float32)
        cons_image = sample['cons_image']
        cons_image = cons_image.reshape(1, cons_image.shape[0], cons_image.shape[1], cons_image.shape[2]).astype(numpy.float32)
        return {'data': torch.from_numpy(image), 'label': torch.from_numpy(sample['label']).long(),
                'dis': torch.from_numpy(sample['dis']).float(),
                'x_range': sample['normal_range_x'], 'y_range': sample['normal_range_y'],
                'z_range': sample['normal_range_z']}, \
               {'data': torch.from_numpy(cons_image), 'label': torch.from_numpy(sample['cons_label']).long(),
                'dis': torch.from_numpy(sample['cons_dis']).float(),
                'x_range': sample['cons_range_x'], 'y_range': sample['cons_range_y'], 'z_range': sample['cons_range_z']}


class RandomCropOverlap96Dis(object):
    """
    Crop randomly the data in a sample
    Args:
    output_size (int): Desired output size
    """

    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label, dis = sample['data'], sample['label'], sample['dis']
        # pad the sample if necessary
        if label.shape[0] <= self.output_size[0] or label.shape[1] <= self.output_size[1] or label.shape[2] <= \
                self.output_size[2]:
            pw = max((self.output_size[0] - label.shape[0]) // 2 + 1, 0)
            ph = max((self.output_size[1] - label.shape[1]) // 2 + 1, 0)
            pd = 0
            image = numpy.pad(image, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)
            label = numpy.pad(label, [(pw, pw), (ph, ph), (pd, pd)], mode='constant', constant_values=0)

        (w, h, d) = image.shape
        w1 = numpy.random.randint(0, w - self.output_size[0])
        h1 = numpy.random.randint(0, h - self.output_size[1])
        d1 = numpy.random.randint(0, d - self.output_size[2])

        cons_start_x = numpy.random.randint(0, w1) if w1 != 0 else w1
        cons_start_y = numpy.random.randint(0, h1) if h1 != 0 else h1
        cons_start_z = numpy.random.randint(0, d1) if d1 != 0 else d1

        # no-overlap issues
        cons_start_x = w1 - int(96/2) if w1 - cons_start_x > 96 else cons_start_x
        cons_start_y = h1 - int(96/2) if h1 - cons_start_y > 96 else cons_start_y
        cons_start_z = d1 - int(96/2) if d1 - cons_start_z > 96 else cons_start_z

        cons_image = image[cons_start_x:cons_start_x + self.output_size[0],
                     cons_start_y:cons_start_y + self.output_size[1],
                     cons_start_z:cons_start_z + self.output_size[2]]

        cons_label = label[cons_start_x:cons_start_x + self.output_size[0],
                     cons_start_y:cons_start_y + self.output_size[1],
                     cons_start_z:cons_start_z + self.output_size[2]]

        cons_dis = dis[cons_start_x:cons_start_x + self.output_size[0],
                     cons_start_y:cons_start_y + self.output_size[1],
                     cons_start_z:cons_start_z + self.output_size[2]]

        label = label[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        image = image[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]
        dis = dis[w1:w1 + self.output_size[0], h1:h1 + self.output_size[1], d1:d1 + self.output_size[2]]

        # print(d1, self.output_size[2], cons_start_z)
        assert cons_image.shape == image.shape, print(cons_image.shape, image.shape)
        assert cons_label.shape == label.shape, print(cons_label.shape, label.shape)

        a = image[0 if cons_start_x < w1 else cons_start_x-w1:96-(w1-cons_start_x) if cons_start_x < w1 else 96,
            0 if cons_start_y < h1 else cons_start_y-h1:96-(h1-cons_start_y) if cons_start_y < h1 else 96,
            0 if cons_start_z < d1 else cons_start_z-d1:96-(d1-cons_start_z) if cons_start_z < d1 else 96]

        b = cons_image[0 if cons_start_x > w1 else w1-cons_start_x:96-(cons_start_x-w1) if cons_start_x > w1 else 96,
            0 if cons_start_y > h1 else h1-cons_start_y:96-(cons_start_y-h1) if cons_start_y > h1 else 96,
            0 if cons_start_z > d1 else d1-cons_start_z:96-(cons_start_z-d1) if cons_start_z > d1 else 96]

        assert numpy.all(numpy.equal(a, b)), "?"
        return {'data': image, 'label': label, 'dis': dis, 'cons_image': cons_image, 'cons_label': cons_label, 'cons_dis': cons_dis,
                'normal_range_x': [0 if cons_start_x < w1 else cons_start_x-w1, 96-(w1-cons_start_x) if cons_start_x < w1 else 96],
                'cons_range_x': [0 if cons_start_x > w1 else w1-cons_start_x, 96-(cons_start_x-w1) if cons_start_x > w1 else 96],
                'normal_range_y': [0 if cons_start_y < h1 else cons_start_y-h1, 96-(h1-cons_start_y) if cons_start_y < h1 else 96],
                'cons_range_y': [0 if cons_start_y > h1 else h1-cons_start_y, 96-(cons_start_y-h1) if cons_start_y > h1 else 96,],
                'normal_range_z': [0 if cons_start_z < d1 else cons_start_z-d1, 96-(d1-cons_start_z) if cons_start_z < d1 else 96],
                'cons_range_z': [0 if cons_start_z > d1 else d1-cons_start_z, 96-(cons_start_z-d1) if cons_start_z > d1 else 96]}


class ToTensorPreDis(object):
    """Convert ndarrays in sample to Tensors."""

    def __call__(self, sample):
        image = sample['image']
        label = sample['label']
        dis = sample['dis']
        image = image.reshape(1, image.shape[0], image.shape[1], image.shape[2]).astype(np.float32)
        return {'image': torch.from_numpy(image), 'label': torch.from_numpy(label).long(), 'dis': torch.from_numpy(dis).float()}


class TwoStreamBatchSampler(Sampler):
    """Iterate two sets of indices

    An 'epoch' is one iteration through the primary indices.
    During the epoch, the secondary indices are iterated through
    as many times as needed.
    """

    def __init__(self, primary_indices, secondary_indices, batch_size, secondary_batch_size):
        self.primary_indices = primary_indices
        self.secondary_indices = secondary_indices
        self.secondary_batch_size = secondary_batch_size
        self.primary_batch_size = batch_size - secondary_batch_size

        assert len(self.primary_indices) >= self.primary_batch_size > 0
        assert len(self.secondary_indices) >= self.secondary_batch_size > 0

    def __iter__(self):
        primary_iter = iterate_once(self.primary_indices)
        secondary_iter = iterate_eternally(self.secondary_indices)
        return (
            primary_batch + secondary_batch
            for (primary_batch, secondary_batch)
            in zip(grouper(primary_iter, self.primary_batch_size),
                   grouper(secondary_iter, self.secondary_batch_size))
        )

    def __len__(self):
        return len(self.primary_indices) // self.primary_batch_size


def iterate_once(iterable):
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)

    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    "Collect data into fixed-length chunks or blocks"
    # grouper('ABCDEFG', 3) --> ABC DEF"
    args = [iter(iterable)] * n
    return zip(*args)
