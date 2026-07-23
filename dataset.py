import os
import numpy as np
import torch
from torchvision import datasets
from PIL import Image


class _IndexedMixin:
    """Mixin that adds index-returning __getitem__ for adversarial training.

    Standard torchvision datasets return (img, target). This mixin extends
    them to return (img, target, index) so that loss functions can maintain
    per-sample state (e.g. soft labels for Relearning / temporal ensembling).
    """

    def _to_pil(self, img):
        """Convert a dataset sample to a PIL Image. Override in subclasses."""
        return Image.fromarray(img)

    def _get_target(self, index):
        """Return the target for a given index. Override if needed."""
        return self.targets[index]

    def __getitem__(self, index):
        img = self._to_pil(self.data[index])
        target = self._get_target(index)

        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target, index


class CIFAR10(_IndexedMixin, datasets.CIFAR10):
    """CIFAR-10 dataset returning (image, target, index)."""

    def __init__(self, root, train=True, transform=None,
                 target_transform=None, download=False):
        super().__init__(root, train=train, transform=transform,
                         target_transform=target_transform, download=download)
        # Unify interface for older torchvision versions
        if not hasattr(self, 'data'):
            if self.train:
                self.data, self.targets = self.train_data, self.train_labels
            else:
                self.data, self.targets = self.test_data, self.test_labels

    @property
    def num_classes(self):
        return 10


class CIFAR100(_IndexedMixin, datasets.CIFAR100):
    """CIFAR-100 dataset returning (image, target, index)."""

    def __init__(self, root, train=True, transform=None,
                 target_transform=None, download=False):
        super().__init__(root, train=train, transform=transform,
                         target_transform=target_transform, download=download)
        if not hasattr(self, 'data'):
            if self.train:
                self.data, self.targets = self.train_data, self.train_labels
            else:
                self.data, self.targets = self.test_data, self.test_labels

    @property
    def num_classes(self):
        return 100


class SVHN(_IndexedMixin, datasets.SVHN):
    """SVHN dataset returning (image, target, index)."""

    def __init__(self, root, split='train', transform=None,
                 target_transform=None, download=False):
        super().__init__(root, split=split, transform=transform,
                         target_transform=target_transform, download=download)
        if not hasattr(self, 'data'):
            if self.train:
                self.data, self.targets = self.train_data, self.train_labels
            else:
                self.data, self.targets = self.test_data, self.test_labels
        self.targets = self.labels

    def _to_pil(self, img):
        # SVHN images are channels-first (C, H, W); convert to (H, W, C)
        return Image.fromarray(np.transpose(img, (1, 2, 0)))

    def _get_target(self, index):
        return int(self.labels[index])

    @property
    def num_classes(self):
        return 10


# ---------------------------------------------------------------------------
#  Semi-supervised learning extensions (not used in the main training loop;
#  kept here for future semi-supervised experiments.)
# ---------------------------------------------------------------------------

class SemiSupervisedDataset(torch.utils.data.Dataset):
    """A dataset with auxiliary pseudo-labeled data."""

    def __init__(self, base_dataset='cifar10', take_amount=None,
                 take_amount_seed=13, aux_data_filename=None,
                 add_aux_labels=False, aux_take_amount=None,
                 train=False, validation=False, **kwargs):
        self.base_dataset = base_dataset
        self.load_base_dataset(train, **kwargs)

        if validation:
            self.dataset.data = self.dataset.data[1024:]
            self.dataset.targets = self.dataset.targets[1024:]

        self.train = train

        if self.train:
            if take_amount is not None:
                rng_state = np.random.get_state()
                np.random.seed(take_amount_seed)
                take_inds = np.random.choice(len(self.sup_indices), take_amount, replace=False)
                np.random.set_state(rng_state)
                self.targets = self.targets[take_inds]
                self.data = self.data[take_inds]

            self.sup_indices = list(range(len(self.targets)))
            self.unsup_indices = []

            if aux_data_filename is not None:
                self._load_aux_data(aux_data_filename, aux_take_amount,
                                    take_amount_seed, add_aux_labels)
        else:
            self.sup_indices = list(range(len(self.targets)))
            self.unsup_indices = []

    def _load_aux_data(self, aux_path, aux_take_amount, take_amount_seed, add_aux_labels):
        print('Loading auxiliary data from %s' % aux_path)
        if os.path.splitext(aux_path)[1] == '.pickle':
            import pickle
            with open(aux_path, 'rb') as f:
                aux = pickle.load(f)
            aux_data = aux['data']
            aux_targets = aux['extrapolated_targets']
        else:
            aux = np.load(aux_path)
            aux_data = aux['image']
            print(aux_data.shape)
            aux_targets = aux['label']

        orig_len = len(self.data)

        if aux_take_amount is not None:
            rng_state = np.random.get_state()
            np.random.seed(take_amount_seed)
            take_inds = np.random.choice(len(aux_data), aux_take_amount, replace=False)
            np.random.set_state(rng_state)
            aux_data = aux_data[take_inds]
            aux_targets = aux_targets[take_inds]

        self.data = np.concatenate((self.data, aux_data), axis=0)
        if not add_aux_labels:
            self.targets.extend([-1] * len(aux_data))
        else:
            self.targets.extend(aux_targets)
        self.unsup_indices.extend(range(orig_len, orig_len + len(aux_data)))

    def load_base_dataset(self, **kwargs):
        raise NotImplementedError()

    @property
    def data(self):
        return self.dataset.data

    @data.setter
    def data(self, value):
        self.dataset.data = value

    @property
    def targets(self):
        return self.dataset.targets

    @targets.setter
    def targets(self, value):
        self.dataset.targets = value

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        self.dataset.labels = self.targets
        return self.dataset[item] + (item,)


class SemiSupervisedSampler(torch.utils.data.Sampler):
    """Balanced sampling from labeled and unlabeled data."""

    def __init__(self, sup_inds, unsup_inds, batch_size, unsup_fraction=0.5, num_batches=None):
        if unsup_fraction is None or unsup_fraction < 0:
            self.sup_inds = sup_inds + unsup_inds
            unsup_fraction = 0.0
        else:
            self.sup_inds = sup_inds
            self.unsup_inds = unsup_inds

        self.batch_size = batch_size
        unsup_batch_size = int(batch_size * unsup_fraction)
        self.sup_batch_size = batch_size - unsup_batch_size

        if num_batches is not None:
            self.num_batches = num_batches
        else:
            self.num_batches = int(np.ceil(len(self.sup_inds) / self.sup_batch_size))
        super().__init__(None)

    def __iter__(self):
        batch_counter = 0
        while batch_counter < self.num_batches:
            sup_inds_shuffled = [self.sup_inds[i]
                                 for i in torch.randperm(len(self.sup_inds))]
            for sup_k in range(0, len(self.sup_inds), self.sup_batch_size):
                if batch_counter == self.num_batches:
                    break
                batch = sup_inds_shuffled[sup_k:(sup_k + self.sup_batch_size)]
                if self.sup_batch_size < self.batch_size:
                    batch.extend([self.unsup_inds[i]
                                  for i in torch.randint(high=len(self.unsup_inds),
                                                          size=(self.batch_size - len(batch),),
                                                          dtype=torch.int64)])
                np.random.shuffle(batch)
                yield batch
                batch_counter += 1

    def __len__(self):
        return self.num_batches


def get_semisup_dataloaders(train_dataset, test_dataset, val_dataset=None,
                            batch_size=256, batch_size_test=256,
                            num_workers=4, unsup_fraction=0.5):
    """Return dataloaders with custom sampling of pseudo-labeled data."""
    dataset_size = train_dataset.dataset_size
    train_batch_sampler = SemiSupervisedSampler(
        train_dataset.sup_indices, train_dataset.unsup_indices,
        batch_size, unsup_fraction,
        num_batches=int(np.ceil(dataset_size / batch_size)))

    kwargs = {'num_workers': num_workers, 'pin_memory': False}
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_sampler=train_batch_sampler, **kwargs)
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size_test, shuffle=False, **kwargs)

    if val_dataset:
        val_dataloader = torch.utils.data.DataLoader(
            val_dataset, batch_size=batch_size_test, shuffle=False, **kwargs)
        return train_dataloader, test_dataloader, val_dataloader
    return train_dataloader, test_dataloader


class SemiSupervisedCIFAR10(SemiSupervisedDataset):
    """Semi-supervised CIFAR-10 with auxiliary pseudo-labeled data."""

    def load_base_dataset(self, train=False, **kwargs):
        assert self.base_dataset == 'cifar10', \
            'Only semi-supervised cifar10 is supported.'
        self.dataset = datasets.CIFAR10(train=train, **kwargs)
        self.dataset_size = len(self.dataset)
