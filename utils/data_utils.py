#data_utils.py

import logging

import torch

from torchvision import transforms, datasets
from torch.utils.data import DataLoader, RandomSampler, DistributedSampler, SequentialSampler

from torch.utils.data import ConcatDataset


logger = logging.getLogger(__name__)


class LabelOffsetDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, offset):
        self.dataset = dataset
        self.offset = offset
    
    def __getitem__(self, index):
        img, label = self.dataset[index]
        return img, label + self.offset
    
    def __len__(self):
        return len(self.dataset)


def get_loader(args):
    if args.local_rank not in [-1, 0]:
        torch.distributed.barrier()

    transform_train = transforms.Compose([
        transforms.RandomResizedCrop((args.img_size, args.img_size), scale=(0.05, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    transform_test = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    
    

    if args.dataset == "cifar10":
        trainset = datasets.CIFAR10(root="./data",
                                    train=True,
                                    download=True,
                                    transform=transform_train)
        testset = datasets.CIFAR10(root="./data",
                                   train=False,
                                   download=True,
                                   transform=transform_test) if args.local_rank in [-1, 0] else None
    elif args.dataset == "cifar100":
        trainset = datasets.CIFAR100(root="./data",
                                     train=True,
                                     download=True,
                                     transform=transform_train)
        testset = datasets.CIFAR100(root="./data",
                                    train=False,
                                    download=True,
                                    transform=transform_test) if args.local_rank in [-1, 0] else None  
        
        
#----------------------------------------------------------------------------------> (1)
    elif args.dataset == "hymenoptera":
        trainset = datasets.ImageFolder(root="./hymenoptera_data/train",
                                     transform=transform_train)
        testset = datasets.ImageFolder(root="./hymenoptera_data/val",
                                    transform=transform_test) if args.local_rank in [-1, 0] else None 
                                    
#----------------------------------------------------------------------------------

#----------------------------------------------------------------------------------> (2.1)
    elif args.dataset == "combined":
            # CIFAR-10: labels 0-9 
            cifar_train = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform_train)
            cifar_test = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform_test)
            
            # Hymenoptera: labels 0,1 → 10,11 (add offset=10)
            hymen_train_raw = datasets.ImageFolder(root="./hymenoptera_data/train", transform=transform_train)
            hymen_test_raw = datasets.ImageFolder(root="./hymenoptera_data/val", transform=transform_test)
            
            hymen_train = LabelOffsetDataset(hymen_train_raw, offset=10)
            hymen_test = LabelOffsetDataset(hymen_test_raw, offset=10)
            
            # 合并
            trainset = ConcatDataset([cifar_train, hymen_train])
            testset = ConcatDataset([cifar_test, hymen_test]) if args.local_rank in [-1, 0] else None

#----------------------------------------------------------------------------------

        
    train_sampler = RandomSampler(trainset) if args.local_rank == -1 else DistributedSampler(trainset)
    test_sampler = SequentialSampler(testset)
    train_loader = DataLoader(trainset,
                              sampler=train_sampler,
                              batch_size=args.train_batch_size,
                              num_workers=0,
                              pin_memory=True)
    test_loader = DataLoader(testset,
                             sampler=test_sampler,
                             batch_size=args.eval_batch_size,
                             num_workers=0,
                             pin_memory=True) if testset is not None else None

    return train_loader, test_loader
