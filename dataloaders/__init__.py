from torch.utils.data import DataLoader
from .sampler import StratifiedSampler, MStratifiedSampler


_POSITIVE_PRIOR = {
	'cifar-10-long-tail-1': 0.144, 'cifar-10-long-tail-2': 0.241, 'cifar-10-long-tail-3': 0.086, 
	'cifar-100-long-tail-1': 0.127, 'cifar-100-long-tail-2': 0.058, 'cifar-100-long-tail-3': 0.077, 
	'tiny-imagenet-200-1': 0.03, 'tiny-imagenet-200-2': 0.02, 'tiny-imagenet-200-3': 0.06, 'jane-street': 0.504
}


def get_datasets(args):

    if args.dataset_name == "jane-street":
        from .market_dataset import MarketDataset as Dataset
    else:
        from .dataset import Dataset

    train_set = Dataset(args, 'train')
    val_set = Dataset(args, 'val')
    test_set = Dataset(args, 'test')

    return train_set, val_set, test_set

def get_data_loaders(train_set,
                     val_set,
                     test_set,
                     train_batch_size,
                     test_batch_size,
                     num_workers=4,
                     rpos = 1,
                     rneg = 4,
                     random_state = 1234):

    if rpos > 0 and rneg > 0:
        sampler = StratifiedSampler(train_set.get_labels(),
                                    train_batch_size,
                                    rpos = rpos,
                                    rneg = rneg,
                                    random_state=random_state)

        train_loader = DataLoader(train_set,
                                batch_size=sampler.real_batch_size,
                                #   shuffle=True,
                                sampler=sampler,
                                num_workers=num_workers)
    else:
        train_loader = DataLoader(train_set,
                                batch_size=train_batch_size,
                                shuffle=False,
                                num_workers=num_workers)

    val_loader = DataLoader(val_set,
                            batch_size=test_batch_size,
                            shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_set,
                             batch_size=test_batch_size,
                             shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, test_loader


def get_mdata_loaders(train_set,
                     val_set,
                     test_set,
                     train_batch_size,
                     test_batch_size,
                     num_workers=4,
                     rpos = 1,
                     rneg = 4,
                     random_state = 1234):
    sampler = MStratifiedSampler(train_set.get_labels(),
                                train_batch_size,
                                rpos = rpos,
                                rneg = rneg,
                                random_state=random_state)
                                
    train_loader = DataLoader(train_set,
                              batch_size=sampler.real_batch_size,
                            #   shuffle=True,
                              shuffle=False,
                              pin_memory=True, ##锁页内存
                              drop_last=True,
                              sampler=sampler,
                              num_workers=num_workers)
    val_loader = DataLoader(val_set,
                            batch_size=test_batch_size,
                            shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_set,
                             batch_size=test_batch_size,
                             shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, test_loader

__all__ = ['get_datasets', 'get_data_loaders', 'get_mdata_loaders', 'StratifiedSampler']
