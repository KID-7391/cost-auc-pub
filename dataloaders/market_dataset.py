import torch
import datatable
import numpy as np
import os.path as osp
from matplotlib import pyplot as plt
from sklearn.preprocessing import MinMaxScaler


if __name__ == '__main__':
    from scipy.stats.stats import pearsonr

    train_data_datatable = datatable.fread('../archive/train.csv')
    data = train_data_datatable.to_pandas()
    feat_format = ['feature_{}'.format(c) for c in range(130)]
    feats = []

    for i in range(130):
        feat_i = data['feature_%d'%i]
        feats.append(feat_i.fillna(feat_i.mean()).to_numpy())

    feats = np.stack(feats, axis=1)
    feats_mean = feats.mean(0, keepdims=True)
    feats_std = feats.std(0, keepdims=True)
    feats = (feats - feats_mean) / feats_std

    weights = data['weight'].to_numpy()

    resp = data['resp'].to_numpy()
    resp_1 = data['resp_1'].to_numpy()
    resp_2 = data['resp_2'].to_numpy()
    resp_3 = data['resp_3'].to_numpy()
    resp_4 = data['resp_4'].to_numpy()
    date = data['date'].to_numpy()

    labels = ((resp + resp_1 + resp_2 + resp_3) > 0).astype(np.int32)

    print('total:', labels.shape)
    print('weight mean:', weights.mean())

    # labels_pos = ((resp > 0) & (resp_1 > 0) & (resp_2 > 0) & (resp_3 > 0) & (resp_4 > 0)).astype(np.int32)
    # labels_neg = ((resp < 0) & (resp_1 < 0) & (resp_2 < 0) & (resp_3 < 0) & (resp_4 < 0)).astype(np.int32)
    # labels_pos = (resp > 0).astype(np.int32)
    # labels_neg = (resp < 0).astype(np.int32)
    # labels = labels_pos - labels_neg

    # r, p_value = [], []
    # for i in range(feats.shape[1]):
    #     _r, _p_value = pearsonr(feats[:, i], labels)
    #     r.append(_r)
    #     p_value.append(_p_value)
    # r = np.array(r)
    # p_value = np.array(p_value)
    # idx = np.argsort(p_value)

    # cnt_feats = 0
    # feats_clean = []
    # for i in idx:
    #     if p_value[i] < 0.5:
    #         feats_clean.append(feats[:, i])
    #         cnt_feats += 1
    #     print(i, r[i], p_value[i])
    # print(cnt_feats)
    # feats = np.stack(feats_clean, 1)

    # print(labels_pos.mean(), labels_neg.mean())

    # index_keep = np.where((weights > 0) & (date > 85))
    index_keep = np.where((weights > 0) & (date > 85))

    feats = feats[index_keep]
    weights = weights[index_keep]
    resp = resp[index_keep]
    labels = labels[index_keep]
    date = date[index_keep]

    print(len(feats), labels.max(), labels.min())

    index = np.arange(len(feats))
    index = np.random.permutation(index)
    n_val = int(0.2*len(feats))
    n_test = int(0.2*len(feats))
    index_train = index[n_test + n_val:]
    index_val = index[n_test : n_test + n_val]
    index_test = index[:n_test]

    # index_train = np.where((date > 85) & (date < 300))
    # index_val = np.where((date >= 300) & (date < 400))
    # index_test = np.where((date >= 400) & (date < 500))

    # print('\n')
    # print(index_train)
    # print(index_val)
    # print(index_test)
    # print('\n')

    # print(n_test, n_val, len(index) - n_test - n_val)


    scaler = MinMaxScaler((0,1))
    cost = scaler.fit_transform((np.log(weights*np.abs(resp))).reshape(-1,1))
 
    plt.hist(1 - cost[np.where(labels == 0)], bins=1000)
    plt.hist(cost[np.where(labels == 1)], bins=1000)
    plt.savefig('tmp.png')
    

    cost = np.concatenate([
        cost[np.where(labels > 0)],
        1 - cost[np.where(labels == 0)]
    ])
    cost = np.random.permutation(cost)[:128]

    print(weights.mean())


    # for split, idx in zip(['train', 'val', 'test'], [index_train, index_val, index_test]):
    #     np.save(
    #         '../data/janestreet/' + split + '.npy', 
    #         {
    #             'feats': feats[idx],
    #             'weights': weights[idx],
    #             'resp': resp[idx],
    #             'labels': labels[idx],
    #             'date': date[idx],
    #             'cost': cost
    #         }
    #     )

else:
    
    from .base_dataset import BaseDataset


    class MarketDataset(BaseDataset):
        def __init__(self, args, split="train", **kwargs):
            super().__init__(args)
            self.split = split
            data_dict = np.load(osp.join(args.data_dir, split + ".npy"), allow_pickle=True).item()
            self.feats = torch.tensor(data_dict["feats"]).float()
            self.weights = torch.tensor(data_dict["weights"]).float()
            self.resp = torch.tensor(data_dict["resp"]).float()
            self.labels = torch.tensor(data_dict["labels"]).float().view(-1, 1)
            self.date = torch.tensor(data_dict["date"].astype(np.int32)).long()
            self.cost = data_dict["cost"]

        def get_cost(self):
            return self.cost

        def __len__(self):
            return len(self.feats)

        def __getitem__(self, idx):
            return self.feats[idx], self.weights[idx], self.resp[idx], self.date[idx], self.labels[idx], idx

        def __str__(self):
            return self.args.data_dir + '  split=' + str(self.split)

        def get_labels(self):
            return list(self.labels.numpy())
