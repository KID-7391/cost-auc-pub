import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
import gc
from joblib import dump,load
from tqdm.auto import tqdm
pd.set_option('display.max_columns', None)


# dummy class to store all the hyperparameters throughout the notebook
class Params: pass
params=Params()

# loading original train.csv
# !pip install datatable > /dev/null
import datatable as dt
train_dt = dt.fread('../archive/train.csv')
full_df = train_dt.to_pandas()

# converting float64 columns to float32
float64_cols=[col for col in full_df.columns if full_df[col].dtype=='float64']
full_df[float64_cols]=full_df[float64_cols].astype('float32')

# saving in feather format for future use
full_df.to_feather('../data/janestreet/train.feather')

train_df=pd.read_feather('../data/janestreet/train.feather')
train_df.info()

train_df['resp_sum']=(train_df.resp+train_df.resp_1+train_df.resp_2+train_df.resp_3)/4

targets=['resp','resp_1','resp_2','resp_3','resp_sum']
train_df['targ']=train_df['resp'] #storing the original `resp` away for Utility score calculation
train_df[targets]=train_df[targets]>0 #converting targets for binary classification

# original features
features = [col for col in train_df.columns if 'feature' in col]


train_df['part_of_day']=(train_df.feature_64>1).astype('float32')
train_df['min_ts']=train_df.groupby(['date','part_of_day'])['ts_id'].transform(min)
train_df['trades']=train_df.ts_id-train_df.min_ts

params.grad_64_lag=50
train_df['grad_64']=train_df.feature_64.diff(1)
train_df.loc[train_df.min_ts==train_df.ts_id,'grad_64']=0
train_df['lag_64']=train_df.grad_64.rolling(params.grad_64_lag).sum().fillna(0)
train_df['lag_64']=train_df['lag_64'].astype('float32')

train_df.drop(columns=['min_ts','grad_64'],axis=1,inplace=True)
features = features + ['part_of_day','trades','lag_64']


params.lag_features=['feature_0']
params.n_lags=20
params.lag=200
lag_cols=[]
for i in range(1,params.n_lags):
    col=f'lag_{i*params.lag}'
    lag_cols.append(col)
    train_df[col]=train_df[params.lag_features].rolling(i*params.lag).sum().fillna(0).astype('float32')

features = features + lag_cols

train_df=train_df[train_df.weight>0].reset_index(drop=True)


# grouping features based on NaN patterns
tmp=pd.DataFrame(train_df[features].isnull().sum())
tmp=tmp[tmp[0]>0].reset_index()
tmp.columns=['feat','cnt']
tmp=tmp.sort_values('cnt')
feat_groups=dict(tmp.groupby('cnt')['feat'].agg(lambda x:list(x)))
params.nan_cols=[v[0] for k,v in feat_groups.items() if k>2000]

nan_names=[f'nan_{i}' for i in range(len(params.nan_cols))]
train_df[nan_names]= train_df[params.nan_cols].isnull().astype('float32')

features = features + nan_names

means=train_df[features].mean().astype('float32')
stds=train_df[features].std().astype('float32')
train_df[features]=train_df[features].fillna(means)
train_df[features]=(train_df[features]-means)/stds


weights = train_df['weight'].values
date = train_df['date'].values
labels = train_df['resp_sum'].values
feats = train_df[features].values
resp = train_df['targ'].values

print(feats.shape)
print(labels.max(), labels.min(), labels.mean())

index_keep = np.where((weights > 0) & (date > 85))

feats = feats[index_keep]
weights = weights[index_keep]
resp = resp[index_keep]
labels = labels[index_keep]
date = date[index_keep]

index = np.arange(len(feats))
index = np.random.permutation(index)
n_test = n_val = int(0.2*len(feats))
index_train = index[n_test + n_val:]
index_val = index[n_test : n_test + n_val]
index_test = index[:n_test]
# index_train = np.where((date > 85) & (date < 300))
# index_val = np.where((date >= 300) & (date < 400))
# index_test = np.where((date >= 400) & (date < 500))

# print(len(index_train[0]), len(index_test[0]), len(index_val[0]))

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler((0,1))
cost = scaler.fit_transform((np.log(weights*np.abs(resp))).reshape(-1,1))
cost = np.concatenate([
    cost[np.where(labels > 0)],
    1 - cost[np.where(labels == 0)]
])
cost = np.random.permutation(cost)[:128]


w = weights*np.abs(resp)
index_keep = np.argsort(-w)
w = w[index_keep]

plt.hist(w, bins=10000)
plt.savefig('tmp.png')

for i in range(10):
    s = int(i / 10 * len(w))
    t = int((i+1) / 10 * len(w))
    print(i, w[s:t].mean())

for split, idx in zip(['train', 'val', 'test'], [index_train, index_val, index_test]):
    np.save(
        '../data/janestreet/' + split + '.npy', 
        {
            'feats': feats[idx],
            'weights': weights[idx],
            'resp': resp[idx],
            'labels': labels[idx],
            'date': date[idx],
            'cost': cost
        }
    )

print(index_train)
print(index_test)
print(index_val)
