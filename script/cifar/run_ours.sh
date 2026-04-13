devices="0,1,2,3"
python train_search.py configs/search/normal/ours_new_cifar-10.json $devices &
python train_search.py configs/search/exp/ours_new_cifar-10.json $devices &
python train_search.py configs/search/uniform/ours_new_cifar-10.json $devices &
wait

python train_search.py configs/search/normal/ours_new_cifar-100.json $devices &
python train_search.py configs/search/exp/ours_new_cifar-100.json $devices &
python train_search.py configs/search/uniform/ours_new_cifar-100.json $devices &
wait

# datasets=cifar-10-long-tail-1,cifar-10-long-tail-2,cifar-10-long-tail-3,cifar-100-long-tail-1,cifar-100-long-tail-2,cifar-100-long-tail-3
# python train_repeat_seed.py $datasets $devices
# wait

# python gather_results.py
