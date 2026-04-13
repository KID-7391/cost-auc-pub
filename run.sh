devices="0,1,2,3,4,5,6,7"

datasets=cifar-10-long-tail-1,cifar-10-long-tail-2,cifar-10-long-tail-3,cifar-100-long-tail-1,cifar-100-long-tail-2,cifar-100-long-tail-3,tiny-imagenet-200-1,tiny-imagenet-200-2,tiny-imagenet-200-3
python train_repeat_seed.py $datasets $devices
wait

# python train_search.py configs/search/ours_new_tiny_imagenet.json $devices &
# wait

# datasets=tiny-imagenet-200-1,tiny-imagenet-200-2,tiny-imagenet-200-3
# python train_repeat_seed.py  $datasets $devices
# wait

# python gather_results.py
