devices="0,1,2,3"

# python train_search.py configs/search/uniform/ours_new_tiny_imagenet.json $devices &
# python train_search.py configs/search/normal/ours_new_tiny_imagenet.json $devices &
# python train_search.py configs/search/exp/ours_new_tiny_imagenet.json $devices &
wait

datasets=tiny-imagenet-200-1 #,tiny-imagenet-200-2,tiny-imagenet-200-3
python train_repeat_seed.py $datasets $devices
wait

# python gather_results.py
