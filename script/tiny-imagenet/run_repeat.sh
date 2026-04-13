devices="0,1,2,3,4,5,6,7"

python train_repeat_seed.py tiny-imagenet-200-1 $devices &
python train_repeat_seed.py tiny-imagenet-200-2 $devices &
python train_repeat_seed.py tiny-imagenet-200-3 $devices &

wait
