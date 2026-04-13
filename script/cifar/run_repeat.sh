devices="0,1,2,3,4,5,6,7"

datasets=cifar-10-long-tail-1,cifar-10-long-tail-2,cifar-10-long-tail-3
python train_repeat_seed.py $datasets $devices &

datasets=cifar-100-long-tail-1,cifar-100-long-tail-2,cifar-100-long-tail-3
python train_repeat_seed.py $datasets $devices &

wait
