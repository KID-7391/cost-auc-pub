devices="0,1,2,3,4,5,6,7"
# python train_search.py configs/search/janestreet/competitors.json $devices
# wait

python train_search.py configs/search/janestreet/ours_old_Gau.json $devices
wait

python train_search.py configs/search/janestreet/ours_old_Log.json $devices
wait

python train_search.py configs/search/janestreet/ours_new.json $devices
wait

python train_repeat_seed.py jane-street $devices
# wait
