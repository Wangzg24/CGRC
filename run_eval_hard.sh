LR=1e-5
ModelType=cgrc
N=5
K=1
Nest=5
Dataset=test_fewrel
#Dataset=test_nyt

python eval_hardneg_geometry_noedit.py \
  --load_ckpt ../FSRC/checkpoint/cgrc/5-1-1e-5.pth.tar \
  --encoder bert \
  --pretrain_ckpt pretrain \
  --model cgrc \
  --K 1 \
  --Q 1 \
  --batch_size 2 \
  --eval_ways 5,6,7,8,9 \
  --test_iter 1000 \
  --num_workers 0 \
  --test $Dataset \
  --cat_entity_rep


#  --load_ckpt ../FSRC/checkpoint/cgrc/5-1-1e-5.pth.tar \
#  --encoder bert \
#  --pretrain_ckpt pretrain \
#  --model cgrc \
#  --K 1 \
#  --Q 1 \
#  --batch_size 2 \
#  --eval_ways 5,6,7,8,9 \
#  --test_iter 1000 \
#  --num_workers 8 \
#  --cat_entity_rep


