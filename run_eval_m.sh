LR=1e-5
ModelType=cgrc
N=5
K=1
Dataset=test_fewrel
#Dataset=test_nyt

python eval_motivation.py \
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
  --cat_entity_rep \
  --nested \
  --test $Dataset \
  --no_independent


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


