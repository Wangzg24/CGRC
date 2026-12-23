LR=1e-5
ModelType=cgrc
N=5
K=1
Nest=5
Dataset=test_fewrel
#Dataset=test_nyt

python test_demo.py \
    --trainN $Nest --N $Nest --K 1 --Q 1 --dot \
    --model $ModelType --encoder bert --hidden_size 768 --val_step 2000 --test $Dataset \
    --batch_size 2 --only_test \
    --load_ckpt checkpoint/cgrc/$N-$K-$LR.pth.tar \
    --pretrain_ckpt pretrain \
    --cat_entity_rep \
    --test_iter 1000 \
    --backend_model bert