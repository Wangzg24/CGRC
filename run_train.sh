LR=1e-5
ModelType=cgrc
N=5
K=1

python train_demo.py \
    --trainN $N --N $N --K $K --Q 1 --dot \
    --model $ModelType --encoder bert --hidden_size 768 --val_step 2000 --lr 1e-5 \
    --pretrain_ckpt pretrain \
    --batch_size 2 --save_ckpt checkpoint/cgrc/$N-$K-$LR.pth.tar \
    --cat_entity_rep \
    --stag 1 \
    --backend_model bert