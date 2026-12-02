CUDA_VISIBLE_DEVICES=0,1 bash scripts/locoop/train.sh data imagenet vit_b16_ep50 end 16 1 False 0.25 200 &&
CUDA_VISIBLE_DEVICES=0,1 bash scripts/locoop/train.sh data imagenet vit_b16_ep50 end 16 16 False 0.25 200 



