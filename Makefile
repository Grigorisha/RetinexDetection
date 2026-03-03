.PHONY: help train train-ddp smoke

# Default settings (override from CLI, e.g. `make train ENV=Retinexformer OPT=Options/RetinexFormer_LOL_v1.yml`)
ENV ?= Retinexformer
OPT ?= Options/RetinexFormer_LOL_v1.yml
LAUNCHER ?= none

# DDP settings
GPUS ?= 2
PORT ?= 29500

help:
	@echo "Targets:"
	@echo "  make train      OPT=... ENV=... LAUNCHER=none|pytorch|slurm"
	@echo "  make train-ddp  OPT=... ENV=... GPUS=... PORT=..."
	@echo "  make smoke      ENV=..."
	@echo ""
	@echo "Examples:"
	@echo "  make train OPT=Options/RetinexFormer_LOL_v1.yml ENV=Retinexformer"
	@echo "  make train-ddp OPT=Options/RetinexFormer_NTIRE.yml ENV=torch2 GPUS=2"

train:
	conda run -n "$(ENV)" python basicsr/train.py --opt "$(OPT)" --launcher "$(LAUNCHER)"

train-ddp:
	conda run -n "$(ENV)" python -m torch.distributed.run --nproc_per_node="$(GPUS)" --master_port="$(PORT)" basicsr/train.py --opt "$(OPT)" --launcher pytorch

smoke:
	conda run -n "$(ENV)" python basicsr/train.py --opt Options/smoke_train_LOLv1.yml --launcher none
