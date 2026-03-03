### Запуск обучения и настройка путей к данным

Этот `README.md` содержит только инструкции по **настройке путей к данным** и **запуску обучения**.

## 1) Подготовка окружения

Требуется установленный **conda** (Miniconda/Anaconda).

Если вы используете скрипт из этого репозитория:

```bash
bash setup_env.sh
```

## 2) Где указывать пути к обучающим данным

Пути к данным задаются **в YAML-конфиге** из папки `Options/` (параметр `--opt` при запуске).

Для обучения на парных изображениях (датасет `Dataset_PairedImage`) используются ключи:

- `datasets.train.dataroot_lq`: папка с входными (low-light) изображениями
- `datasets.train.dataroot_gt`: папка с целевыми (GT) изображениями
- `datasets.val.dataroot_lq` и `datasets.val.dataroot_gt`: папки для валидации/теста

Пример:

```yaml
datasets:
  train:
    type: Dataset_PairedImage
    dataroot_lq: data/LOLv1/Train/input
    dataroot_gt: data/LOLv1/Train/target

  val:
    type: Dataset_PairedImage
    dataroot_lq: data/LOLv1/Test/input
    dataroot_gt: data/LOLv1/Test/target
```

### Относительные и абсолютные пути

- Относительные пути считаются от корня репозитория (например `data/...`)
- Можно указывать абсолютные пути, например:

```yaml
dataroot_lq: /mnt/datasets/LOLv1/Train/input
dataroot_gt: /mnt/datasets/LOLv1/Train/target
```

### Важно

Для `Dataset_PairedImage` файлы должны быть **попарно совпадающими по имени**:

- `input/0001.png` ↔ `target/0001.png`

## 3) Запуск обучения

Обычный запуск (один процесс, без DDP):

```bash
conda run -n Retinexformer python basicsr/train.py --opt Options/RetinexFormer_LOL_v1.yml --launcher none
```

Где:
- `--opt`: путь к YAML-конфигу из `Options/`
- `--launcher none`: запуск без распределённого обучения

## 4) Запуск через Makefile

Обычное обучение:

```bash
make train OPT=Options/RetinexFormer_LOL_v1.yml ENV=Retinexformer
```

Smoke-test:

```bash
make smoke ENV=Retinexformer
```

DDP (пример на 2 GPU):

```bash
make train-ddp OPT=Options/RetinexFormer_NTIRE.yml ENV=torch2 GPUS=2
```