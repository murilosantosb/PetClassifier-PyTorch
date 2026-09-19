# PetClassifier-PyTorch

Classificador de imagens de gatos e cachorros usando uma rede neural convolucional (CNN) simples, construída do zero em PyTorch.

## Estrutura do projeto

```
PetClassifier-PyTorch/
├── data/
│   ├── raw/                  # dataset extraído (training_set/ e test_set/)
│   └── processed/            # checkpoint do modelo treinado (model.pt)
├── notebooks/                # espaço para exploração/experimentos
├── src/
│   ├── dataset.py            # carregamento e transformação das imagens
│   ├── model.py               # arquitetura da CNN
│   ├── train.py                # loop de treinamento
│   ├── evaluate.py            # avaliação no conjunto de teste
│   └── predict.py             # predição para uma única imagem
├── cat-and-dog.zip            # dataset original (Kaggle "Cat and Dog")
└── requirements.txt
```

## Dataset

O projeto usa o dataset [Cat and Dog](https://www.kaggle.com/datasets/tongpython/cat-and-dog) do Kaggle, já extraído em `data/raw/`:

```
data/raw/
├── training_set/training_set/
│   ├── cats/
│   └── dogs/
└── test_set/test_set/
    ├── cats/
    └── dogs/
```

- `training_set/` é dividido automaticamente em **treino (85%)** e **validação (15%)**.
- `test_set/` é usado apenas na avaliação final, sem nunca entrar no treinamento.

Se precisar recriar `data/raw/`, extraia `cat-and-dog.zip` na raiz do projeto.

## Instalação

Requer Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux/macOS

pip install -r requirements.txt
```

## Uso

Todos os comandos devem ser executados a partir da raiz do projeto.

### Treinar o modelo

```bash
python src/train.py --epochs 10 --lr 0.001 --batch-size 32
```

O checkpoint com a melhor acurácia de validação é salvo em `data/processed/model.pt`.

### Avaliar no conjunto de teste

```bash
python src/evaluate.py --checkpoint data/processed/model.pt
```

### Classificar uma imagem

```bash
python src/predict.py caminho/para/imagem.jpg --checkpoint data/processed/model.pt
```

## Modelo

CNN simples com 4 blocos convolucionais (Conv2d + ReLU + MaxPool) seguidos de duas camadas totalmente conectadas com dropout. Entrada: imagens RGB 224×224, normalizadas com as estatísticas do ImageNet. Saída: 2 classes (`cats`, `dogs`).

## Resultados

Checkpoint de exemplo treinado por 3 épocas (`data/processed/model.pt`):

| Métrica | Valor |
|---|---|
| Acurácia de validação | 73.5% |
| Acurácia de teste | 74.1% (1498/2023) |

Mais épocas de treinamento tendem a melhorar esse resultado — o padrão do CLI é `--epochs 10`.

## Observações

- Treinamento em CPU é lento (~7 minutos por época neste dataset). Use GPU (CUDA) se disponível — o código já seleciona automaticamente `cuda` quando presente.
- `data/raw/`, `data/processed/` e `cat-and-dog.zip` estão no `.gitignore` por serem arquivos grandes de dados/artefatos, não código-fonte.
