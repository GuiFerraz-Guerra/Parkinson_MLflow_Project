# Deteccao de Parkinson com Deep MLP e MLflow

Este projeto implementa um sistema de classificacao binaria para deteccao de Parkinson usando PyTorch, Deep MLP e o dataset Parkinson's da UCI.

O objetivo e comparar diferentes profundidades de rede neural, isto e, diferentes quantidades de camadas ocultas. Todos os parametros, metricas, modelos, previsoes e graficos sao registrados com MLflow.

## Dataset

Dataset utilizado: Parkinson's Disease Detection Dataset, UCI Machine Learning Repository.

- `status = 0`: pessoa saudavel
- `status = 1`: pessoa com Parkinson
- A coluna `name` identifica a gravacao e o paciente
- As demais colunas sao medidas extraidas de sinais de voz

O script baixa automaticamente o arquivo `parkinsons.data` da UCI na primeira execucao.

## Criar ambiente virtual

No terminal da sua IDE ou PowerShell:

```powershell
cd "Seu_Projeto"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Se o PowerShell bloquear a ativacao:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Instalar dependencias

Para instalacao simples:

```powershell
pip install -r requirements.txt
```

Para usar GPU NVIDIA com CUDA, use:

```powershell
pip install -r requirements-gpu-cu128.txt
```

Teste se a GPU foi reconhecida:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Rodar os experimentos

```powershell
python train_experiments.py
```

Por padrao, o script executa cinco arquiteturas em tres seeds diferentes: `42`, `123` e `2026`. Isso gera 15 execucoes no MLflow e deixa a comparacao mais robusta, pois o dataset e pequeno.

Para fazer apenas um teste rapido do pipeline:

```powershell
python train_experiments.py --quick
```

Arquiteturas testadas:

| Experimento | Camadas ocultas |
|---|---|
| `depth_1` | `[32]` |
| `depth_2` | `[64, 32]` |
| `depth_3` | `[128, 64, 32]` |
| `depth_4` | `[128, 64, 32, 16]` |
| `depth_5` | `[256, 128, 64, 32, 16]` |

## Abrir o MLflow

Depois de rodar os experimentos:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Acesse no navegador:

```text
http://127.0.0.1:5000
```

No MLflow, abra o experimento `parkinsons_deep_mlp_depth_experiments` para comparar as execucoes.

## O que e registrado no MLflow

Cada experimento registra:

- Numero de camadas ocultas
- Tamanho de cada camada
- Dropout
- Taxa de aprendizado
- Weight decay
- Batch size
- Numero maximo de epocas
- Melhor epoca
- Threshold escolhido pela validacao
- Loss de validacao
- Loss de teste
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision
- Matriz de confusao
- Previsoes do teste
- Bundle do modelo PyTorch treinado

O script tambem gera:

- `results/experiment_runs.csv`: resultados detalhados de cada execucao.
- `results/experiment_summary_by_depth.csv`: media e desvio padrao por profundidade.
- `results/depth_comparison_f1.png`: grafico comparando o F1-score medio.

## Observacao metodologica

O dataset possui varias gravacoes por pessoa. Para evitar vazamento de dados, o split foi feito por paciente usando `GroupShuffleSplit`. Assim, gravacoes da mesma pessoa nao ficam ao mesmo tempo em treino, validacao e teste.

Como o dataset tem apenas 195 registros, os resultados podem variar bastante dependendo da divisao dos pacientes. Por isso, o projeto roda cada profundidade em mais de uma seed e compara a media dos resultados.

Este projeto tem finalidade academica e nao deve ser usado como sistema real de diagnostico medico.
