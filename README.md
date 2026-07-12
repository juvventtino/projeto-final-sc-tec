# 🛒 Pipeline Preditivo — E-commerce Churn

> Projeto Avaliativo — Machine Learning e Visão Computacional [T1]  
> Curso: SC-TEC | Semana 14 — Módulo 1

---

## 📌 Problema de Negócio

Um aplicativo de e-commerce enfrenta perda silenciosa de clientes: usuários que param de comprar sem qualquer sinal visível. O objetivo deste projeto é construir um **modelo preditivo de Machine Learning** capaz de identificar, com antecedência, quais clientes estão prestes a abandonar a plataforma (`Churn = 1`), permitindo que a empresa aja preventivamente — oferecendo cupons de desconto ou ações de retenção antes que o abandono ocorra.

**Variável alvo:** `Churn` — 1 (cliente abandonou) / 0 (cliente ativo)

---

## 📂 Estrutura do Repositório

```
projeto-final-sc-tec/
├── data/
│   └── ecommerce_churn.csv          # Base de dados (E-commerce Churn)
├── notebooks/
│   └── pipeline_preditivo.ipynb     # Notebook principal com todo o pipeline
├── INSTRUCOES_PROJETO.md            # Enunciado do projeto (formato Markdown)
├── requirements.txt                 # Dependências Python
└── README.md                        # Este arquivo
```

---

## 🧰 Tecnologias Utilizadas

- **Python 3.11**
- `pandas` — manipulação de dados
- `numpy` — operações numéricas
- `matplotlib` / `seaborn` — visualizações
- `scikit-learn` — modelos e métricas (KNN, Árvore de Decisão, StandardScaler, LabelEncoder)
- `imbalanced-learn` — balanceamento com SMOTE

---

## ▶️ Como Executar

```bash
# 1. Clone o repositório
git clone <url-do-repositorio>
cd projeto-final-sc-tec

# 2. Instale as dependências
pip install -r requirements.txt

# 3. Abra o JupyterLab
jupyter lab

# 4. Acesse o notebook em notebooks/pipeline_preditivo.ipynb
# Execute todas as células com: Kernel → Restart & Run All
```

> ⚠️ Certifique-se de que o arquivo `data/ecommerce_churn.csv` está presente antes de executar.

---

## 📊 Dicionário de Dados

| Coluna | Tipo | Descrição |
|--------|------|-----------|
| `CustomerID` | int | Identificador único do cliente |
| `Churn` | int | **Variável alvo** — 1: churnou / 0: ativo |
| `Tenure` | float | Tempo de permanência na plataforma (meses) |
| `PreferredLoginDevice` | str | Dispositivo preferido de acesso |
| `CityTier` | int | Tier da cidade do cliente (1, 2 ou 3) |
| `WarehouseToHome` | float | Distância do armazém até a casa do cliente |
| `PreferredPaymentMode` | str | Forma de pagamento preferida |
| `Gender` | str | Gênero do cliente |
| `HourSpendOnApp` | float | Horas gastas no aplicativo por mês |
| `NumberOfDeviceRegistered` | int | Dispositivos cadastrados na conta |
| `PreferedOrderCat` | str | Categoria de produto preferida |
| `SatisfactionScore` | int | Nota de satisfação (1 a 5) |
| `MaritalStatus` | str | Estado civil |
| `NumberOfAddress` | int | Endereços cadastrados |
| `Complain` | int | Registrou reclamação no último mês (0/1) |
| `OrderAmountHikeFromlastYear` | float | % de aumento no valor de pedidos vs ano anterior |
| `CouponUsed` | float | Cupons utilizados no último mês |
| `OrderCount` | float | Número de pedidos no último mês |
| `DaySinceLastOrder` | float | Dias desde o último pedido |
| `CashbackAmount` | float | Valor de cashback recebido no último mês |
| **`cashback_por_pedido`** | float | ⭐ **Coluna criada** — `CashbackAmount / OrderCount` |

---

## 🔍 Principais Insights da EDA

- **Base:** 5.630 clientes × 20 variáveis
- **Desbalanceamento:** 83,2% ativos × 16,8% churn — exigiu uso de **SMOTE**
- **Nulos:** 7 colunas com valores ausentes → imputação por **mediana** (distribuições assimétricas)
- **Outliers:** mantidos — contexto de negócio indica que valores extremos são informativos para o churn

---

## 🤖 Resultados dos Modelos

### Diagnóstico de Overfitting

| Modelo | Configuração | Treino | Teste |
|--------|-------------|--------|-------|
| Árvore de Decisão | max_depth=3 | 77,4% | 81,1% |
| Árvore de Decisão | max_depth=5 | 79,2% | **85,5%** |
| Árvore de Decisão | max_depth=7 | 86,1% | 84,2% |
| Árvore de Decisão | max_depth=None | **100%** | 91,8% ⚠️ |
| KNN | K=3 | 97,2% | **82,1%** |
| KNN | K=5 | 92,8% | 78,7% |
| KNN | K=7 | 90,1% | 75,6% |
| KNN | K=9 | 88,2% | 73,4% |

> ⚠️ `max_depth=None` atingiu 100% no treino — overfitting claro (modelo memorizou os dados).

### Avaliação Final (melhores configurações)

| Modelo | Precision (Churn) | Recall (Churn) | F1 (Churn) | Acurácia |
|--------|-------------------|----------------|------------|----------|
| Árvore (depth=5) | 57% | 58% | 57% | 86% |
| **KNN (K=3)** | **48%** | **89%** | **63%** | **82%** |

---

## 🏆 Veredito Final

**Modelo recomendado para produção: KNN com K=3**

Embora a Árvore de Decisão tenha maior acurácia geral (86% vs 82%), o **KNN captura 89% dos churners reais** (Recall alto) contra apenas 58% da Árvore. No contexto de retenção de clientes, **Falsos Negativos** (clientes perdidos sem tentativa de retenção) são muito mais custosos do que **Falsos Positivos** (cupons dados a quem não precisava):

| | KNN (K=3) | Árvore (depth=5) |
|---|---|---|
| Clientes perdidos sem retenção (FN) | ~21 | ~80 |
| Cupons desnecessários (FP) | ~178 | ~84 |
| **Custo estimado** (cupom=R$20, LTV=R$500) | **R$14.060** | **R$41.680** |

O KNN representa um **custo financeiro 3× menor** para o negócio, sendo a escolha mais estratégica para o cenário de e-commerce churn.

---

## 📋 Estrutura do Pipeline

```
1. EDA           → Análise exploratória, estatísticas e 3 gráficos
2. Data Prep     → Remoção de duplicatas, imputação por mediana, outliers
3. Feature Eng.  → Criação da coluna cashback_por_pedido
4. Preparação    → Encoding, split estratificado, SMOTE (só treino), StandardScaler (só KNN)
5. Modelagem     → KNN (4 valores de K) + Árvore (4 profundidades), diagnóstico de overfitting
6. Avaliação     → Classification Report, Matrizes de Confusão e veredito de negócio
```
