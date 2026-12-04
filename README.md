# Ajuste de hiperparâmetros em dados tabulares: uma reanálise do BeyondArena

Pacote de reprodutibilidade do projeto final de **MCEQ 12576 – Métodos de Computação Experimental e
Quantitativa** (PUC-Campinas, Engenharia de Software, 2º semestre de 2026).

**Equipe:** João Victor Rokemback Tapparo · Thiago Ryuji Ogawa

**Vídeo (YouTube, não listado):** https://youtu.be/_ZwOt2NMKFU

| Entregável | Arquivo |
|---|---|
| Artigo (template ACM, 4 páginas) | [`documentos/artigo_beyondarena.pdf`](documentos/artigo_beyondarena.pdf) |
| Protocolo de 1 página (25/11/2026) | [`documentos/protocolo.pdf`](documentos/protocolo.pdf) |
| Vídeo (≤ 10 min) | https://youtu.be/_ZwOt2NMKFU |
| Análise completa, executada | [`analise.ipynb`](analise.ipynb) |

[![Páginas do artigo](documentos/imagens/artigo_paginas.png)](documentos/artigo_beyondarena.pdf)

> **Troca de base (25/11/2026).** Por sugestão do professor, a base anterior (Cortical Labs, n = 26 chips)
> foi trocada por uma base maior. A análise anterior está preservada em [`arquivo/cortical-labs/`](arquivo/cortical-labs/).

## Pergunta de pesquisa

Ajustar os hiperparâmetros (*tuned*) reduz o erro de teste em relação à configuração padrão (*default*) dos
mesmos algoritmos, nos mesmos datasets?

- **VD:** ganho relativo = 100 × (1 − erro_tuned / erro_default), em %, por modelo e dataset. **Δ** = média
  dos 8 modelos em cada dataset.
- **H0:** μΔ ≤ 0  **H1:** μΔ > 0 (unilateral)  **α = 0,05**
- **Tipo de estudo:** reanálise de um **experimento publicado** (benchmark controlado pelos autores). O
  plano foi fixado depois de inspecionar a estrutura da base e antes de calcular qualquer ganho
  default × tuned.
- **Desenho:** pareado (bloco = dataset); unidade de análise = dataset (n = 142)
- **Teste principal:** Wilcoxon pareado unilateral. **Alternativo:** t pareado unilateral.
  **Efeito:** r bisserial e d_z. **IC95%** do ganho médio (t de Student; bootstrap BCa como checagem).
- **Poder:** com n = 142, o t pareado detecta d_z ≥ 0,21 com 80% de poder (n = 26 detectaria só d_z ≥ 0,50).

## Dados

| Item | Valor |
|---|---|
| Base | **BeyondArena** (resultados por split dos modelos com ajuste de hiperparâmetros) |
| Artigos | PURUCKER, L. et al. *Beyond IID: How General Are Tabular Foundation Models, Really?* NeurIPS 2026 (Datasets and Benchmarks), arXiv:2606.30410. ERICKSON, N. et al. *TabArena: A Living Benchmark for Machine Learning on Tabular Data.* NeurIPS 2025 (Datasets and Benchmarks), arXiv:2506.16791 |
| Resultados | `https://data.tabarena.ai/cache/artifacts/beyond_iid_benchmark_2026/methods/<modelo>/results/hpo_results.parquet` (8 arquivos) |
| Metadados | `BeyondArena_tasks_metadata.csv` do repositório [autogluon/tabarena](https://github.com/autogluon/tabarena), commit `c2661e3` |
| Dados de entrada | Tabelas e divisões de treino e teste dos 142 datasets, disponíveis na coleção [TabArena/BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena) |
| Licença | Código: Apache 2.0. Os resultados não têm licença declarada; por isso o repositório **não redistribui** os parquets, só o script que os baixa |
| Acesso | 25/11/2026 |
| Integridade | MD5 de cada parquet igual ao publicado pelos autores (`results_checksums.json`, mesmo commit) |
| Tamanho | 89 328 linhas (142 datasets × 1 a 60 splits × 8 modelos × 3 variantes) |

A seção 1 do notebook liga os resultados às versões correspondentes dos datasets no Hugging Face.
A comparação de hiperparâmetros usa os erros de teste e os tempos publicados pela TabArena.

**Instrumentação original:** cada modelo foi treinado em cada split em três variantes: `default`, `tuned`
(busca aleatória com até 200 configurações, escolhida pelo erro de validação) e `tuned + ensemble`. O erro
é medido no conjunto de teste: 1 − AUC (binário), log loss (multiclasse) ou RMSE (regressão).

**Modelos:** CatBoost, LightGBM, XGBoost, RandomForest, ExtraTrees, regressão linear, RealMLP e TabM, que
são os 8 com as três variantes nos 142 datasets.

**Limpeza** (feita pelo notebook; os dados brutos nunca são editados à mão): usar só `default` e `tuned`;
excluir imputados (havia 0); exigir os 8 modelos com default e tuned nos mesmos splits (142 de 142
datasets). Nenhum dataset foi excluído. Os splits de cada dataset são agregados pela média.

## Estrutura

```
.
├── README.md
├── requirements.txt
├── analise.ipynb                  # análise completa, executada, com explicações
├── scripts/
│   ├── baixar_dados.py            # baixa os dados brutos e confere o MD5
│   └── gerar_notebook.py          # gera o analise.ipynb (fonte do notebook)
├── dados/
│   ├── brutos/                    # baixados pelo script (parquets fora do git)
│   └── limpos/                    # gerados pelo notebook
│       ├── por_dataset_modelo.csv # 1 136 linhas: erro default/tuned/ensemble, tempo, ganho
│       └── por_dataset.csv        # 142 linhas: Δ e metadados (tipo de divisão, instâncias...)
├── figuras/                       # geradas pelo notebook
│   ├── figura1.png                # boxplot do ganho: todos e por tipo de problema
│   ├── exploratoria_dispersao.png # erro default × tuned e histograma de Δ
│   ├── exploratoria_por_modelo.png
│   ├── exploratoria_por_tipo.png  # boxplot por modelo, um painel por tipo de problema
│   ├── pos_teste_por_tipo.png     # matrizes do pós-teste (28 pares) em cada tipo de problema
│   └── exploratoria_friedman.png  # boxplot dos 8 algoritmos + matriz do pós-teste (Holm)
├── documentos/                    # artigo e protocolo em PDF
│   └── imagens/                   # prints do artigo e do vídeo usados neste README
└── arquivo/cortical-labs/         # análise anterior (base trocada)
```

## Como reexecutar

Requer Python 3.12.

```bash
git clone https://github.com/joaotapparo/mceq-beyondarena.git
cd mceq-beyondarena

# opção A: uv
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt

# opção B: venv + pip
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# baixar os dados brutos (≈ 5 MB; o notebook também faz isso se faltarem)
.venv/bin/python scripts/baixar_dados.py

# executar o notebook do início ao fim (regenera dados/limpos e figuras/)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace analise.ipynb
```

A execução é determinística (semente 2026 no bootstrap e nas figuras). A última seção traz **46 checagens
internas** (integridade dos dados, fórmulas manuais iguais às do SciPy/statsmodels, Holm à mão igual ao
gabarito da aula 08). Se alguma falhar, o notebook para com erro.

Para editar texto ou código do notebook, altere `scripts/gerar_notebook.py` e rode:

```bash
.venv/bin/python scripts/gerar_notebook.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace analise.ipynb
```

## Resultados (n = 142 datasets)

| Métrica | Valor |
|---|---|
| Δ médio [IC95%] | 4,11% [3,30; 4,91] |
| Δ mediano (Q1; Q3) | 2,73% (1,36; 4,87) |
| Datasets com Δ > 0 | 136/142 |
| Wilcoxon pareado unilateral (principal) | W = 10 023; p < 0,001 |
| t pareado unilateral (alternativo) | t(141) = 10,06; p < 0,001 |
| Tamanho de efeito | r bisserial = 0,97; d_z = 0,84 |

![Figura 1: boxplot do ganho do ajuste, todos os datasets e por tipo de problema](figuras/figura1.png)

*Figura 1 do artigo. A caixa "todos" responde à hipótese do protocolo; as caixas por tipo são exploratórias.
Linha: mediana; losango: média; bigodes: 1,5 IQR; círculos: outliers; tracejado vermelho: ganho zero.*

**Como ler o ganho:** ganho = 100 × (1 − erro_tuned / erro_default), comparando o **mesmo modelo no mesmo
dataset** com e sem ajuste. Positivo = o ajuste reduziu o erro; negativo = aumentou. Δ = média dos 8 modelos
no dataset. Exemplo: em *credit_approval*, 4 modelos melhoram e 4 pioram, e Δ = +0,91%.

**Decisão:** rejeita-se H0 a α = 0,05. Nesta base, o ajuste de hiperparâmetros reduziu o erro de teste de
forma **consistente** (96% dos datasets), mas **modesta** (mediana de 2,7%), a um custo de 20 a 40 vezes o
tempo de treino da configuração padrão.

**Comparativo de método** (não é hipótese nova): no erro bruto, as análises que ignoram o bloco não
rejeitam H0, e o t pareado e a ANOVA em blocos também não, porque as métricas têm escalas muito diferentes
entre datasets. Só o Wilcoxon (postos) rejeita. Parear é necessário, mas não suficiente: a VD precisa ser
sem unidade.

**Análises exploratórias** (fora do protocolo; p-valores descritivos):
- **Robustez:** a conclusão se mantém com mediana dos modelos, com `tuned + ensemble`, só com datasets de
  3+ splits, só com divisão aleatória e com razão logarítmica. Há um resultado anômalo na base de origem
  (TabM com ensemble em *concrete_compressive_strength*, RMSE ~31× maior), que distorce a média dessa
  variante.
- **Por modelo (Wilcoxon + Holm, 8 testes):** os 8 melhoram. RealMLP, LightGBM e XGBoost ganham 2–3%
  (mediana); CatBoost, TabM, regressão linear e Random Forest, 0,5–1,3%.
- **8 algoritmos em blocos:** Friedman χ²(7) = 336,6; p < 0,001; W de Kendall = 0,34. RealMLP, CatBoost e
  TabM no topo, sem diferença entre si após Holm; regressão linear por último. Pós-teste (Wilcoxon + Holm,
  28 pares) mostrado como matriz: 20 pares diferem.
- **Tipo de problema (binário, multiclasse, regressão):** o ajuste reduz o erro **dentro de cada tipo**
  (Wilcoxon + Holm, os 3 com p < 0,001; medianas 2,74%, 5,23% e 1,69%). O ganho difere entre os tipos
  (Kruskal-Wallis H = 21,1; p < 0,001; ε² = 0,15): multiclasse ganha mais, e os três pares diferem após Holm.
  Os 6 datasets em que o ajuste piorou são todos binários. Friedman por tipo: CatBoost 1º no binário, RealMLP
  no multiclasse e na regressão. Pós-teste por tipo (Wilcoxon + Holm, 28 pares cada, `pos_teste_por_tipo.png`):
  18, 10 e 22 pares diferem.
- **Tipo de divisão (k = 3 independentes):** Kruskal-Wallis H = 8,07; p = 0,018; η² = 0,055. Ganho maior
  em divisões agrupadas, menor nas temporais; nenhum par difere após Holm.
- **Pequenos × grandes (mediana de instâncias):** Welch p = 0,35; Mann-Whitney p = 0,11; A = 0,58. Não
  rejeita.

O notebook executa 159 testes de hipótese: 2 do protocolo, 3 de pressupostos, 6 de demonstração do mapa e 148
exploratórios (132 deles com correção de Holm dentro da própria família; 112 são pós-testes de 28 pares).

## Figuras

Todas são geradas pelo notebook (300 dpi, pasta [`figuras/`](figuras/)).

**Distribuição do ganho.** Cada ponto compara o erro padrão e o erro ajustado de um dataset (escala log), e o
histograma mostra Δ com o IC95% da média.

![Erro default × tuned e histograma de Δ](figuras/exploratoria_dispersao.png)

**Ganho por algoritmo** (exploratório; Wilcoxon + Holm, 8 testes).

![Boxplot do ganho por modelo](figuras/exploratoria_por_modelo.png)

**8 algoritmos ajustados em blocos** (exploratório): boxplot do erro normalizado e matriz do pós-teste
(Wilcoxon pareado + Holm, 28 pares).

![Friedman e pós-teste geral](figuras/exploratoria_friedman.png)

**Por tipo de problema** (exploratório): ganho do ajuste de cada modelo em cada tipo e, abaixo, a matriz do
pós-teste dos 8 algoritmos ajustados em cada tipo (Figura 3 do artigo).

![Boxplot por modelo em cada tipo de problema](figuras/exploratoria_por_tipo.png)

![Pós-teste por tipo de problema](figuras/pos_teste_por_tipo.png)

## Vídeo

[![Slides do vídeo](documentos/imagens/video_prints.png)](https://youtu.be/_ZwOt2NMKFU)

*Alguns slides do vídeo (clique para assistir): o Wilcoxon pareado, o ganho por tipo de problema, o pós-teste
dos 8 algoritmos e o ganho × custo por algoritmo.*

## Limitações

- Os 142 datasets foram escolhidos pelos autores, não sorteados: a conclusão vale para problemas tabulares
  parecidos com os do benchmark (validade externa).
- O "ajuste" é o protocolo dos autores (busca aleatória, até 200 configurações, escolha pela validação).
  Outros métodos ou orçamentos de busca podem dar ganhos diferentes (validade de construção).
- Tipo de divisão, tamanho, domínio e tipo de problema variam juntos; as exploratórias são associações
  (validade interna).
- O tempo de treino é o registrado pelos autores no hardware deles; serve como custo relativo, não absoluto.
- O BeyondArena foi aceito na NeurIPS 2026 (Datasets and Benchmarks); o TabArena, que ele estende, foi publicado na NeurIPS 2025.
