"""Gera o notebook analise.ipynb.

Uso (na raiz do repositório):
    .venv/bin/python scripts/gerar_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace analise.ipynb

O notebook é gerado por este script para que texto e código fiquem versionados
de forma legível. Edite aqui, não no .ipynb, ou as mudanças serão sobrescritas.
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s))
code = lambda s: C.append(nbf.v4.new_code_cell(s))

# ---------------------------------------------------------------------------
md("""# Ajuste de hiperparâmetros em dados tabulares — análise do BeyondArena (MCEQ 12576, PUC-Campinas)

## Para que serve este notebook
Ele vai **dos dados brutos públicos aos números e figuras do artigo**, sem nenhuma etapa manual. É o
**pacote de reprodutibilidade** exigido no roteiro (Seção 8): quem clonar o repositório e rodar este
notebook deve obter os mesmos números.

## Pergunta e hipóteses (protocolo)
- **Contexto:** quem desenvolve um sistema com aprendizado de máquina sobre dados tabulares precisa decidir
  se vale gastar tempo de máquina **ajustando hiperparâmetros** ou se a **configuração padrão** do
  algoritmo basta.
- **Pergunta:** ajustar os hiperparâmetros (*tuned*) reduz o erro de teste em relação à configuração
  padrão (*default*) dos mesmos algoritmos, nos mesmos datasets?
- **VI (fator):** configuração, com 2 níveis: `default` e `tuned`.
- **VD:** **ganho relativo do ajuste** = 100 × (1 − erro_tuned / erro_default), em **%**. Positivo quer
  dizer que o ajuste reduziu o erro. É calculado por modelo e dataset e resumido por **dataset** (Δ =
  média dos 8 modelos).
- **H0:** μΔ ≤ 0  **H1:** μΔ > 0 (unilateral)  **α = 0,05**
- **Tipo de estudo:** reanálise de um **experimento publicado** (benchmark controlado pelos autores:
  mesmos datasets, mesmos splits, mesmo orçamento de busca para todos os modelos). Nós não sorteamos nada;
  os datasets não são uma amostra aleatória de todos os problemas tabulares.

**Quando o plano foi fixado.** A base foi trocada em 25/11/2026, por sugestão do professor (base maior). O
plano acima foi escrito depois de inspecionar a **estrutura** da base (colunas, cobertura, número de
datasets) e um Friedman exploratório entre os 8 algoritmos, mas **antes** de calcular qualquer ganho
default × tuned. Isso é declarado no artigo.

## Três níveis de análise (não misturar no artigo)
| Nível | O que é | Seções |
|---|---|---|
| **Protocolo** | Teste principal (Wilcoxon pareado) e alternativo (t pareado), efeito, IC e poder | 5 a 8, 10 |
| **Demonstração de método** | O mapa de decisão da aula 08 aplicado aos mesmos pares, para mostrar o que muda quando se ignora o bloco | 9 |
| **Exploratório** | Perguntas que surgiram depois: robustez, por modelo, comparação dos 8 algoritmos, tipo de divisão, tamanho do dataset | 11 a 15 |

## Roteiro do notebook
| Seção | O que faz | Aula de referência |
|---|---|---|
| 0 | Configuração e funções de checagem | — |
| 1 | Carrega os resultados, confere a proveniência e aponta para os datasets de entrada | — |
| 2 | Limpeza com regras declaradas | 04 |
| 3 | Unidade de análise: o dataset | 07 |
| 4 | Ficha da análise e mapa de decisão | 08 |
| 5 | Estatística descritiva (Tabela 1) | 04 |
| 6 | Pressupostos: normalidade das diferenças | 04, 07 |
| 7 | Teste principal: Wilcoxon pareado + r bisserial | 07, 08 |
| 8 | Teste alternativo: t pareado, d_z, IC95%, poder | 06, 07 |
| 9 | Comparativo: o mapa de decisão com e sem blocos | 07, 08 |
| 10 | Figura 1 | 04 |
| 11 | Exploratória: robustez às decisões de análise | — |
| 12 | Exploratória: ganho por modelo (Wilcoxon + Holm) e custo | 05, 08 |
| 13 | Exploratória: 8 algoritmos em blocos (Friedman, ANOVA em blocos, W de Kendall) | 08 |
| 14 | Exploratória: tipo de divisão (Kruskal-Wallis, ANOVA, A de Vargha-Delaney) | 08 |
| 15 | Exploratória: datasets pequenos × grandes (Welch, Mann-Whitney) | 06, 08 |
| 16 | Quantos testes foram feitos | 06 |
| 17 | Resumo e números para o artigo | — |

**Base:** resultados do **BeyondArena** (Purucker et al., 2026, arXiv 2606.30410), extensão do **TabArena**
(Erickson et al., NeurIPS 2025, arXiv 2506.16791). Código em
[autogluon/tabarena](https://github.com/autogluon/tabarena) (Apache 2.0).""")

# ---------------------------------------------------------------------------
md("""## 0. Configuração

- Bibliotecas das aulas 06 a 08: `pandas`, `numpy`, `scipy.stats`, `statsmodels` e `matplotlib`.
- **α = 0,05** e **semente 2026** (usada só onde há sorteio: bootstrap e figura).
- `verifica(nome, condição)`: checagem **interna** (dados íntegros, fórmula manual = SciPy). Se alguma
  falhar, o notebook **para com erro** na seção 17.
- `registra(...)`: anota cada teste de hipótese executado, para a contagem da seção 16 (roteiro, Seção 9:
  "relatem quantos testes foram feitos").""")
code("""from pathlib import Path
import runpy
import hashlib
import itertools
import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestPower
import matplotlib
import matplotlib.pyplot as plt

RAIZ = Path.cwd() if (Path.cwd() / "scripts").exists() else Path.cwd().parent
BRUTOS = RAIZ / "dados/brutos"
LIMPOS = RAIZ / "dados/limpos"
FIGURAS = RAIZ / "figuras"
ALPHA = 0.05      # nível de significância, fixado antes da análise
SEMENTE = 2026    # mesma convenção das aulas (default_rng(2026))
LIMPOS.mkdir(parents=True, exist_ok=True); FIGURAS.mkdir(exist_ok=True)

# Os 8 modelos com default e tuned nos 142 datasets, agrupados por família (usado só nas exploratórias)
FAMILIA = {"CatBoost": "árvores (boosting)", "LightGBM": "árvores (boosting)", "XGBoost": "árvores (boosting)",
           "RandomForest": "árvores (bagging)", "ExtraTrees": "árvores (bagging)",
           "TA-RealMLP": "redes neurais", "TA-TabM": "redes neurais", "LinearModel": "linear"}
MODELOS = list(FAMILIA)

internas, testes = [], []

def verifica(nome, condicao):
    '''Checagem interna: a análise está correta e consistente?'''
    ok = bool(condicao)
    internas.append({"checagem interna": nome, "ok": ok})
    print(f"{'OK   ' if ok else 'FALHA'} {nome}")

def registra(secao, teste, papel, p):
    '''Anota um teste de hipótese executado (para a contagem da seção 16).'''
    testes.append({"seção": secao, "teste": teste, "papel": papel, "p": float(p)})

def decisao(p):
    return "rejeita H0" if p <= ALPHA else "não rejeita H0"

print("python", __import__("sys").version.split()[0], "| scipy", scipy.__version__, "| statsmodels", statsmodels.__version__,
      "| pandas", pd.__version__, "| numpy", np.__version__, "| matplotlib", matplotlib.__version__)""")

# ---------------------------------------------------------------------------
md("""## 1. Dados brutos e proveniência

**O que faz:** se os arquivos não existirem, roda `scripts/baixar_dados.py`. Depois confere o **MD5** de
cada arquivo contra o valor **publicado pelos próprios autores** (`results_checksums.json` do repositório
`autogluon/tabarena`, commit `c2661e3`). Se a fonte mudar, a checagem falha e fica registrado que os dados
não são os mesmos.

| Arquivo | Conteúdo | Origem |
|---|---|---|
| `resultados/<modelo>.parquet` (8 arquivos) | Uma linha por **dataset × split × modelo × variante**, com o erro de teste e o tempo | `data.tabarena.ai`, servidor oficial dos artefatos |
| `BeyondArena_tasks_metadata.csv` | Características de cada tarefa: tipo de problema, tipo de divisão, nº de instâncias, domínio | Repositório `autogluon/tabarena`, mesmo commit |

**Como os autores mediram (instrumentação original):** cada modelo foi treinado em cada split com três
variantes: `default` (hiperparâmetros padrão), `tuned` (busca aleatória com até 200 configurações,
escolhendo a de **menor erro de validação**) e `tuned + ensemble` (combinação das configurações). O erro é
medido no **conjunto de teste**, que a busca não vê.

**Dicionário das colunas usadas:**
| Coluna | Significado | Unidade |
|---|---|---|
| `dataset` | Identificador da tarefa | — |
| `fold` | Split (partição treino/teste); de 1 a 60 por dataset | — |
| `ta_name` | Modelo (algoritmo) | — |
| `method_subtype` | Variante: `default`, `tuned`, `tuned_ensemble` | — |
| `metric_error` | Erro de teste: **1 − AUC** (binário), **log loss** (multiclasse), **RMSE** (regressão) | depende do problema |
| `metric` / `problem_type` | Qual das três métricas acima e o tipo de problema | — |
| `time_train_s` | Tempo de treino registrado pelos autores | segundos |
| `imputed` | Se o resultado foi preenchido porque o modelo falhou | — |

**Atenção às unidades:** o erro de um dataset de regressão (RMSE, na unidade do alvo) não é comparável ao
de um dataset binário (1 − AUC). Por isso a VD é um **ganho relativo**, sem unidade (seção 3).""")
code("""resultados = {modelo: BRUTOS / "resultados" / f"{modelo}.parquet" for modelo in MODELOS}
caminho_meta = BRUTOS / "BeyondArena_tasks_metadata.csv"
if not caminho_meta.is_file() or any(not caminho.is_file() for caminho in resultados.values()):
    runpy.run_path(str(RAIZ / "scripts/baixar_dados.py"), run_name="__main__")

fonte = runpy.run_path(str(RAIZ / "scripts/baixar_dados.py"))    # só lê as constantes (MD5, commit)
md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()
for modelo, esperado in fonte["MD5_RESULTADOS"].items():
    verifica(f"MD5 de {modelo}.parquet = publicado pelos autores", md5(resultados[modelo]) == esperado)
verifica("MD5 dos metadados = registrado no acesso", md5(caminho_meta) == fonte["MD5_METADADOS"])

bruto = pd.concat([pd.read_parquet(caminho) for caminho in resultados.values()], ignore_index=True)
meta_bruto = pd.read_csv(caminho_meta)
USADAS = ["dataset", "fold", "ta_name", "method_subtype", "metric_error", "metric", "problem_type", "time_train_s", "imputed"]

print("resultados (linhas, colunas):", bruto.shape, "| metadados:", meta_bruto.shape)
verifica("todas as colunas usadas existem", set(USADAS) <= set(bruto.columns))
verifica("os 8 modelos estão presentes", set(bruto["ta_name"]) == set(MODELOS))
verifica("nenhuma linha duplicada (dataset, split, modelo, variante)",
         not bruto.duplicated(["dataset", "fold", "ta_name", "method_subtype"]).any())
display(bruto.groupby(["ta_name", "method_subtype"]).size().unstack().rename_axis(None, axis=1))""")

md("""### Dados de entrada no Hugging Face

A coleção [TabArena/BeyondArena](https://huggingface.co/datasets/TabArena/BeyondArena) disponibiliza as
tabelas usadas como entrada no benchmark, com os metadados e as divisões de treino e teste. O índice
abaixo usa `data_foundry_uri` do CSV de tarefas para localizar a versão correspondente de cada dataset.
Os erros e tempos usados na comparação `default` × `tuned` vêm dos resultados publicados pela TabArena.

O exemplo abaixo abre a cópia local de **Mice Protein Expression** (UCI, CC BY 4.0) e mostra a coluna-alvo
e o identificador do animal. A consulta usa os arquivos que já acompanham o projeto.""")
code("""from html import escape
import json
from IPython.display import HTML

hugging_face = "https://huggingface.co/datasets/TabArena/BeyondArena"
revisao_hf = "2ecfe882ccfb814fc27c4de10a64ceefd5d7655c"
catalogo_hf = (meta_bruto[["dataset_name", "data_foundry_uri"]]
               .drop_duplicates().set_index("dataset_name").sort_index())
catalogo_hf["url"] = f"{hugging_face}/tree/{revisao_hf}/" + catalogo_hf["data_foundry_uri"]
links_hf = "".join(f'<li><a href="{escape(url)}">{escape(nome)}</a></li>'
                   for nome, url in catalogo_hf["url"].items())
display(HTML(f"<details><summary>{len(catalogo_hf)} datasets no Hugging Face</summary>"
             f"<ul>{links_hf}</ul></details>"))

exemplo_hf = RAIZ / "dados/tabarena_beyondarena/mice_protein_trisomy_discriminant"
metadados_hf = json.loads((exemplo_hf / "metadata.json").read_text(encoding="utf-8"))
grupo_hf = metadados_hf["task"]["group_on"]
alvo_hf = metadados_hf["task"]["target_column_name"]
amostra_hf = pd.read_parquet(exemplo_hf / "dataset.parquet", columns=[grupo_hf, alvo_hf])
print(f"Mice Protein Expression: {len(amostra_hf)} medições de {amostra_hf[grupo_hf].nunique()} animais.")
display(amostra_hf.head())""")

# ---------------------------------------------------------------------------
md("""## 2. Limpeza (regras declaradas no Método)

**Regras**, todas relatadas no artigo:
1. **Usar só `default` e `tuned`**, que são os dois níveis da VI. A variante `tuned + ensemble` fica para a
   robustez (seção 11).
2. **Excluir resultados imputados** (`imputed = True`), porque não são medições reais. A checagem mostra
   quantos são.
3. **Exigir pares completos:** um dataset só entra se os 8 modelos têm `default` e `tuned` **nos mesmos
   splits**. Assim o pareamento é exato.

**Agregação dos splits:** os splits de um dataset são **repetições** da medição (mesma tarefa, partições
diferentes). Para cada dataset × modelo × variante calculamos a **média do erro entre os splits**, como a
média das sessões de um chip no trabalho anterior.

**Metadados:** o CSV traz uma linha por split. Cada dataset deve ter um só tipo de problema, tipo de divisão
e nº de instâncias; a checagem confirma.

**Saídas gravadas:** `dados/limpos/por_dataset_modelo.csv` (142 × 8 linhas) e, na seção 3,
`dados/limpos/por_dataset.csv`.""")
code("""imputados = bruto["imputed"].sum()
print("resultados imputados:", imputados)
dados = bruto.loc[bruto["method_subtype"].isin(["default", "tuned", "tuned_ensemble"]) & ~bruto["imputed"], USADAS]

verifica("sem valores ausentes nas colunas usadas", dados.notna().all().all())
verifica("erro de teste nunca é negativo", (dados["metric_error"] >= 0).all())
verifica("cada dataset tem uma só métrica e um só tipo de problema",
         (dados.groupby("dataset")[["metric", "problem_type"]].nunique() == 1).all().all())

# regra 3: mesmos splits em default e tuned, para todos os modelos
splits = dados.groupby(["dataset", "ta_name", "method_subtype"])["fold"].apply(frozenset).unstack()
pareado = (splits["default"] == splits["tuned"]).groupby("dataset").all() & \\
          (splits.groupby("dataset").size() == len(MODELOS))
print("datasets com pares completos:", pareado.sum(), "de", len(pareado))

por_dm = (dados[dados["dataset"].isin(pareado[pareado].index)]
          .groupby(["dataset", "ta_name", "method_subtype"])
          .agg(erro=("metric_error", "mean"), tempo=("time_train_s", "mean"), splits=("fold", "nunique"))
          .unstack("method_subtype"))
por_dm.columns = [f"{a}_{b}" for a, b in por_dm.columns]
por_dm = por_dm.reset_index().rename(columns={"ta_name": "modelo"})
verifica("erro default médio > 0 em todo par (o ganho relativo existe)", (por_dm["erro_default"] > 0).all())

# metadados: uma linha por dataset
meta = (meta_bruto.groupby("tabarena_task_name")
        .agg(problema=("problem_type", "first"), divisao=("task_type", "first"), instancias=("num_instances", "first"),
             atributos=("num_features", "first"), dominio=("domain", "first"),
             n_div=("task_type", "nunique"), n_inst=("num_instances", "nunique")))
verifica("cada dataset tem um só tipo de divisão e um só nº de instâncias", (meta[["n_div", "n_inst"]] == 1).all().all())
meta = meta.drop(columns=["n_div", "n_inst"])
verifica("todo dataset dos resultados tem metadados", set(por_dm["dataset"]) <= set(meta.index))

por_dm.to_csv(LIMPOS / "por_dataset_modelo.csv", index=False)
print("linhas em por_dataset_modelo:", len(por_dm), "| datasets:", por_dm["dataset"].nunique())""")

# ---------------------------------------------------------------------------
md("""## 3. Unidade de análise: o dataset

**Ganho relativo** de um modelo num dataset: **g = 100 × (1 − erro_tuned / erro_default)**, em %.
- g = 10% quer dizer que o ajuste reduziu o erro em 10% do valor padrão; g < 0 quer dizer que piorou.
- Por ser uma **razão**, g não depende da métrica: 10% de redução vale o mesmo para AUC, log loss ou RMSE.

**Por que não usar os 1 136 pares (142 datasets × 8 modelos) como observações?** Os 8 modelos rodam **nos
mesmos dados**: um dataset "fácil de melhorar" puxa os 8 ganhos juntos. Tratar os 1 136 pares como
independentes inflaria o *n*, que é a **pseudorreplicação** vista na aula 07. A unidade é o **dataset**:
**Δ = média dos 8 ganhos**, e n = 142.

**Desenho:** cada dataset recebe as **duas** condições (default e tuned), então o desenho é **pareado**, com
o dataset como **bloco** (como os *runners* da aula 07). Isso é o que permite comparar erros de escalas tão
diferentes: a comparação é sempre **dentro** do dataset.

**Saída gravada:** `dados/limpos/por_dataset.csv`.""")
code("""por_dm["ganho"] = 100 * (1 - por_dm["erro_tuned"] / por_dm["erro_default"])
por_dm["ganho_ens"] = 100 * (1 - por_dm["erro_tuned_ensemble"] / por_dm["erro_default"])
por_dm["custo"] = por_dm["tempo_tuned"] / por_dm["tempo_default"]     # quantas vezes mais tempo de treino

por_ds = (por_dm.groupby("dataset")
          .agg(Delta=("ganho", "mean"), Delta_mediana=("ganho", "median"), Delta_ens=("ganho_ens", "mean"),
               erro_default=("erro_default", "mean"), erro_tuned=("erro_tuned", "mean"),
               splits=("splits_default", "first"))
          .join(meta))
por_ds.to_csv(LIMPOS / "por_dataset.csv")

d = por_ds["Delta"].to_numpy()     # vetor das 142 diferenças: é com ele que os testes pareados trabalham
n = len(d)
verifica("8 ganhos por dataset", (por_dm.groupby("dataset").size() == len(MODELOS)).all())
verifica("nenhum Δ exatamente zero (Wilcoxon não descarta pares)", (d != 0).all())
display(por_ds[["problema", "divisao"]].value_counts().unstack(fill_value=0))
print("splits por dataset:", por_ds["splits"].value_counts().sort_index().to_dict())""")

md("""**Como ler:** os 142 datasets têm pares completos e nenhum resultado imputado, então **nenhum dataset foi
excluído**. A maioria é de classificação binária com divisão aleatória (60), mas há 39 divisões agrupadas
ou temporais. O número de splits varia de 1 a 60 por dataset: isso muda a precisão de cada Δ, não o *n*
(a seção 11 repete o teste só com datasets de 3 ou mais splits).""")

# ---------------------------------------------------------------------------
md("""## 4. Ficha da análise e mapa de decisão (aula 08)

| Desenho | Paramétrico | Não paramétrico | Efeito a relatar (aula 08) | Pós-teste |
|---|---|---|---|---|
| 2 grupos independentes | t de Welch | Mann-Whitney | A de Vargha-Delaney | — |
| **2 pareados** | **t pareado** | **Wilcoxon** | **r bisserial; d_z e IC** | — |
| k grupos independentes | ANOVA de um fator | Kruskal-Wallis | η²; A para cada par | Mann-Whitney + Holm |
| k tratamentos em blocos | ANOVA em blocos | Friedman | η²; W de Kendall | Wilcoxon + Holm |

**Roteiro de 6 passos aplicado à hipótese do protocolo:**
1. **Quantos tratamentos?** Dois: default e tuned (k = 2).
2. **Independentes ou blocos?** O mesmo dataset recebe as duas condições: **pareado** (bloco = dataset).
3. **Linha do mapa:** 2 pareados. Principal = **Wilcoxon** (não supõe normalidade; ganhos relativos costumam
   ter cauda longa); alternativo = **t pareado**.
4. **Pressupostos:** normalidade das diferenças (seção 6).
5. **Pós-teste:** não se aplica (k = 2).
6. **Relato:** p-valor, r bisserial, d_z, IC95% e gráfico, em % de redução do erro.

**Ficha da análise:**
| Campo | Resposta |
|---|---|
| Desenho experimental e nº de tratamentos | Pareado (bloco = dataset); 2 tratamentos: default e tuned |
| Unidade de análise e repetições | Dataset; n = 142 (splits e modelos agregados pela média) |
| Teste principal e α | Wilcoxon pareado unilateral; α = 0,05 |
| Teste alternativo | t pareado unilateral, relatado separadamente |
| Comparação dos pares (se k ≥ 3) | Não se aplica (k = 2) |
| Tamanho de efeito e IC ou gráfico | r bisserial e d_z; IC95% do ganho médio; Figura 1 |

**Onde cada linha do mapa aparece neste notebook:**
| Linha do mapa | Pergunta | Status | Seção |
|---|---|---|---|
| 2 pareados | O ajuste reduz o erro? | **Protocolo** | 7 e 8 |
| 2 pareados (×8, com Holm) | Para quais modelos? | Exploratória | 12 |
| k tratamentos em blocos | Os 8 algoritmos (ajustados) diferem? | Exploratória | 13 |
| k grupos independentes | O ganho depende do tipo de divisão (aleatória, agrupada, temporal)? | Exploratória | 14 |
| 2 grupos independentes | O ganho difere entre datasets pequenos e grandes? | Exploratória | 15 |""")

# ---------------------------------------------------------------------------
md("""## 5. Estatística descritiva (Tabela 1 do artigo)

**O que faz:** resume Δ (ganho médio por dataset) e o ganho de cada modelo, com média, DP, mediana, quartis,
mínimo e máximo (aula 04: **centro + dispersão + forma**).

**Unidade:** % de redução do erro em relação ao default.""")
code("""def resumo_desc(s):
    return pd.Series({"n": s.size, "média": s.mean(), "DP": s.std(ddof=1), "mediana": s.median(),
                      "Q1": s.quantile(.25), "Q3": s.quantile(.75), "mín": s.min(), "máx": s.max(),
                      "% > 0": 100 * (s > 0).mean()})

tab1 = pd.concat({"Δ (média dos 8 modelos)": resumo_desc(por_ds["Delta"])}, axis=1).T
tab_modelos = por_dm.groupby("modelo")["ganho"].apply(resumo_desc).unstack().sort_values("mediana", ascending=False)
display(tab1.round(2))
print("Ganho por modelo (% de redução do erro; n = 142 datasets cada):")
display(tab_modelos.round(2))""")

md("""**Como ler:**
- Em média, o ajuste reduziu o erro em **4,11%** do valor padrão (DP 4,86 pp). A **mediana é 2,73%**: a
  distribuição tem cauda à direita (alguns datasets com ganho de 10% a 32%).
- **136 de 142 datasets (95,8%)** têm Δ > 0. O pior caso é −1,88% (o ajuste piorou um pouco).
- Por modelo, o ganho mediano vai de **3,11% (RealMLP)** e 2,36% (LightGBM) a **0,46% (CatBoost)**. Os
  padrões do CatBoost já são bem calibrados, e ajustá-lo rende pouco. Entre 68% e 87% dos datasets
  melhoram, conforme o modelo.
- **Média > mediana em todos os modelos:** poucos datasets com ganho muito alto puxam a média (TabM chega a
  99,8% num dataset em que o padrão falhou). É mais um motivo para o Wilcoxon como teste principal.""")

# ---------------------------------------------------------------------------
md("""## 6. Pressupostos: as diferenças são normais?

O **t pareado** supõe Δ aproximadamente normal. Shapiro-Wilk (H0 = normal), assimetria, regra de Tukey
para outliers (Q1 − 1,5·IQR; Q3 + 1,5·IQR), histograma e gráfico Q-Q.

**Nota da aula 08:** com n grande, o Shapiro rejeita até desvios pequenos, e o t pareado fica mais robusto
(teorema central do limite). Por isso a decisão não depende só do *p* do Shapiro: olhamos também a forma.""")
code("""sw = stats.shapiro(d)
registra("6", "Shapiro-Wilk em Δ", "pressuposto", sw.pvalue)
q1, q3 = np.percentile(d, [25, 75]); iqr = q3 - q1
fora = d[(d < q1 - 1.5 * iqr) | (d > q3 + 1.5 * iqr)]
print(f"Shapiro-Wilk: W = {sw.statistic:.3f}, p = {sw.pvalue:.2e} -> "
      f"{'normalidade violada' if sw.pvalue <= ALPHA else 'normalidade não rejeitada'}")
print(f"assimetria = {stats.skew(d):.2f}")
print(f"regra de Tukey: limites [{q1 - 1.5 * iqr:.2f}; {q3 + 1.5 * iqr:.2f}] % -> {len(fora)} outlier(s): {np.sort(fora).round(1).tolist()}")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].hist(d, bins=30, edgecolor="k"); ax[0].axvline(0, color="r", ls="--", lw=0.8)
ax[0].set_xlabel("Δ: redução média do erro (%)"); ax[0].set_ylabel("datasets"); ax[0].set_title("Histograma de Δ")
stats.probplot(d, plot=ax[1]); ax[1].set_title("Q-Q de Δ")
ax[1].set_xlabel("Quantis teóricos (normal)"); ax[1].set_ylabel("Δ observado (%)")
plt.tight_layout(); plt.show()""")

md("""**Como ler:** Shapiro p ≈ 3×10⁻¹⁵, assimetria 2,99 e 13 outliers pela regra de Tukey, **todos do lado
positivo** (ganhos de 11% a 32%). O Q-Q curva para cima na ponta direita. A **normalidade foi violada pela
forma**, não por um ponto isolado, e não seria só efeito do n grande.

**Consequência:** pareado com normalidade violada leva ao **Wilcoxon** (principal). O t pareado continua
como alternativo; com n = 142 ele é razoavelmente robusto à assimetria, mas a média fica puxada pela cauda.
Os outliers **não são excluídos**: são datasets reais em que o ajuste ajudou muito.""")

# ---------------------------------------------------------------------------
md("""## 7. Teste principal: Wilcoxon pareado unilateral

**Por que este teste:** desenho pareado e Δ não normal (seção 6): linha "2 pareados", coluna não
paramétrica. Unilateral (`alternative="greater"`) porque H1 é "o ajuste reduz o erro".

**Como funciona:** ordena |Δ| e dá postos 1 a 142; **W** = soma dos postos dos Δ positivos. Sob H0, W
ficaria perto da metade do máximo (n(n+1)/4 = 5 076,5).

**p-valor exato:** a função `wilcoxon_exato` (adaptada do trabalho anterior) calcula a distribuição exata de
W sob H0, em que cada um dos 2¹⁴² padrões de sinais é igualmente provável, e soma a probabilidade de
W ≥ observado. Ela trabalha com probabilidades em vez de contagens, porque 2¹¹³⁶ (variante da seção 11)
não cabe num número de ponto flutuante. Ela é conferida contra o SciPy em amostras
pequenas. O p assintótico (aproximação normal) também é mostrado.

**Efeito (aula 08): r bisserial** = (soma dos postos positivos − soma dos negativos) / soma total, de −1 a +1.""")
code("""def wilcoxon_exato(dif):
    '''Wilcoxon pareado unilateral (H1: diferenças > 0), p-valor exato por permutação dos sinais.
    Usa os postos médios observados, então vale com empates.'''
    dif = np.asarray(dif, dtype=float); dif = dif[dif != 0]
    postos2 = np.rint(2 * stats.rankdata(np.abs(dif))).astype(int)   # dobro dos postos: inteiros
    w2 = int(postos2[dif > 0].sum()); total = int(postos2.sum())
    # prob[s] = P(soma dos postos positivos = s) sob H0. Cada posto entra com sinal + ou − com chance 1/2.
    # Trabalhar com probabilidades (e não com contagens de 2^n padrões) evita estouro do float com n grande.
    prob = np.zeros(total + 1); prob[0] = 1.0
    for k in postos2:
        prob[k:] = (prob[k:] + prob[:total + 1 - k]) / 2
        prob[:k] = prob[:k] / 2
    return w2 / 2, prob[w2:].sum()

def r_bisserial(dif):
    dif = np.asarray(dif, dtype=float); r = stats.rankdata(np.abs(dif))
    zeros = r[dif == 0].sum() / 2
    mais, menos = r[dif > 0].sum() + zeros, r[dif < 0].sum() + zeros
    return (mais - menos) / (mais + menos)

amostra = np.sort(d)[::14][:10] - np.median(d)            # 10 valores reais, centrados: sem empates
verifica("wilcoxon_exato = SciPy exato (amostra pequena)",
         np.isclose(wilcoxon_exato(amostra)[1], stats.wilcoxon(amostra, alternative="greater", method="exact").pvalue))

W, p_exato = wilcoxon_exato(d)
w_assint = stats.wilcoxon(d, alternative="greater", method="asymptotic", correction=False)
r_b = r_bisserial(d)
print(f"n = {n} datasets | Δ > 0 em {(d > 0).sum()} | Δ < 0 em {(d < 0).sum()}")
print(f"W = {W:.0f} (máximo = {n * (n + 1) // 2}; esperado sob H0 = {n * (n + 1) / 4:.1f})")
print(f"p exato = {p_exato:.2e} | p assintótico = {w_assint.pvalue:.2e} (z = {w_assint.zstatistic:.2f})")
print(f"r bisserial = {r_b:.2f}")
print(f"Decisão (α = {ALPHA}): {decisao(p_exato)}")
registra("7", "Wilcoxon pareado unilateral (tuned × default)", "protocolo: principal", p_exato)
verifica("W da função exata = W do SciPy", np.isclose(w_assint.statistic, W))
verifica("p exato e assintótico levam à mesma decisão", decisao(p_exato) == decisao(w_assint.pvalue))""")

md("""**Como ler:**
- W = 10 023, perto do máximo (10 153) e muito acima do esperado sob H0 (5 076,5). Só 6 dos 142 datasets
  têm Δ < 0, e com |Δ| pequeno (postos baixos).
- p exato ≈ 1×10⁻³⁵ e p assintótico ≈ 4×10⁻²⁴. Os dois são tão pequenos que a diferença entre eles não tem
  importância prática; a aproximação normal descreve mal a ponta extrema. **No artigo: "W = 10 023;
  p < 0,001".**
- **r bisserial = 0,97:** quase toda a soma dos postos está do lado do ganho. O efeito é **consistente**
  entre datasets.
- **Decisão: rejeita-se H0** (α = 0,05). Nesta base, o ajuste de hiperparâmetros reduziu o erro de teste
  em relação ao padrão.""")

# ---------------------------------------------------------------------------
md("""## 8. Teste alternativo: t pareado, d_z, IC95% e poder

**Fórmulas** (aula 07), calculadas à mão e conferidas com o SciPy:
- d̄ = média de Δ; s_d = DP de Δ; EP = s_d / √n; **t** = d̄ / EP, gl = n − 1
- **IC95%** = d̄ ± t₀,₀₂₅;gl × EP
- **d_z** = d̄ / s_d (Cohen: 0,2 pequeno, 0,5 médio, 0,8 grande)

**Bootstrap (verificação):** IC BCa com 9 999 reamostras dos datasets, sem supor normalidade.

**Poder (aula 06, "dimensionamento amostral").** Com o n disponível, qual é o **menor efeito** que o teste
detecta com 80% de poder? Comparamos com o n = 26 da base anterior. É isso que justifica a troca de base
pedida pelo professor. Não calculamos o "poder observado" (com o efeito estimado), que não acrescenta
informação ao p-valor.""")
code("""media_d, dp_d = d.mean(), d.std(ddof=1)
ep = dp_d / np.sqrt(n); gl = n - 1
t_manual = media_d / ep
tcrit = stats.t.ppf(0.975, gl)
ic = (media_d - tcrit * ep, media_d + tcrit * ep)
dz = media_d / dp_d

# Δ já é a diferença dentro do par (em % do erro default), então o t pareado é o t de uma amostra em Δ contra 0
t_um = stats.ttest_1samp(d, 0, alternative="greater")
ic_scipy = stats.ttest_1samp(d, 0).confidence_interval(0.95)
registra("8", "t pareado unilateral (tuned × default)", "protocolo: alternativo", t_um.pvalue)
print(f"Δ médio = {media_d:.2f}% | DP = {dp_d:.2f} | EP = {ep:.2f} | t_crit = {tcrit:.3f}")
print(f"t pareado: t({gl}) = {t_manual:.2f}, p = {t_um.pvalue:.2e} -> {decisao(t_um.pvalue)}")
print(f"IC95% (t) = [{ic[0]:.2f}; {ic[1]:.2f}] % | d_z = {dz:.2f}")

boot = stats.bootstrap((d,), np.mean, n_resamples=9999, confidence_level=0.95, method="BCa",
                       rng=np.random.default_rng(SEMENTE))
print(f"IC95% (bootstrap BCa) = [{boot.confidence_interval.low:.2f}; {boot.confidence_interval.high:.2f}] %")

poder = TTestPower()
mde = {nn: poder.solve_power(nobs=nn, alpha=ALPHA, power=0.8, alternative="larger") for nn in [14, 26, 51, n]}
print("Menor d_z detectável com 80% de poder (t pareado unilateral, α = 0,05):")
for nn, e in mde.items():
    rotulo = {14: "exemplo Demšar (aula 08)", 26: "base anterior (chips)", 51: "TabArena", n: "BeyondArena (esta base)"}[nn]
    print(f"   n = {nn:>3} ({rotulo}): d_z ≥ {e:.2f}")
print(f"Poder deste n para um efeito pequeno (d_z = 0,2): {poder.power(effect_size=0.2, nobs=n, alpha=ALPHA, alternative='larger'):.2f}")

verifica("t manual = SciPy", np.isclose(t_manual, t_um.statistic) and t_um.df == gl)
verifica("IC95% manual = SciPy", np.allclose(ic, [ic_scipy.low, ic_scipy.high]))
verifica("d_z = t / raiz(n)", np.isclose(dz, t_manual / np.sqrt(n)))
verifica("Wilcoxon e t pareado levam à mesma decisão", decisao(p_exato) == decisao(t_um.pvalue))""")

md("""**Como ler:**
- **t(141) = 10,06; p ≈ 1×10⁻¹⁸.** Os dois testes do protocolo concordam: rejeita-se H0.
- **Ganho médio de 4,11% [IC95% 3,30; 4,91].** O bootstrap dá [3,45; 5,09], quase igual, então o IC pelo t
  não depende da normalidade aqui.
- **d_z = 0,84:** efeito grande pelas faixas de Cohen. Mas "grande" em d_z quer dizer **consistente** (a
  diferença média é quase 1 DP das diferenças), não que o ganho seja grande em valor absoluto: reduzir o
  erro em ~3–4% é **modesto**. A seção 12 põe isso ao lado do custo.
- **Poder:** com n = 142, o teste detecta efeitos a partir de d_z ≈ 0,21 (pequeno) com 80% de poder. Com
  os 26 chips da base anterior, só a partir de 0,50 (médio); com as 14 bases do exemplo de Demšar, 0,70. É
  esse ganho de sensibilidade que a base maior traz. Para d_z = 0,2 exatamente, o poder seria 0,77.""")

# ---------------------------------------------------------------------------
md("""## 9. Comparativo: o mapa de decisão com e sem blocos

> **Demonstração de método, não hipótese nova.** É o experimento das aulas 07 e 08 ("ignora os blocos:
> F = 0,06, p = 0,98; em blocos: F = 4,45, p = 0,009") repetido com estes dados.

Aqui usamos o **erro bruto** médio de cada dataset (média dos 8 modelos), em default e em tuned. Os erros
variam **ordens de grandeza** entre datasets (RMSE de um alvo em milhares × 1 − AUC perto de zero). Essa é
a "variação entre blocos" da aula 07, levada ao extremo:
| Linha | Testes | Trata os datasets como... |
|---|---|---|
| 2 independentes | Welch, Mann-Whitney | amostras diferentes em default e tuned (errado) |
| 2 pareados | t pareado, Wilcoxon | blocos (certo) |
| k = 2 independentes | ANOVA de um fator | amostras diferentes (errado) |
| k = 2 em blocos | ANOVA em blocos | blocos (certo) |""")
code("""A, B = por_ds["erro_default"].to_numpy(), por_ds["erro_tuned"].to_numpy()
welch = stats.ttest_ind(A, B, equal_var=False, alternative="greater")
mw = stats.mannwhitneyu(A, B, alternative="greater")
tp = stats.ttest_rel(A, B, alternative="greater")
wx = stats.wilcoxon(A - B, alternative="greater", method="asymptotic")
an1 = stats.f_oneway(A, B)
longo = pd.DataFrame({"dataset": np.tile(por_ds.index, 2), "variante": np.repeat(["default", "tuned"], n),
                      "erro": np.concatenate([A, B])})
tab_bl = anova_lm(ols("erro ~ C(variante) + C(dataset)", data=longo).fit(), typ=2)
f_bl, p_bl = tab_bl.loc["C(variante)", ["F", "PR(>F)"]]

mapa = pd.DataFrame([
    ("2 independentes", "t de Welch", "não", f"t = {welch.statistic:.2f}", welch.pvalue),
    ("2 independentes", "Mann-Whitney", "não", f"U = {mw.statistic:.0f}", mw.pvalue),
    ("2 pareados", "t pareado", "SIM", f"t({n - 1}) = {tp.statistic:.2f}", tp.pvalue),
    ("2 pareados", "Wilcoxon", "SIM", f"W = {wx.statistic:.0f}", wx.pvalue),
    ("k = 2 independentes", "ANOVA de um fator", "não", f"F(1; {2 * n - 2}) = {an1.statistic:.3f}", an1.pvalue),
    ("k = 2 em blocos", "ANOVA em blocos", "SIM", f"F(1; {n - 1}) = {f_bl:.2f}", p_bl),
], columns=["linha do mapa", "teste", "respeita o bloco?", "estatística", "p"])
mapa["decisão"] = mapa["p"].map(decisao)
for _, l in mapa.iterrows():
    registra("9", l["teste"] + " no erro bruto", "demonstração do mapa", l["p"])
display(mapa.style.format({"p": "{:.2e}"}).hide(axis="index"))
print(f"erro bruto médio por dataset: de {A.min():.4f} a {A.max():.1f} (razão máx/mín ≈ {A.max() / A.min():.0e})")
ss = tab_bl["sum_sq"]
print(f"ANOVA em blocos: {100 * ss['C(dataset)'] / ss.sum():.4f}% da variação total é entre datasets (blocos); "
      f"{100 * ss['C(variante)'] / ss.sum():.6f}% é do tratamento")
verifica("ANOVA em blocos com k = 2: F = t² do t pareado", np.isclose(f_bl, tp.statistic**2))""")

md("""**Como ler — o resultado é diferente do slide, e isso também ensina:**
- As análises que **ignoram o bloco** (Welch, Mann-Whitney, ANOVA de um fator) **não rejeitam H0**, como
  esperado: a diferença entre datasets engole o efeito.
- Mas o **t pareado e a ANOVA em blocos no erro bruto também não rejeitam** (t = 1,05; p = 0,15). O bloco
  remove o **nível** de cada dataset, mas não a **escala da diferença**: uma redução de RMSE num alvo medido
  em milhares pesa milhares de vezes mais que uma redução de 1 − AUC. A média das diferenças fica dominada
  por meia dúzia de datasets de regressão.
- Só o **Wilcoxon** rejeita no erro bruto, porque trabalha com **postos** (a ordem das diferenças, não o
  tamanho).
- **Lição:** com métricas em escalas diferentes, parear é **necessário, mas não suficiente**. É preciso
  também uma VD sem unidade, por isso o protocolo usa o **ganho relativo**. Com ele, o t pareado rejeita
  com folga (seção 8).""")

# ---------------------------------------------------------------------------
md("""## 10. Figura 1

**Painel A:** cada ponto é um dataset; eixo x = erro default, eixo y = erro tuned (média dos 8 modelos),
em **escala log** (os erros variam ordens de grandeza). Pontos **abaixo da diagonal** = o ajuste reduziu o
erro. Cor = tipo de problema.
**Painel B:** distribuição de Δ, com a média e o IC95% (preto) e o zero (vermelho).

Boas práticas (aula 04; roteiro, Seção 9): eixos com rótulo e unidade, todos os pontos visíveis, legenda.
Escala log é declarada no rótulo; não há barras, então o eixo não precisa começar em zero.

**Saída:** `figuras/figura1.png` (300 dpi).""")
code("""CORES = {"binary": "#1f77b4", "multiclass": "#2ca02c", "regression": "#d62728"}
NOMES = {"binary": "binário (1 − AUC)", "multiclass": "multiclasse (log loss)", "regression": "regressão (RMSE)"}
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.8), gridspec_kw={"width_ratios": [1, 1.15]})
for prob, g in por_ds.groupby("problema"):
    ax[0].scatter(g["erro_default"], g["erro_tuned"], s=14, color=CORES[prob], alpha=0.75, label=NOMES[prob], edgecolor="none")
lim = [por_ds[["erro_default", "erro_tuned"]].min().min() * 0.7, por_ds[["erro_default", "erro_tuned"]].max().max() * 1.4]
ax[0].plot(lim, lim, color="k", lw=0.8, ls="--", label="sem ganho (y = x)")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
ax[0].set_xlabel("erro default (escala log)"); ax[0].set_ylabel("erro tuned (escala log)")
ax[0].set_title("A. Um ponto por dataset (n = %d)" % n, fontsize=10); ax[0].legend(fontsize=7, loc="upper left")

ax[1].hist(d, bins=np.arange(np.floor(d.min()) - 1, np.ceil(d.max()) + 2, 1.0), color="0.7", edgecolor="k", lw=0.4)
ax[1].axvline(0, color="r", ls="--", lw=1, label="sem ganho (Δ = 0)")
ytop = ax[1].get_ylim()[1]
ax[1].errorbar(media_d, ytop * 0.93, xerr=[[media_d - ic[0]], [ic[1] - media_d]], fmt="s", color="k", capsize=4,
               label=f"média {media_d:.1f}% [IC95% {ic[0]:.1f}; {ic[1]:.1f}]".replace(".", ","))
ax[1].set_xlabel("Δ: redução média do erro com o ajuste (%)"); ax[1].set_ylabel("nº de datasets")
ax[1].set_title("B. Ganho do ajuste por dataset", fontsize=10); ax[1].legend(fontsize=7, loc="upper right")
plt.tight_layout(); fig.savefig(FIGURAS / "figura1.png", dpi=300); plt.show()""")

md("""**Como ler:** no painel A, quase todos os pontos ficam **logo abaixo** da diagonal: o ajuste reduz o erro
em quase todo dataset, mas pouco (na escala log, 4% de redução é uma distância pequena). No painel B, a
massa de Δ está entre 0% e 6%, com cauda à direita e poucos casos negativos perto de zero.""")

# ---------------------------------------------------------------------------
md("""## 11. Análises exploratórias: robustez às decisões de análise

> **Exploratório** (roteiro, Seção 9): nada daqui estava no protocolo.

Repetimos o Wilcoxon mudando **uma** decisão por vez:
| Variante | Decisão alterada |
|---|---|
| principal | nenhuma |
| mediana dos 8 modelos | Δ = mediana em vez de média |
| tuned + ensemble | compara `tuned + ensemble` em vez de `tuned` com o default |
| só datasets com ≥ 3 splits | descarta datasets medidos em poucas partições |
| só divisão aleatória (IID) | descarta divisões agrupadas e temporais |
| razão logarítmica | Δ = média de 100 × ln(erro_default / erro_tuned), simétrica para ganho e perda |
| par como unidade (pseudorreplicação) | usa os 1 136 pares modelo × dataset como independentes; só para comparar |""")
code("""def resumo_wx(v, rotulo, registrar=True):
    v = np.asarray(v, dtype=float); w_, p_ = wilcoxon_exato(v)
    if registrar:
        registra("11", f"Wilcoxon, variante '{rotulo}'", "exploratória", p_)
    return {"variante": rotulo, "n": len(v), "média": v.mean(), "mediana": np.median(v),
            "% > 0": 100 * (v > 0).mean(), "d_z": v.mean() / v.std(ddof=1), "r bisserial": r_bisserial(v), "p exato": p_}

log_ratio = (100 * np.log(por_dm["erro_default"] / por_dm["erro_tuned"])).groupby(por_dm["dataset"]).mean()
robustez = pd.DataFrame([
    resumo_wx(d, "principal", registrar=False),
    resumo_wx(por_ds["Delta_mediana"], "mediana dos 8 modelos"),
    resumo_wx(por_ds["Delta_ens"], "tuned + ensemble"),
    resumo_wx(por_ds.loc[por_ds["splits"] >= 3, "Delta"], "só datasets com ≥ 3 splits"),
    resumo_wx(por_ds.loc[por_ds["divisao"] == "random", "Delta"], "só divisão aleatória (IID)"),
    resumo_wx(log_ratio, "razão logarítmica"),
    resumo_wx(por_dm["ganho"], "par como unidade (pseudorreplicação)"),
])
display(robustez.style.format({"média": "{:.2f}", "mediana": "{:.2f}", "% > 0": "{:.1f}", "d_z": "{:.2f}",
                               "r bisserial": "{:.2f}", "p exato": "{:.1e}"}).hide(axis="index"))
verifica("todas as variantes levam à mesma decisão do protocolo", (robustez["p exato"] <= ALPHA).all() == (p_exato <= ALPHA))""")

md("""**Como ler:**
- **Todas as variantes rejeitam H0**, com 95% a 98% dos datasets com ganho e r bisserial de 0,93 a 0,98. A
  conclusão **não depende** das decisões de agregação, do nº de splits nem de incluir divisões não IID.
- **tuned + ensemble:** a mediana sobe para 3,75% (o ensemble ajuda mais que o ajuste sozinho), mas a média
  cai para 2,39% e o d_z para 0,07. Isso vem de **um único resultado anômalo** na base dos autores
  (célula abaixo): o TabM com ensemble no dataset *concrete_compressive_strength* tem RMSE ~31 vezes maior
  que nas outras duas variantes, o que parece uma execução que divergiu. É o exemplo da aula 04 de por que
  olhar mediana e postos, e não só a média.
- **Pseudorreplicação:** usar os 1 136 pares como independentes dá p ≈ 10⁻⁹⁷. O *p* "melhora" só porque o
  *n* foi inflado oito vezes com observações que não são independentes. É o engano que a unidade de análise
  da seção 3 evita.""")
code("""anomalia = por_dm.nsmallest(1, "ganho_ens")[["dataset", "modelo", "erro_default", "erro_tuned", "erro_tuned_ensemble", "ganho_ens"]]
display(anomalia)
verifica("a anomalia do ensemble não está na variante do protocolo (tuned)",
         abs(anomalia["erro_tuned"].iloc[0] / anomalia["erro_default"].iloc[0] - 1) < 0.1)""")

# ---------------------------------------------------------------------------
md("""## 12. Exploratória: ganho por modelo e custo do ajuste

**Pergunta:** o ganho aparece em todos os 8 algoritmos? São **8 testes** (um Wilcoxon pareado por modelo,
n = 142 cada), então os p-valores são corrigidos por **Holm** (aula 08), que mantém o risco global de
falso positivo em 5%. A função `holm_manual` reproduz o gabarito da aula 08 e é conferida com o
`statsmodels`.

**Custo (aula 05, benchmarking):** a razão entre o tempo de treino registrado em `tuned` e em `default`,
por modelo. É descritivo (sem teste): serve para o "parecer de engenharia" — quanto tempo a mais compra
quanto de redução do erro.""")
code("""def holm_manual(p):
    '''Holm (aula 08): ordena, multiplica o i-ésimo menor p por (m − i + 1), mantém monótono, limita em 1.'''
    p = np.asarray(p, dtype=float); m = len(p); ordem = np.argsort(p)
    aj = np.maximum.accumulate((m - np.arange(m)) * p[ordem]).clip(max=1)
    saida = np.empty(m); saida[ordem] = aj
    return saida

verifica("Holm à mão reproduz o gabarito da aula 08", np.allclose(holm_manual([0.012, 0.045, 0.038]), [0.036, 0.076, 0.076]))

linhas = []
for m_ in MODELOS:
    g = por_dm.loc[por_dm["modelo"] == m_].set_index("dataset")["ganho"].loc[por_ds.index].to_numpy()
    w_, p_ = wilcoxon_exato(g)
    linhas.append({"modelo": m_, "família": FAMILIA[m_], "mediana do ganho (%)": np.median(g), "média (%)": g.mean(),
                   "% datasets com ganho": 100 * (g > 0).mean(), "r bisserial": r_bisserial(g), "p": p_,
                   "custo (× tempo, mediana)": por_dm.loc[por_dm["modelo"] == m_, "custo"].median()})
por_modelo = pd.DataFrame(linhas)
por_modelo["p Holm"] = multipletests(por_modelo["p"], method="holm")[1]
por_modelo["decisão (Holm)"] = por_modelo["p Holm"].map(decisao)
for _, l in por_modelo.iterrows():
    registra("12", f"Wilcoxon tuned × default ({l['modelo']})", "exploratória (Holm entre 8)", l["p"])
por_modelo = por_modelo.sort_values("mediana do ganho (%)", ascending=False)
display(por_modelo.style.format({"mediana do ganho (%)": "{:.2f}", "média (%)": "{:.2f}", "% datasets com ganho": "{:.1f}",
                                 "r bisserial": "{:.2f}", "p": "{:.1e}", "p Holm": "{:.1e}", "custo (× tempo, mediana)": "{:.1f}"})
        .hide(axis="index"))
verifica("Holm à mão = statsmodels (8 modelos)", np.allclose(holm_manual(por_modelo["p"]), por_modelo["p Holm"]))""")
code("""fig, ax = plt.subplots(figsize=(7.2, 3.6))
ordem = por_modelo["modelo"].tolist()
dados_box = [por_dm.loc[por_dm["modelo"] == m_, "ganho"].to_numpy() for m_ in ordem]
ax.boxplot(dados_box, tick_labels=[m_.replace("TA-", "") for m_ in ordem], showfliers=False)
rng_fig = np.random.default_rng(SEMENTE)
for i, v in enumerate(dados_box, start=1):
    ax.scatter(i + rng_fig.uniform(-0.18, 0.18, len(v)), v, s=4, alpha=0.35, color="0.3")
ax.axhline(0, color="r", ls="--", lw=0.8)
ax.set_ylim(np.percentile(np.concatenate(dados_box), 1) - 2, np.percentile(np.concatenate(dados_box), 99) + 2)
ax.set_ylabel("redução do erro com o ajuste (%)"); ax.set_title("Ganho do ajuste por modelo (um ponto por dataset; eixo cortado em P1–P99)", fontsize=9)
plt.xticks(fontsize=8); plt.tight_layout(); fig.savefig(FIGURAS / "exploratoria_por_modelo.png", dpi=300); plt.show()""")

md("""**Como ler:**
- **Os 8 modelos melhoram com o ajuste**, mesmo após Holm (todos com p ajustado < 10⁻⁶).
- Mas o tamanho varia: **RealMLP, LightGBM e XGBoost** ganham 2–3% (mediana) e melhoram em 84–87% dos
  datasets (r ≈ 0,85). O **ExtraTrees** fica no meio (1,97%; 75% dos datasets). **CatBoost, TabM,
  regressão linear e Random Forest** ganham ~0,5–1,3% e melhoram em só ~68–70% dos datasets (r ≈ 0,5).
- **Custo:** o ajuste custa de **20 a 40 vezes** o tempo de treino da configuração padrão (mediana por
  modelo).

**Parecer de engenharia (estilo aula 06):** o ajuste reduz o erro de forma consistente, mas modesta. Para
CatBoost, ~30× mais tempo de treino compra ~0,5% de redução típica do erro. Pode não valer num protótipo e
valer num modelo de produção em que 0,5% do erro tem impacto no negócio. Para LightGBM, XGBoost e RealMLP,
o retorno do ajuste é maior.""")

# ---------------------------------------------------------------------------
md("""## 13. Exploratória: os 8 algoritmos ajustados diferem? (k tratamentos em blocos)

É o exemplo do slide "Desenho em blocos: múltiplos datasets" da aula 08 (4 variantes do C4.5 em 14 bases do
Demšar), aqui com **k = 8 algoritmos em 142 bases**.

- **Friedman:** ordena os 8 algoritmos **dentro** de cada dataset (posto 1 = menor erro) e compara os postos
  médios. Não depende da escala do erro, então serve para métricas diferentes.
- **W de Kendall** (efeito do Friedman, aula 08) = χ² / (N(k − 1)): 0 = nenhuma concordância entre datasets
  sobre a ordem; 1 = todos os datasets ordenam os algoritmos igual.
- **ANOVA em blocos:** precisa de uma VD na mesma escala. Usamos o **erro normalizado dentro do dataset**:
  (erro − menor erro) / (maior erro − menor erro), de 0 (melhor dos 8) a 1 (pior). Mostramos também a ANOVA
  de um fator que ignora os blocos, como no slide.
- **Pós-teste (aula 08):** Wilcoxon pareado para os 28 pares + Holm.""")
code("""erro_t = por_dm.pivot(index="dataset", columns="modelo", values="erro_tuned")[MODELOS]
postos = erro_t.rank(axis=1)
fr = stats.friedmanchisquare(*[erro_t[c] for c in erro_t])
N, k = erro_t.shape
W_kendall = fr.statistic / (N * (k - 1))
registra("13", "Friedman (8 algoritmos, tuned)", "exploratória", fr.pvalue)

norm = erro_t.sub(erro_t.min(axis=1), axis=0).div(erro_t.max(axis=1) - erro_t.min(axis=1), axis=0)
longo_n = norm.reset_index().melt(id_vars="dataset", var_name="alg", value_name="erro_norm")
tab_sem = anova_lm(ols("erro_norm ~ C(alg)", data=longo_n).fit(), typ=2)
tab_dbc = anova_lm(ols("erro_norm ~ C(alg) + C(dataset)", data=longo_n).fit(), typ=2)
eta2_bl = tab_dbc.loc["C(alg)", "sum_sq"] / tab_dbc["sum_sq"].sum()
registra("13", "ANOVA de um fator, erro normalizado (ignora blocos)", "exploratória", tab_sem.loc["C(alg)", "PR(>F)"])
registra("13", "ANOVA em blocos, erro normalizado", "exploratória", tab_dbc.loc["C(alg)", "PR(>F)"])

print(f"Friedman: χ²({k - 1}) = {fr.statistic:.1f}, p = {fr.pvalue:.1e} | W de Kendall = {W_kendall:.2f}")
print(f"ANOVA ignorando os blocos: F = {tab_sem.loc['C(alg)', 'F']:.1f}, p = {tab_sem.loc['C(alg)', 'PR(>F)']:.1e}")
print(f"ANOVA em blocos:           F = {tab_dbc.loc['C(alg)', 'F']:.1f}, p = {tab_dbc.loc['C(alg)', 'PR(>F)']:.1e} | η² = {eta2_bl:.2f}")
print("Posto médio (1 = melhor) e erro normalizado médio:")
ranking = pd.DataFrame({"posto médio": postos.mean(), "erro normalizado médio": norm.mean(),
                        "% datasets em 1º": 100 * (postos == 1).mean()}).sort_values("posto médio")
display(ranking.round(2))

pares = []
for a, b in itertools.combinations(ranking.index, 2):             # a tem posto médio melhor que b
    dif = (erro_t[b] - erro_t[a]) / erro_t[[a, b]].mean(axis=1)    # diferença relativa, sem unidade
    pares.append({"par": f"{a.replace('TA-', '')} × {b.replace('TA-', '')}",
                  "p": stats.wilcoxon(dif, method="asymptotic").pvalue, "r bisserial": r_bisserial(dif)})
pares = pd.DataFrame(pares)
pares["p Holm"] = multipletests(pares["p"], method="holm")[1]
for _, l in pares.iterrows():
    registra("13", f"Wilcoxon {l['par']} (pós-teste)", "exploratória: pós-teste (Holm entre 28)", l["p"])
print(f"Pós-teste: {(pares['p Holm'] <= ALPHA).sum()} de {len(pares)} pares diferem após Holm. Pares que NÃO diferem:")
display(pares[pares["p Holm"] > ALPHA].style.format({"p": "{:.3f}", "p Holm": "{:.3f}", "r bisserial": "{:.2f}"}).hide(axis="index"))

verifica("W de Kendall entre 0 e 1", 0 <= W_kendall <= 1)
verifica("Friedman: soma dos postos médios = k(k+1)/2", np.isclose(postos.mean().sum(), k * (k + 1) / 2))
verifica("Holm à mão = statsmodels (28 pares)", np.allclose(holm_manual(pares["p"]), pares["p Holm"]))""")
code("""fig, ax = plt.subplots(figsize=(6, 3.4))
boot_rank = np.array([postos.iloc[np.random.default_rng(SEMENTE + i).integers(0, N, N)].mean() for i in range(2000)])
lo, hi = np.percentile(boot_rank, [2.5, 97.5], axis=0)
idx = [list(postos.columns).index(m_) for m_ in ranking.index]
y = np.arange(len(ranking))[::-1]
ax.errorbar(ranking["posto médio"], y, xerr=[ranking["posto médio"] - lo[idx], hi[idx] - ranking["posto médio"]],
            fmt="o", color="k", capsize=3)
ax.set_yticks(y, [f"{m_.replace('TA-', '')} · {FAMILIA[m_].replace(' (', '/').rstrip(')')}" for m_ in ranking.index], fontsize=8)
ax.set_xlim(1, k); ax.set_xlabel("posto médio (1 = menor erro) e IC95% bootstrap", fontsize=9)
ax.set_title(f"Friedman χ²({k - 1}) = {fr.statistic:.0f}; W de Kendall = {W_kendall:.2f}".replace(".", ","), fontsize=9)
plt.tight_layout(); fig.savefig(FIGURAS / "exploratoria_friedman.png", dpi=300); plt.show()""")

md("""**Como ler:**
- **Friedman χ²(7) = 336,6; p ≈ 10⁻⁶⁹:** os 8 algoritmos ajustados não têm o mesmo desempenho.
- **W de Kendall = 0,34:** concordância **moderada** entre datasets. Há uma ordem geral, mas o melhor
  algoritmo muda bastante de dataset para dataset (o RealMLP, 1º no posto médio, é o melhor em só 29% dos
  datasets).
- **Ordem:** no topo, **RealMLP, CatBoost e TabM** (postos 3,0 a 3,6), sem diferença entre si após Holm.
  O LightGBM (3,7) não difere de CatBoost e TabM, mas difere do RealMLP. Depois vem o XGBoost, e embaixo
  ExtraTrees, Random Forest e regressão linear.
- **Pós-teste:** 20 dos 28 pares diferem após Holm. Os 8 que não diferem estão próximos na ordem (no máximo
  dois postos de distância).
- **ANOVA com e sem blocos:** aqui as duas rejeitam (F = 83 e F = 92). Diferente do slide, porque o erro
  **normalizado** já tira o nível de cada dataset (todo dataset vai de 0 a 1), então sobra pouca variação
  de bloco para o DBC remover. A ANOVA em blocos continua sendo a análise correta para o desenho.""")

# ---------------------------------------------------------------------------
md("""## 14. Exploratória: o ganho depende do tipo de divisão? (k grupos independentes)

O BeyondArena tem três **tipos de divisão** treino/teste (coluna `task_type` dos metadados):
- **aleatória** (`random`, IID): treino e teste vêm da mesma distribuição;
- **agrupada** (`grouped`): grupos inteiros (ex.: pacientes, lojas) só aparecem no teste;
- **temporal** (`temporal`): o teste está no futuro em relação ao treino.

Cada dataset tem um só tipo, então os grupos são **independentes**: linha "k grupos independentes" do mapa.
- **ANOVA de um fator** + **η²**; pressupostos: Shapiro nos resíduos e razão s_max/s_min (regra prática:
  < 2 para homocedasticidade).
- **Kruskal-Wallis** (não paramétrico); efeito: **A de Vargha-Delaney** para cada par (aula 08:
  A = P(X > Y) + 0,5·P(X = Y); 0,5 = sem diferença).
- **Pós-teste** (se a pergunta global rejeitar H0): Mann-Whitney + Holm.""")
code("""def vd_a(x, y):
    '''A de Vargha-Delaney: probabilidade de um valor de x superar um de y (empates contam meio).'''
    return stats.mannwhitneyu(x, y).statistic / (len(x) * len(y))

DIVISOES = ["random", "grouped", "temporal"]
grupos = [por_ds.loc[por_ds["divisao"] == g_, "Delta"].to_numpy() for g_ in DIVISOES]
an = stats.f_oneway(*grupos); kw = stats.kruskal(*grupos)
todos = np.concatenate(grupos)
ss_entre = sum(len(g_) * (g_.mean() - todos.mean())**2 for g_ in grupos)
eta2 = ss_entre / ((todos - todos.mean())**2).sum()
residuos = np.concatenate([g_ - g_.mean() for g_ in grupos])
sw_r = stats.shapiro(residuos)
dps = [g_.std(ddof=1) for g_ in grupos]
registra("14", "ANOVA de um fator: Δ por tipo de divisão", "exploratória", an.pvalue)
registra("14", "Kruskal-Wallis: Δ por tipo de divisão", "exploratória", kw.pvalue)
registra("14", "Shapiro nos resíduos da ANOVA", "pressuposto", sw_r.pvalue)

display(pd.DataFrame({"n": [len(g_) for g_ in grupos], "média Δ (%)": [g_.mean() for g_ in grupos],
                      "mediana Δ (%)": [np.median(g_) for g_ in grupos], "DP": dps}, index=DIVISOES).round(2))
print(f"ANOVA: F({len(grupos) - 1}; {len(todos) - len(grupos)}) = {an.statistic:.2f}, p = {an.pvalue:.3f}, η² = {eta2:.3f}")
print(f"Kruskal-Wallis: H = {kw.statistic:.2f}, p = {kw.pvalue:.3f}")
print(f"pressupostos: Shapiro resíduos p = {sw_r.pvalue:.1e}; s_max/s_min = {max(dps) / min(dps):.2f}")

pos14 = []
for (a, xa), (b, xb) in itertools.combinations(zip(DIVISOES, grupos), 2):
    pos14.append({"par": f"{a} × {b}", "A de Vargha-Delaney": vd_a(xa, xb),
                  "p Mann-Whitney": stats.mannwhitneyu(xa, xb).pvalue})
pos14 = pd.DataFrame(pos14); pos14["p Holm"] = multipletests(pos14["p Mann-Whitney"], method="holm")[1]
if min(kw.pvalue, an.pvalue) <= ALPHA:
    for _, l in pos14.iterrows():
        registra("14", f"Mann-Whitney {l['par']} (pós-teste)", "exploratória: pós-teste (Holm entre 3)", l["p Mann-Whitney"])
    print("Pós-teste (a pergunta global rejeitou H0):")
else:
    print("Pós-teste não executado (a pergunta global não rejeitou H0, passo 5 do roteiro). Só o efeito A, descritivo:")
display(pos14.style.format(precision=3).hide(axis="index"))
verifica("η² manual = SS_entre/SS_total = F·gl1/(F·gl1 + gl2)",
         np.isclose(eta2, an.statistic * 2 / (an.statistic * 2 + len(todos) - 3)))""")

md("""**Como ler:**
- As divisões **agrupadas** têm o maior ganho mediano (4,98%), as **aleatórias** ficam no meio (2,74%) e as
  **temporais** têm o menor (1,36%).
- **Kruskal-Wallis H = 8,07; p = 0,018** e ANOVA F(2; 139) = 4,05; p = 0,020: os dois rejeitam a igualdade.
  Como os resíduos não são normais e s_max/s_min = 2,00 (no limite da regra prática), o **Kruskal-Wallis é a
  leitura principal**.
- **η² = 0,055:** o tipo de divisão explica só ~5% da variação do ganho. Efeito pequeno.
- **Pós-teste:** nenhum par difere após Holm (menor p ajustado = 0,056). O teste global detecta alguma
  diferença, mas os grupos agrupado (n = 18) e temporal (n = 21) são pequenos demais para localizá-la com
  segurança. O A de Vargha-Delaney de 0,72 entre agrupada e temporal é o maior efeito: num par sorteado, o
  dataset agrupado tem ganho maior em 72% das vezes.
- **Cuidado (validade interna):** o tipo de divisão não foi sorteado, então vem junto com domínio, tamanho
  e tipo de problema. É associação, não causa.""")

# ---------------------------------------------------------------------------
md("""## 15. Exploratória: datasets pequenos × grandes (2 grupos independentes)

**Pergunta:** o ajuste ajuda mais quando há poucos dados? Dividimos os datasets pela **mediana do número de
instâncias** (regra fixada antes de olhar o resultado): metade "pequenos", metade "grandes". Cada dataset
está em um só grupo: linha "2 grupos independentes".
- **t de Welch** (não supõe variâncias iguais, aula 06) com IC95% da diferença;
- **Mann-Whitney** + **A de Vargha-Delaney**.""")
code("""mediana_inst = por_ds["instancias"].median()
peq = por_ds.loc[por_ds["instancias"] <= mediana_inst, "Delta"].to_numpy()
gra = por_ds.loc[por_ds["instancias"] > mediana_inst, "Delta"].to_numpy()
wl = stats.ttest_ind(peq, gra, equal_var=False)
ic_w = wl.confidence_interval(0.95)
mw15 = stats.mannwhitneyu(peq, gra)
A15 = vd_a(peq, gra)
registra("15", "Welch: Δ pequenos × grandes", "exploratória", wl.pvalue)
registra("15", "Mann-Whitney: Δ pequenos × grandes", "exploratória", mw15.pvalue)
print(f"mediana de instâncias = {mediana_inst:,.0f} | pequenos: n = {len(peq)}, grandes: n = {len(gra)}")
print(f"Δ médio: pequenos = {peq.mean():.2f}%, grandes = {gra.mean():.2f}% | medianas: {np.median(peq):.2f}% e {np.median(gra):.2f}%")
print(f"Welch: t({wl.df:.1f}) = {wl.statistic:.2f}, p = {wl.pvalue:.3f}, diferença = {peq.mean() - gra.mean():.2f} pp "
      f"[IC95% {ic_w.low:.2f}; {ic_w.high:.2f}]")
print(f"Mann-Whitney: U = {mw15.statistic:.0f}, p = {mw15.pvalue:.3f} | A de Vargha-Delaney = {A15:.2f}")
rho = stats.spearmanr(np.log10(por_ds["instancias"]), por_ds["Delta"])
print(f"(descritivo) correlação de postos entre log10(instâncias) e Δ: ρ = {rho.statistic:.2f}")
verifica("grupos pequenos e grandes somam 142", len(peq) + len(gra) == n)""")

md("""**Como ler:**
- Os datasets pequenos (até 4 724 instâncias) ganham um pouco mais (mediana 3,14% × 2,14%), mas **nenhum dos
  dois testes rejeita H0** (Welch p = 0,35; Mann-Whitney p = 0,11). A = 0,58 é um efeito pequeno.
- O IC95% da diferença vai de −0,85 a 2,38 pp: inclui zero, mas também diferenças de até ~2 pp. **Não
  rejeitar não prova que não há diferença** (aula 06): os dados são compatíveis com nenhuma diferença e com
  uma diferença pequena a favor dos pequenos.""")

# ---------------------------------------------------------------------------
md("""## 16. Quantos testes foram feitos?

O roteiro (Seção 9) pede que se relate **quantos testes** foram feitos. Só os 2 testes do **protocolo**
decidem a hipótese do artigo. Os exploratórios **não** têm correção entre seções (só dentro das seções 12,
13 e 14, com Holm) e devem ser lidos como descrição.""")
code("""tab_testes = pd.DataFrame(testes)
display(tab_testes.groupby("papel", sort=False).size().rename("nº de testes").to_frame())
print(f"Total de testes de hipótese executados: {len(tab_testes)}")
verifica("exatamente 2 testes sobre a hipótese do protocolo", tab_testes["papel"].str.startswith("protocolo").sum() == 2)""")

md("""**Como ler:** 62 testes no total, e só 2 decidem a hipótese do artigo. Dos exploratórios, 39 são
pós-testes ou comparações por modelo já corrigidos por Holm dentro da própria seção. **Exclusões:**
nenhum dataset nem resultado foi excluído (0 imputados, 142 de 142 com pares completos).""")

# ---------------------------------------------------------------------------
md("""## 17. Resumo da validação e números para o artigo

Se alguma checagem interna falhar, a célula abaixo **levanta erro** e a análise não deve ser usada.""")
code("""res_int = pd.DataFrame(internas)
with pd.option_context("display.max_colwidth", None, "display.max_rows", None):
    display(res_int)
print(f"{res_int['ok'].sum()}/{len(res_int)} checagens internas corretas.")
assert res_int["ok"].all(), "Checagem interna falhou: " + "; ".join(res_int.loc[~res_int["ok"], "checagem interna"])""")
code("""numeros = pd.DataFrame([
    ("Datasets (unidade de análise)", f"{n}"),
    ("Pares modelo × dataset", f"{len(por_dm)} (8 modelos)"),
    ("Δ médio [IC95%]", f"{media_d:.2f}% [{ic[0]:.2f}; {ic[1]:.2f}]"),
    ("Δ mediano (Q1; Q3)", f"{np.median(d):.2f}% ({np.percentile(d, 25):.2f}; {np.percentile(d, 75):.2f})"),
    ("Datasets com Δ > 0", f"{(d > 0).sum()}/{n}"),
    ("Wilcoxon pareado unilateral (principal)", f"W = {W:.0f}; p = {p_exato:.1e}"),
    ("t pareado unilateral (alternativo)", f"t({gl}) = {t_manual:.2f}; p = {t_um.pvalue:.1e}"),
    ("Tamanho de efeito", f"r bisserial = {r_b:.2f}; d_z = {dz:.2f}"),
    ("Menor d_z detectável (80% de poder)", f"{mde[n]:.2f} (n = 26 detectaria {mde[26]:.2f})"),
    ("Decisão (α = 0,05)", decisao(p_exato)),
], columns=["item", "valor"])
display(numeros.style.hide(axis="index"))""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
destino = Path(__file__).resolve().parent.parent / "analise.ipynb"
nbf.write(nb, destino)
print(f"{destino.name} gerado ({len(C)} células)")
