"""Gera o notebook validacao.ipynb.

Uso (na raiz do repositório):
    .venv/bin/python scripts/gerar_notebook.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace validacao.ipynb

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
md("""# Validação dos resultados — Biocomputação neuronal (MCEQ 12576, PUC-Campinas)

## Para que serve este notebook
Ele reexecuta **do zero**, a partir do CSV público, todos os números que aparecem no rascunho do
artigo (`atividade.docx`) e confere se batem. É também o **pacote de reprodutibilidade** exigido no
roteiro (Seção 8): quem clonar o repositório e rodar este notebook deve obter os mesmos números do artigo.

## Pergunta e hipóteses (do protocolo)
- **Pergunta:** a acurácia de classificação de dígitos obtida a partir de sinais **reais** de culturas
  neuronais humanas supera a de um **controle aleatorizado** (`Random`)?
- **Δ** = acurácia Real − acurácia Random, calculada **por chip** (média das sessões do chip).
- **H0:** μΔ ≤ 0  **H1:** μΔ > 0 (unilateral)  **α = 0,05**
- **Tipo de estudo:** reanálise **observacional** de resultados já publicados. Não houve sorteio feito por
  nós, então nenhuma afirmação é causal. A hipótese **não foi pré-registrada** antes de inspecionar a
  base, por isso o artigo a declara **exploratória**.

## Três níveis de análise (não misturar no artigo)
| Nível | O que é | Seções |
|---|---|---|
| **Protocolo** | Teste principal (Wilcoxon pareado) e alternativo (t pareado), efeito e IC, como escritos no protocolo | 5 a 8, 10 |
| **Demonstração de método** | O mapa de decisão da aula 08 aplicado aos mesmos dados, para mostrar o que muda quando se escolhe a linha errada. Não testa hipótese nova | 9 |
| **Exploratório** | Recortes que surgiram depois de olhar os dados (robustez, lotes, arquitetura). Vão para a subseção "Análises exploratórias" | 11 a 13 |

## Roteiro do notebook
| Seção | O que faz | Aula de referência |
|---|---|---|
| 0 | Configuração e funções de checagem | — |
| 1 | Carrega os dados brutos e confere a proveniência | — |
| 2 | Limpeza com regras declaradas | — |
| 3 | Agrega sessões por chip (unidade de análise) | 07 |
| 4 | Ficha da análise e mapa de decisão | 08 |
| 5 | Estatística descritiva (Tabela 1) | 04 |
| 6 | Pressupostos: normalidade das diferenças | 04, 07 |
| 7 | Teste principal: Wilcoxon pareado + r bisserial | 07, 08 |
| 8 | Teste alternativo paramétrico: t pareado, d_z, IC95%, permutação | 06, 07 |
| 9 | Comparativo: o mapa inteiro aplicado a Real × Random | 08 |
| 10 | Figura 1 | 04 |
| 11 | Exploratória: robustez às decisões de análise | — |
| 12 | Exploratória: lotes de gravação (Welch e Mann-Whitney) | 06, 08 |
| 13 | Exploratória: arquitetura (ANOVA e Kruskal-Wallis) | 08 |
| 14 | Quantos testes foram feitos | 06 |
| 15 | Resumo da validação | — |

**Base:** `file_names.csv` do repositório
[Cortical-Labs/handwritten-digit-neural-cultures](https://github.com/Cortical-Labs/handwritten-digit-neural-cultures),
associado a Loeffler et al. (2026, preprint bioRxiv). Licença **CC BY-NC 4.0**.""")

# ---------------------------------------------------------------------------
md("""## 0. Configuração

- Importa as bibliotecas: `pandas` (tabelas), `numpy` (contas), `scipy.stats` e `statsmodels` (testes) e
  `matplotlib` (gráficos). São as mesmas das aulas 06 a 08.
- Define os caminhos, o **α = 0,05** e a **semente 2026** (usada só onde há sorteio: bootstrap e permutação).

**Duas funções de checagem, com papéis diferentes:**

| Função | Pergunta que responde | Se falhar |
|---|---|---|
| `verifica(nome, condição)` | A análise está **internamente correta**? (dados íntegros, fórmula manual = SciPy, duas implementações do mesmo teste concordam) | O notebook **para com erro** na seção 15 |
| `confere(nome, obtido, citado, tol)` | O número **escrito no rascunho** é o valor recalculado, arredondado nas casas citadas? | Aparece como divergência a **corrigir no artigo** |

A tolerância de `confere` é sempre **meia unidade da última casa citada**: para um valor citado com 2
decimais, `tol = 0,005`. Para contagens, `tol = 0`. Assim a checagem não aceita um valor "quase igual":
aceita exatamente os valores que arredondam para o que está no texto.

`registra(...)` anota cada teste de hipótese executado, para a contagem da seção 14.""")
code("""from pathlib import Path
import hashlib
import itertools
import numpy as np
import pandas as pd
import scipy
import statsmodels
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
import matplotlib
import matplotlib.pyplot as plt

# Raiz do repositório: funciona tanto rodando da raiz quanto de uma subpasta
RAIZ = Path.cwd() if (Path.cwd() / "dados").exists() else Path.cwd().parent
BRUTO = RAIZ / "dados/cortical_labs/brutos/file_names.csv"
URL = "https://raw.githubusercontent.com/Cortical-Labs/handwritten-digit-neural-cultures/main/file_names.csv"
SHA256_ESPERADO = "c5e762bd1f51b47762c0f4ba377698ab5525cc56b6f86ee2c881a6b9b4f52d65"  # versão de 12/11/2026
ALPHA = 0.05      # nível de significância, fixado antes da análise
SEMENTE = 2026    # mesma convenção das aulas (default_rng(2026))

(RAIZ / "dados/cortical_labs/limpos").mkdir(parents=True, exist_ok=True)
(RAIZ / "figuras").mkdir(exist_ok=True)

internas, rascunho, testes = [], [], []

def verifica(nome, condicao):
    '''Checagem interna: a análise está correta e consistente?'''
    ok = bool(condicao)
    internas.append({"checagem interna": nome, "ok": ok})
    print(f"{'OK   ' if ok else 'FALHA'} {nome}")

def confere(nome, obtido, citado, tol):
    '''O valor citado no rascunho é o valor recalculado, arredondado? tol = meia unidade da última casa.'''
    ok = abs(obtido - citado) <= tol * (1 + 1e-9)
    rascunho.append({"item": nome, "rascunho": citado, "obtido": obtido, "ok": ok})
    print(f"{'OK      ' if ok else 'DIVERGE '} {nome}: obtido={obtido:.6g} | rascunho={citado:.6g}")

def registra(secao, teste, papel, p):
    '''Anota um teste de hipótese executado (para a contagem da seção 14).'''
    testes.append({"seção": secao, "teste": teste, "papel": papel, "p": float(p)})

def decisao(p):
    return "rejeita H0" if p <= ALPHA else "não rejeita H0"

print("python", __import__("sys").version.split()[0], "| scipy", scipy.__version__, "| statsmodels", statsmodels.__version__,
      "| pandas", pd.__version__, "| numpy", np.__version__, "| matplotlib", matplotlib.__version__)""")

# ---------------------------------------------------------------------------
md("""## 1. Dados brutos

**O que faz:** lê o CSV original, sem nenhuma edição manual. Se o arquivo não existir, baixa do GitHub.

**Proveniência:** o **SHA-256** é uma "impressão digital" do arquivo. Se a Cortical Labs alterar o CSV no
GitHub, o hash muda e a checagem interna falha. Assim fica registrado exatamente qual versão dos dados
usamos.

**Colunas que importam** (dicionário do README do repositório de origem):
| Coluna | O que o README de origem diz | Como usamos |
|---|---|---|
| `Chip ID` | Identificador do chip (matriz de microeletrodos) | Unidade de análise (bloco) |
| `Cell Type` | Arquitetura física **e** linhagem celular: `Organoid` = 3D, `PDMS` = rede modular, `Monolayer` = camada plana; `Hippo` = células hipocampais | Só nas exploratórias |
| `Num Spikes` | Total de disparos neuronais detectados na gravação | Regra de limpeza |
| `Real` | Acurácia de classificação na tarefa MNIST espaço-temporal | VD, condição Real |
| `Random` | Acurácia de controle com dados aleatorizados, usada como linha de base | VD, condição controle |
| `Date` | Data da gravação | Só nas exploratórias (lote) |

**Limite da documentação:** o README não diz **o que** é aleatorizado no controle (rótulos? disparos?) nem
como o decodificador foi validado. Isso está no preprint e entra em Ameaças (validade de construção).

As demais colunas (`Real with Stim`, `Real One Shot`, `Biased Decoder` etc.) têm no README descrições
idênticas ou genéricas. Como não dá para saber com segurança o que cada uma mede, elas **não são usadas**.
Isso também evita testes múltiplos.

**Como ler a saída:** 52 linhas e 15 colunas, com a contagem de sessões por tipo de cultura.""")
code("""if not BRUTO.exists():
    BRUTO.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request; urllib.request.urlretrieve(URL, BRUTO)

sha = hashlib.sha256(BRUTO.read_bytes()).hexdigest()
print("SHA-256:", sha)
verifica("SHA-256 do CSV igual ao da versão analisada", sha == SHA256_ESPERADO)

bruto = pd.read_csv(BRUTO)
USADAS = ["Chip ID", "Date", "Cell Type", "Num Spikes", "Real", "Random"]
print("dimensões (linhas, colunas):", bruto.shape)
verifica("todas as colunas usadas existem no CSV", set(USADAS) <= set(bruto.columns))
verifica("nenhuma gravação duplicada (mesmo chip e mesma data)", not bruto.duplicated(["Chip ID", "Date"]).any())
verifica("Real e Random são proporções entre 0 e 1", bruto[["Real", "Random"]].stack().between(0, 1).all())
verifica("Real e Random têm 3 casas decimais na fonte",
         np.allclose(bruto[["Real", "Random"]] * 1000, (bruto[["Real", "Random"]] * 1000).round(), atol=1e-9))
confere("linhas no CSV", len(bruto), 52, 0)
bruto["Cell Type"].value_counts()""")

# ---------------------------------------------------------------------------
md("""## 2. Limpeza (regras declaradas no Método)

**Regras**, todas relatadas no artigo:
1. **Remover os controles sem neurônios** — `SDK Random Spikes` (3 sessões, spikes simulados por software)
   e `Saline` (3 sessões, só solução salina). Eles não são culturas biológicas, então não entram na
   comparação. Na seção 11 eles são usados para checar se o decodificador fica no acaso sem neurônios.
2. **Remover sessões com `Num Spikes < 500`** — o rascunho atribui esse limite mínimo de atividade ao
   artigo de origem. Apenas 1 sessão cai aqui (469 spikes). **Consequência:** essa era a única sessão do
   chip `MCS_1_43609_00001`, então o chip inteiro sai e os chips biológicos passam de 27 para 26. A seção
   11 mostra que mantê-lo não muda a conclusão.

**Conversão:** `Real` e `Random` vêm como proporção com 3 casas (0,353) e passam para **percentual** com
1 casa (35,3%). O `round(1)` não descarta informação: ele só remove o ruído de ponto flutuante da
multiplicação (0,393 × 100 vira 39,300000000000004 no computador). Esse cuidado importa para os **empates**
do Wilcoxon (seção 7).

**Cuidado com ausentes:** `NaN < 500` é falso em Python, então uma sessão biológica sem contagem de spikes
passaria pela regra 2 sem ninguém perceber. A checagem abaixo garante que só os controles `Saline` têm
`Num Spikes` ausente.

**Saída gravada:** `dados/cortical_labs/limpos/sessoes_limpas.csv` (só as colunas usadas; `Real` e `Random` em %).

**Como ler a saída:** 6 controles e 1 sessão de baixa atividade removidos, sobrando **45 sessões de 26 chips**.""")
code("""CONTROLES = ["SDK Random Spikes", "Saline"]
LIMITE_SPIKES = 500

eh_controle = bruto["Cell Type"].isin(CONTROLES)                             # regra 1
poucos_spikes = ~eh_controle & (bruto["Num Spikes"] < LIMITE_SPIKES)         # regra 2
bio = bruto.loc[~eh_controle]

verifica("sessões biológicas sem valor ausente nas colunas usadas", bio[USADAS].notna().all().all())
verifica("Num Spikes ausente só aparece em controles", not (bruto["Num Spikes"].isna() & ~eh_controle).any())

print("controles removidos:", eh_controle.sum())
print("sessões < 500 spikes removidas:", poucos_spikes.sum())
display(bruto.loc[poucos_spikes, ["Chip ID", "Cell Type", "Num Spikes", "Real", "Random"]])

limpo = bruto.loc[~eh_controle & ~poucos_spikes, ["Sys-ID"] + USADAS].copy()
limpo[["Real", "Random"]] = (limpo[["Real", "Random"]] * 100).round(1)        # proporção -> %
limpo["Num Spikes"] = limpo["Num Spikes"].astype(int)
limpo.to_csv(RAIZ / "dados/cortical_labs/limpos/sessoes_limpas.csv", index=False)

chips_perdidos = sorted(set(bio["Chip ID"]) - set(limpo["Chip ID"]))
print("chips biológicos antes da regra 2:", bio["Chip ID"].nunique(), "| chips que saem por inteiro:", chips_perdidos)

confere("controles excluídos", eh_controle.sum(), 6, 0)
confere("sessões <500 excluídas", poucos_spikes.sum(), 1, 0)
confere("sessões biológicas", len(limpo), 45, 0)
confere("chips únicos", limpo["Chip ID"].nunique(), 26, 0)
verifica("excluídas + mantidas = 52 linhas", eh_controle.sum() + poucos_spikes.sum() + len(limpo) == len(bruto))""")

md("""**Observação sobre a fonte (não afeta a análise).** Duas gravações de chips e datas diferentes têm
exatamente o mesmo `Num Spikes` (383128). Pode ser coincidência ou erro de preenchimento na tabela
original. Como `Num Spikes` só é usado na regra dos 500 e os dois valores estão muito acima do limite,
nada muda. Fica registrado por transparência.""")
code("""repetidos = bio[bio["Num Spikes"].duplicated(keep=False)]
display(repetidos[["Sys-ID", "Chip ID", "Date", "Cell Type", "Num Spikes", "Real", "Random"]])""")

# ---------------------------------------------------------------------------
md("""## 3. Agregação por chip (unidade de análise)

**Problema:** alguns chips foram gravados várias vezes (até 4 sessões). Se cada sessão contasse como uma
observação independente, os chips mais gravados pesariam mais e o *n* ficaria inflado (45 em vez de 26).
Isso se chama **pseudorreplicação**.

**Solução:** a **unidade de análise é o chip**. Para cada chip calculamos a média de `Real` e de `Random`
entre as suas sessões, e a diferença **`Dif` = Real − Random**.

**Desenho:** cada chip tem as duas condições (Real e Random), então o desenho é **pareado**. Cada chip é
um **bloco**, como os *runners* da aula 07. A análise usa as **diferenças dentro do chip**.

**Arredondamento a 6 casas:** a média de 2, 3 ou 4 sessões gera ruído de ponto flutuante na 14ª casa
(22,699999999999996 em vez de 22,7). Dois chips com a mesma diferença deixariam de ser reconhecidos como
empatados. Arredondar a 6 casas remove o ruído sem fundir valores realmente distintos: a menor distância
possível entre duas médias diferentes é 0,1/12 ≈ 0,008. A checagem abaixo confirma que o número de valores
distintos não depende da casa escolhida.

**Metadados descritivos** (usados **só** nas análises exploratórias):
- `arquitetura`: PDMS, Monolayer ou Organoid (o `Cell Type` sem o sufixo de linhagem);
- `hipocampal`: se o `Cell Type` traz `(Hippo)`;
- `lote`: nov–dez/2024 ou mar/2025, pela data da gravação.

**Saída gravada:** `dados/cortical_labs/limpos/por_chip.csv`.

**Como ler a saída:** nenhum chip mistura tipos de cultura nem lotes; 16 chips têm 1 sessão e 10 chips têm
de 2 a 4. A tabela mostra os 5 chips com menor diferença.""")
code("""limpo["lote"] = np.where(limpo["Date"].str[:4] == "2025", "mar/2025", "nov–dez/2024")
LOTES = ["nov–dez/2024", "mar/2025"]

por_chip = (limpo.groupby("Chip ID")
            .agg(Real=("Real", "mean"), Random=("Random", "mean"),
                 sessoes=("Real", "size"), tipo=("Cell Type", "first"), lote=("lote", "first"))
            .reset_index())
por_chip[["Real", "Random"]] = por_chip[["Real", "Random"]].round(6)
por_chip["Dif"] = (por_chip["Real"] - por_chip["Random"]).round(6)   # Δ por chip, em pontos percentuais (pp)
por_chip["arquitetura"] = por_chip["tipo"].str.replace(" (Hippo)", "", regex=False)
por_chip["hipocampal"] = por_chip["tipo"].str.contains("Hippo", regex=False)
por_chip.to_csv(RAIZ / "dados/cortical_labs/limpos/por_chip.csv", index=False)

d = por_chip["Dif"].to_numpy()     # vetor das 26 diferenças: é com ele que todos os testes pareados trabalham
n = len(d)

verifica("26 chips, somando 45 sessões", n == 26 and por_chip["sessoes"].sum() == 45)
verifica("nenhum chip tem mais de um tipo de cultura", (limpo.groupby("Chip ID")["Cell Type"].nunique() == 1).all())
verifica("nenhum chip tem sessões em mais de um lote", (limpo.groupby("Chip ID")["lote"].nunique() == 1).all())
verifica("lote coincide com o sufixo do Chip ID (_00001 = 2024, _00002 = 2025)",
         (por_chip["Chip ID"].str.endswith("_00002") == (por_chip["lote"] == "mar/2025")).all())
verifica("todo chip tem as duas condições (desenho pareado completo)", por_chip[["Real", "Random"]].notna().all().all())
verifica("valores distintos de Dif não dependem da casa de arredondamento (4 a 10)",
         len({len(np.unique((por_chip["Real"] - por_chip["Random"]).round(k))) for k in range(4, 11)}) == 1)

print(por_chip["sessoes"].value_counts().sort_index().rename("chips por nº de sessões"))
por_chip.sort_values("Dif").head()""")

# ---------------------------------------------------------------------------
md("""## 4. Ficha da análise e mapa de decisão (aula 08)

A aula 08 resume a escolha do teste em um **mapa**: o **desenho** escolhe a linha, e os **pressupostos**
escolhem a coluna.

| Desenho | Paramétrico | Não paramétrico | Efeito a relatar |
|---|---|---|---|
| 2 grupos independentes | t de Welch | Mann-Whitney | d de Cohen ou diferença com IC; A de Vargha-Delaney |
| **2 pareados** | **t pareado** | **Wilcoxon** | **d_z ou diferença com IC; r bisserial** |
| k grupos independentes | ANOVA de um fator | Kruskal-Wallis | η²; A para cada par |
| k tratamentos em blocos | ANOVA em blocos | Friedman | η²; W de Kendall |

**Roteiro de 6 passos aplicado à hipótese do protocolo:**
1. **Quantos tratamentos?** Dois: Real e Random (k = 2).
2. **Independentes ou blocos?** A mesma unidade (chip) tem as duas condições, então é **pareado**.
3. **Linha do mapa:** 2 pareados. Principal = **Wilcoxon**; alternativo = **t pareado**. Os dois já estavam
   no protocolo.
4. **Pressupostos:** normalidade das diferenças (seção 6).
5. **Pós-teste:** não se aplica, porque k = 2.
6. **Relato:** p-valor, efeito, IC e gráfico, na unidade original (pp).

**Ficha da análise** (modelo do slide "Da base ao teste"):
| Campo | Resposta da equipe |
|---|---|
| Desenho experimental e nº de tratamentos | Pareado (bloco = chip); 2 tratamentos: Real e Random |
| Unidade de análise e repetições | Chip; n = 26 pares (45 sessões agregadas pela média) |
| Teste principal e α | Wilcoxon pareado unilateral; α = 0,05 |
| Teste alternativo | t pareado unilateral (paramétrico), relatado separadamente |
| Comparação dos pares (se k ≥ 3) | Não se aplica (k = 2) |
| Tamanho de efeito e IC ou gráfico | d_z de Cohen e r bisserial; IC95% da diferença média; gráfico de pares |

**Por que Kruskal-Wallis não é o teste desta hipótese.** Kruskal-Wallis está na linha de **k grupos
independentes**. Real e Random são medidos **no mesmo chip**, então usá-lo aqui ignoraria os blocos. É o
erro do Exercício 2(d) da aula 08. A seção 9 roda essa análise errada de propósito, para comparar. O uso
**correto** de ANOVA e Kruskal-Wallis nesta base aparece na seção 13, onde a pergunta (exploratória)
compara **três arquiteturas**, e cada chip pertence a uma só.

**Onde cada linha do mapa aparece neste notebook:**
| Linha do mapa | Pergunta | Status | Seção |
|---|---|---|---|
| 2 pareados | Real supera Random? | **Protocolo** | 7 e 8 |
| 2 grupos independentes | Δ difere entre os dois lotes de gravação? | Exploratória | 12 |
| k grupos independentes | Δ difere entre as três arquiteturas? | Exploratória | 13 |
| k tratamentos em blocos | Não há pergunta legítima na base: as outras colunas de acurácia não têm definição clara no README | Só demonstração com k = 2 | 9 |""")

# ---------------------------------------------------------------------------
md("""## 5. Estatística descritiva (Tabela 1 do artigo)

**O que faz:** resume as 26 médias por chip, para Real, Random e para a diferença. Além de média e desvio
padrão, traz mediana, quartis e coeficiente de variação, porque a aula 04 pede **mediana + dispersão +
forma**, e não só a média.

**Unidades:** Real e Random em **%** (acurácia). Desvios e diferenças em **pp** (pontos percentuais).
Uma diferença de 30% para 40% é de 10 pp.

**Como ler:**
- **Acaso** com 10 dígitos é 10%. O controle Random fica perto disso (~11,5%) e com pouca dispersão.
- **Real** tem média ~44% e dispersão bem maior entre chips (DP ~10 pp).
- **Todos os 26 chips** têm Real > Random. A menor diferença é 18,7 pp.
- Na linha `Dif`, a média (32,6) é maior que a mediana (27,4). É um primeiro sinal de **assimetria**,
  investigada na próxima seção.""")
code("""desc = por_chip[["Real", "Random", "Dif"]].agg(
    ["count", "mean", "std", "median", lambda s: s.quantile(.25), lambda s: s.quantile(.75), "min", "max"]).T
desc.columns = ["n", "média", "DP", "mediana", "Q1", "Q3", "mín", "máx"]
desc["IQR"] = desc["Q3"] - desc["Q1"]
desc["CV (%)"] = 100 * desc["DP"] / desc["média"]
display(desc.round(2))

confere("média Real (%)", desc.loc["Real", "média"], 44.07, 0.005)
confere("DP Real (pp)", desc.loc["Real", "DP"], 10.32, 0.005)
confere("média Random (%)", desc.loc["Random", "média"], 11.47, 0.005)
confere("DP Random (pp)", desc.loc["Random", "DP"], 1.04, 0.005)
confere("chips com Real > Random", (d > 0).sum(), 26, 0)""")

# ---------------------------------------------------------------------------
md("""## 6. Pressupostos: as diferenças são normais?

**Por que importa:** o **t pareado** supõe que as diferenças por chip têm distribuição aproximadamente
normal. Quando isso falha (assimetria ou outliers), as aulas 07 e 08 recomendam o **Wilcoxon pareado**, que
trabalha com os **postos** (a ordem) das diferenças em vez dos valores.

**O que faz:**
- **Shapiro-Wilk:** testa H0 = "as diferenças são normais". Um *p* pequeno indica normalidade violada.
- **Assimetria (skew):** 0 é simétrico; valores positivos indicam cauda para a direita.
- **Regra de Tukey (aula 04):** aponta outliers fora de Q1 − 1,5·IQR e Q3 + 1,5·IQR.
- **Histograma** e **gráfico Q-Q:** se os pontos seguem a reta, a distribuição é normal.

**Como ler:** Shapiro p ≈ 0,0005 < 0,05, então a **normalidade foi violada**. Não há outlier isolado pela
regra de Tukey: o problema não é um ponto extremo, é a **forma**. O histograma mostra que as diferenças
formam **dois grupos** (~19–33 pp e ~43–57 pp); isso é investigado na seção 12.

**Consequência para a escolha do teste:** pareado com normalidade violada leva ao Wilcoxon, que é o teste
principal do protocolo. O t pareado continua sendo relatado como alternativo, como pede a aula 08 ("relate
os dois resultados, mesmo se discordarem").""")
code("""sw = stats.shapiro(d)
registra("6", "Shapiro-Wilk nas diferenças", "pressuposto", sw.pvalue)
q1, q3 = np.percentile(d, [25, 75]); iqr = q3 - q1
fora = d[(d < q1 - 1.5 * iqr) | (d > q3 + 1.5 * iqr)]
print(f"Shapiro-Wilk nas diferenças: W = {sw.statistic:.3f}, p = {sw.pvalue:.4f}  ->  "
      f"{'normalidade violada' if sw.pvalue <= ALPHA else 'normalidade não rejeitada'}")
print(f"assimetria = {stats.skew(d):.2f}")
print(f"regra de Tukey: limites [{q1 - 1.5 * iqr:.1f}; {q3 + 1.5 * iqr:.1f}] pp -> {len(fora)} outlier(s)")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
ax[0].hist(d, bins=10, edgecolor="k")
ax[0].set_xlabel("Real − Random (pp)"); ax[0].set_ylabel("chips"); ax[0].set_title("Histograma das diferenças")
stats.probplot(d, plot=ax[1]); ax[1].set_title("Q-Q das diferenças")
ax[1].set_xlabel("Quantis teóricos (normal)"); ax[1].set_ylabel("Diferenças observadas (pp)")
plt.tight_layout(); plt.show()""")

# ---------------------------------------------------------------------------
md("""## 7. Teste principal: Wilcoxon pareado unilateral

**Por que este teste:** o desenho é **pareado** e as diferenças **não são normais** (seção 6). É a linha
"2 pareados", coluna não paramétrica, do mapa. É **unilateral** (`alternative="greater"`) porque H1 é
Real > Random.

**Como funciona:** ordena as diferenças |Δ| do menor para o maior e dá postos 1, 2, …, 26. Diferenças
empatadas recebem a média dos postos. **W** é a soma dos postos das diferenças **positivas**. Se H0 fosse
verdadeira, cada diferença teria a mesma chance de ser positiva ou negativa, e W ficaria perto de 175,5
(metade do máximo, 351).

**O que o teste compara:** postos comparam **posições**, não médias (aula 08). A H0 do protocolo está
escrita com μΔ, que é a notação da disciplina; o Wilcoxon testa, a rigor, se as diferenças estão centradas
em zero. A média entra pelo t pareado e pelo IC (seção 8).

**Dois jeitos de obter o p-valor, e por que mostramos os dois:**
- **Exato (permutação dos sinais):** sob H0, cada um dos 2²⁶ padrões de sinais é igualmente provável. O
  p-valor é a fração de padrões com W ≥ observado. A função `wilcoxon_exato` conta isso sem aproximação e
  **continua válida com empates**, porque usa os postos realmente observados. Como as 26 diferenças são
  positivas, só 1 padrão em 2²⁶ chega a W = 351: p = 1/2²⁶ ≈ 1,5×10⁻⁸.
- **Aproximação normal (assintótico):** é o que o SciPy usa por padrão quando há empates e n > 13. Dá
  p ≈ 4,14×10⁻⁶. É **conservadora** aqui: a normal descreve mal a ponta extrema da distribuição.

**Armadilha encontrada na revisão.** Há **três** pares de chips empatados (22,7; 26,8; 30,7 pp). Sem o
arredondamento da seção 3, o ruído de ponto flutuante desfazia parte desses empates, e o SciPy escolhia
um método ou outro conforme a forma de passar os dados. Por isso este notebook (i) arredonda as
diferenças, (ii) passa o vetor `d` já calculado e (iii) declara o método explicitamente, sem depender do
`method="auto"`.

**O que escrever no artigo:** *"W = 351; p < 0,001"*. Os dois p-valores levam à mesma decisão, e nenhum
deles deve ser lido com 3 algarismos de precisão. O rascunho traz p = 0,00000415, que **não** é o
arredondamento correto do valor assintótico (4,14×10⁻⁶): a checagem abaixo acusa essa divergência.

**Tamanho de efeito do Wilcoxon (aula 08): r bisserial.** É (soma dos postos positivos − soma dos
negativos) / soma total. Vai de −1 a +1. Aqui r = 1,00, o **teto**: todos os chips favorecem Real. Por
estar no teto, r diz que o efeito é consistente, mas não diz o tamanho; para isso servem a diferença em pp
e o d_z (seção 8).""")
code("""def wilcoxon_exato(dif):
    '''Wilcoxon pareado unilateral (H1: diferenças > 0) com p-valor exato por permutação dos sinais.

    Conta, entre os 2^n padrões de sinais igualmente prováveis sob H0, quantos dão soma de postos
    positivos >= a observada. Usa os postos médios observados, então vale com empates.
    '''
    dif = np.asarray(dif, dtype=float)
    dif = dif[dif != 0]                                   # zeros saem, como no método de Wilcoxon
    postos2 = np.rint(2 * stats.rankdata(np.abs(dif))).astype(int)   # dobro dos postos: inteiros
    w2 = int(postos2[dif > 0].sum()); total = int(postos2.sum())
    contagem = np.zeros(total + 1); contagem[0] = 1       # contagem[s] = nº de padrões com soma s
    for k in postos2:
        contagem[k:] = contagem[k:] + contagem[:total + 1 - k]
    return w2 / 2, contagem[w2:].sum() / contagem.sum()

def r_bisserial(dif):
    '''Tamanho de efeito do Wilcoxon (apêndice da aula 08).'''
    dif = np.asarray(dif, dtype=float); r = stats.rankdata(np.abs(dif))
    zeros = r[dif == 0].sum() / 2
    mais, menos = r[dif > 0].sum() + zeros, r[dif < 0].sum() + zeros
    return (mais - menos) / (mais + menos)

# A função exata confere com o SciPy? (a) sem empates; (b) com empates, contra a enumeração completa
teste_a = np.unique(d)[:10] - 28.123                     # valores distintos: sem empates
teste_b = np.sort(d)[:12] - 25                            # contém os empates 22,7 e 26,8
ref_a = stats.wilcoxon(teste_a, alternative="greater", method="exact")
ref_b = stats.wilcoxon(teste_b, alternative="greater", method=stats.PermutationMethod(n_resamples=2**12))
verifica("wilcoxon_exato = SciPy exato (amostra sem empates)", np.isclose(wilcoxon_exato(teste_a)[1], ref_a.pvalue))
verifica("wilcoxon_exato = SciPy por enumeração (amostra com empates)", np.isclose(wilcoxon_exato(teste_b)[1], ref_b.pvalue))

W, p_exato = wilcoxon_exato(d)
w_assint = stats.wilcoxon(d, alternative="greater", method="asymptotic", correction=False)
p_sinais = stats.binomtest(int((d > 0).sum()), n, 0.5, alternative="greater").pvalue
r_b = r_bisserial(d)
valores, contagens = np.unique(np.abs(d), return_counts=True)

print(f"n = {n} chips (pares) | empates em |Δ|: {valores[contagens > 1].tolist()} pp")
print(f"W (soma dos postos positivos) = {W:.0f}  (máximo possível = n(n+1)/2 = {n * (n + 1) // 2})")
print(f"p exato (permutação dos sinais) = {p_exato:.3e}   (1/2^26 = {1 / 2**26:.3e})")
print(f"p assintótico (aprox. normal)   = {w_assint.pvalue:.3e}   (z = {w_assint.zstatistic:.2f})")
print(f"r bisserial = {r_b:.2f}")
print(f"Decisão (α = {ALPHA}): {decisao(p_exato)} pelo exato; {decisao(w_assint.pvalue)} pelo assintótico")

registra("7", "Wilcoxon pareado unilateral", "protocolo: principal", p_exato)
verifica("W do SciPy = W da função exata", w_assint.statistic == W)
verifica("todas as diferenças positivas, logo W é o máximo n(n+1)/2", W == n * (n + 1) / 2)
verifica("p exato = 1/2^26 = p do teste dos sinais", np.isclose(p_exato, 2.0**-n) and np.isclose(p_exato, p_sinais))
verifica("p assintótico é mais conservador que o exato", w_assint.pvalue > p_exato)
confere("W de Wilcoxon", W, 351, 0)
confere("p assintótico citado no rascunho", w_assint.pvalue, 4.15e-6, 0.005e-6)""")

# ---------------------------------------------------------------------------
md("""## 8. Teste alternativo paramétrico: t pareado, d_z e IC95%

**Por que rodar:** o protocolo definiu o t pareado como teste **alternativo**, para ver se a conclusão
depende da escolha do teste. Ele é relatado **separadamente** e **não substitui** o Wilcoxon. Trocar de
teste depois de ver o p-valor seria p-hacking (aulas 06 e 08).

**Fórmulas** (formulário da aula 07, teste pareado), calculadas à mão e conferidas com o SciPy:
- Diferença média: d̄ = média de Δ. Desvio das diferenças: s_d. Erro padrão: EP = s_d / √n
- **t** = d̄ / EP, com gl = n − 1 = 25
- **IC95%** = d̄ ± t₀,₀₂₅;₂₅ × EP, com t crítico de 2,060 (IC é sempre bilateral)
- **d_z de Cohen** = d̄ / s_d. Referências de Cohen: 0,2 pequeno, 0,5 médio, 0,8 grande.

**Como ler:**
- t(25) = 14,91, p ≈ 3×10⁻¹⁴. **Os dois testes concordam: rejeita-se H0.** No artigo, "p < 0,001".
- Em média, a acurácia Real supera o controle em **32,6 pp**, com IC95% de **28,1 a 37,1 pp**.
- **d_z = 2,92** é um efeito muito grande: a diferença média equivale a quase 3 desvios padrão das
  diferenças.

**O IC vale mesmo sem normalidade?** O IC pelo t supõe diferenças normais, e essa suposição falhou. Para
checar, o código calcula um **IC por bootstrap** (reamostra os 26 chips com reposição, 9 999 vezes,
semente 2026), que não supõe normalidade. Ele dá praticamente o mesmo intervalo. O IC do artigo continua
sendo o do protocolo (t de Student); o bootstrap é só uma verificação de robustez.

**Teste de permutação (aula 06), versão pareada.** Sob H0, o sinal de cada diferença é arbitrário.
Sorteamos os sinais 100 000 vezes e contamos quantas vezes a média sorteada alcança a observada: nenhuma.
Não poderia ser diferente: como todas as diferenças são positivas, só o padrão "todos positivos" (1 em
2²⁶) chega lá. É o mesmo p exato da seção 7, obtido por outro caminho.

**Ressalva sobre a média.** A diferença média (32,6 pp) cai **entre** os dois grupos do histograma e não
descreve bem nenhum deles (seção 12). Ela responde à pergunta do protocolo, mas não é um "valor típico".""")
code("""media_d, dp_d = d.mean(), d.std(ddof=1)        # ddof=1: desvio padrão amostral (divide por n-1)
ep = dp_d / np.sqrt(n)                          # erro padrão da diferença média
t_manual = media_d / ep
gl = n - 1
p_t_manual = stats.t.sf(t_manual, gl)           # unilateral: área à direita de t
tcrit = stats.t.ppf(0.975, gl)                  # t crítico bilateral 95%
ic = (media_d - tcrit * ep, media_d + tcrit * ep)
dz = media_d / dp_d                             # d_z de Cohen (pareado)

t_par = stats.ttest_rel(por_chip["Real"], por_chip["Random"], alternative="greater")
ic_scipy = stats.ttest_rel(por_chip["Real"], por_chip["Random"]).confidence_interval(0.95)
registra("8", "t pareado unilateral", "protocolo: alternativo", t_par.pvalue)

print(f"diferença média = {media_d:.2f} pp | DP = {dp_d:.2f} | EP = {ep:.2f} | t_crit = {tcrit:.3f}")
print(f"t pareado: t = {t_manual:.2f}, gl = {gl}, p = {t_par.pvalue:.2e}  ->  {decisao(t_par.pvalue)}")
print(f"IC95% (t de Student) = [{ic[0]:.2f}; {ic[1]:.2f}] pp | d_z = {dz:.2f}")

boot = stats.bootstrap((d,), np.mean, n_resamples=9999, confidence_level=0.95, method="BCa",
                       rng=np.random.default_rng(SEMENTE))
print(f"IC95% (bootstrap BCa, sem supor normalidade) = [{boot.confidence_interval.low:.2f}; {boot.confidence_interval.high:.2f}] pp")

rng = np.random.default_rng(SEMENTE)
N_PERM = 100_000
medias_perm = (rng.choice([-1.0, 1.0], size=(N_PERM, n)) * d).mean(axis=1)
n_extremos = int((medias_perm >= media_d - 1e-12).sum())
print(f"permutação dos sinais: {n_extremos} de {N_PERM} sorteios com média >= {media_d:.2f} pp "
      f"(p estimado <= {(n_extremos + 1) / (N_PERM + 1):.0e}; valor exato = 1/2^26 = {2.0**-n:.1e})")

verifica("t manual (fórmula da aula 07) = SciPy", np.isclose(t_manual, t_par.statistic) and t_par.df == gl)
verifica("p do t manual = SciPy", np.isclose(p_t_manual, t_par.pvalue))
verifica("IC95% manual = SciPy", np.allclose(ic, [ic_scipy.low, ic_scipy.high]))
verifica("d_z = t / raiz(n)", np.isclose(dz, t_manual / np.sqrt(n)))
verifica("IC por bootstrap difere do IC pelo t em menos de 1 pp em cada limite",
         abs(boot.confidence_interval.low - ic[0]) < 1 and abs(boot.confidence_interval.high - ic[1]) < 1)
verifica("Wilcoxon e t pareado levam à mesma decisão", decisao(p_exato) == decisao(t_par.pvalue) == decisao(w_assint.pvalue))
confere("diferença média (pp)", media_d, 32.60, 0.005)
confere("IC95% inferior", ic[0], 28.10, 0.005)
confere("IC95% superior", ic[1], 37.10, 0.005)
confere("d_z de Cohen", dz, 2.92, 0.005)""")

# ---------------------------------------------------------------------------
md("""## 9. Comparativo: o mapa de decisão inteiro aplicado a Real × Random

> **Demonstração de método, não teste de hipótese nova.** Os mesmos 26 pares são analisados pelas quatro
> linhas do mapa da aula 08. Só a linha "2 pareados" corresponde ao desenho; as outras entram para mostrar
> o que acontece quando se escolhe a linha errada, como nos Exercícios 1(d) da aula 07 e 2(d) da aula 08.
> Nenhum destes resultados extras vai para o artigo como evidência.

**O que cada linha faz com os dados:**
| Linha | Testes | O que ignora |
|---|---|---|
| 2 independentes | Welch, Mann-Whitney | O pareamento: trata Real e Random como chips diferentes |
| **2 pareados** | **t pareado, Wilcoxon** | **Nada: é o desenho real** |
| k independentes (k = 2) | ANOVA de um fator, Kruskal-Wallis | O pareamento. Com k = 2, a ANOVA equivale ao t de Student (F = t²) e o Kruskal-Wallis equivale ao Mann-Whitney bilateral |
| k em blocos (k = 2) | ANOVA em blocos, teste dos sinais | Nada. Com k = 2, a ANOVA em blocos equivale ao t pareado (F = t²) e o Friedman se reduz ao teste dos sinais |

O SciPy exige k ≥ 3 no `friedmanchisquare`, por isso a última linha usa o teste dos sinais, que é o caso
k = 2 do Friedman. ANOVA e Kruskal-Wallis testam "há diferença" (bilateral), sem direção.

**Como ler a tabela:**
- **Todos rejeitam H0.** O efeito é tão grande (nenhum chip tem Real abaixo de qualquer Random) que nem a
  análise errada o esconde. Nos exemplos das aulas, ignorar os blocos transformava p = 0,0001 em p = 0,22;
  aqui isso não acontece.
- **Então o pareamento não importa?** Importa para a **validade**, não para o poder. As duas medidas saem
  da **mesma gravação**; tratá-las como independentes violaria o pressuposto de independência (aula 08:
  "o que não muda: exige independência entre amostras").
- **Achado honesto:** aqui o pareamento **não reduz** o erro padrão. Na aula 07, subtrair dentro do bloco
  cancelava a variação entre *runners*. Nesta base, o EP pareado (2,19) é até um pouco **maior** que o de
  Welch (2,03), porque Real e Random têm correlação **negativa** entre chips (r = −0,77). Essa
  correlação vem sobretudo dos lotes (seção 12): o lote com Real mais alto tem Random mais baixo. Dentro
  dos lotes ela não tem sinal consistente (+0,44 e −0,57). É a situação "variação entre blocos
  desprezível" das diretrizes da aula 07: o controle Random é quase constante, então não há ruído de
  bloco para cancelar.""")
code("""R, Q = por_chip["Real"].to_numpy(), por_chip["Random"].to_numpy()

welch = stats.ttest_ind(R, Q, equal_var=False, alternative="greater")
mw = stats.mannwhitneyu(R, Q, alternative="greater")
anova2 = stats.f_oneway(R, Q)
kw2 = stats.kruskal(R, Q)
longo = (por_chip.rename(columns={"Chip ID": "chip"})
         .melt(id_vars="chip", value_vars=["Real", "Random"], var_name="condicao", value_name="acuracia"))
tab_blocos = anova_lm(ols("acuracia ~ C(condicao) + C(chip)", data=longo).fit(), typ=2)
f_blocos, p_blocos = tab_blocos.loc["C(condicao)", ["F", "PR(>F)"]]

mapa = pd.DataFrame([
    ("2 independentes", "t de Welch", "paramétrico", "não", f"t({welch.df:.1f}) = {welch.statistic:.2f}", welch.pvalue),
    ("2 independentes", "Mann-Whitney", "não paramétrico", "não", f"U = {mw.statistic:.0f}", mw.pvalue),
    ("2 pareados", "t pareado  [alternativo do protocolo]", "paramétrico", "SIM", f"t({gl}) = {t_par.statistic:.2f}", t_par.pvalue),
    ("2 pareados", "Wilcoxon  [principal do protocolo]", "não paramétrico", "SIM", f"W = {W:.0f}", p_exato),
    ("k independentes (k=2)", "ANOVA de um fator", "paramétrico", "não", f"F(1; {2 * n - 2}) = {anova2.statistic:.1f}", anova2.pvalue),
    ("k independentes (k=2)", "Kruskal-Wallis", "não paramétrico", "não", f"H = {kw2.statistic:.2f}", kw2.pvalue),
    ("k em blocos (k=2)", "ANOVA em blocos", "paramétrico", "SIM", f"F(1; {gl}) = {f_blocos:.1f}", p_blocos),
    ("k em blocos (k=2)", "teste dos sinais (Friedman com k=2)", "não paramétrico", "SIM", f"{(d > 0).sum()}/{n} positivos", p_sinais),
], columns=["linha do mapa", "teste", "tipo", "respeita o pareamento?", "estatística", "p"])
mapa["decisão (α=0,05)"] = mapa["p"].map(decisao)
for _, linha in mapa.iterrows():
    if "protocolo" not in linha["teste"]:
        registra("9", linha["teste"] + " em Real × Random", "demonstração do mapa", linha["p"])
display(mapa.style.format({"p": "{:.1e}"}).hide(axis="index"))

ep_welch = np.sqrt(R.var(ddof=1) / n + Q.var(ddof=1) / n)
print(f"EP da diferença: pareado = {ep:.2f} pp | independente (Welch) = {ep_welch:.2f} pp")
print(f"correlação entre Real e Random nos 26 chips: r = {np.corrcoef(R, Q)[0, 1]:.2f}")
for lote in LOTES:
    g = por_chip[por_chip["lote"] == lote]
    print(f"   dentro do lote {lote} (n = {len(g)}): r = {np.corrcoef(g['Real'], g['Random'])[0, 1]:.2f}")

student = stats.ttest_ind(R, Q, equal_var=True)
mw_bilateral = stats.mannwhitneyu(R, Q, use_continuity=False, method="asymptotic")
verifica("ANOVA de um fator com k=2: F = t² de Student", np.isclose(anova2.statistic, student.statistic**2))
verifica("ANOVA em blocos com k=2: F = t² do t pareado", np.isclose(f_blocos, t_par.statistic**2))
verifica("Kruskal-Wallis com k=2: mesmo p do Mann-Whitney bilateral (aprox. normal)", np.isclose(kw2.pvalue, mw_bilateral.pvalue))
verifica("as oito análises do mapa rejeitam H0", (mapa["p"] <= ALPHA).all())""")

# ---------------------------------------------------------------------------
md("""## 10. Figura 1: pares por chip

**O que mostra:** cada **linha cinza** liga o Random e o Real do **mesmo chip**, que é a visualização
natural do desenho pareado (como o gráfico dos *runners* da aula 07). O **quadrado preto** é a média de
cada condição, com barra de **IC95%**. A **linha vermelha tracejada** marca o acaso (10%).

**Boas práticas atendidas** (aula 04 e roteiro, Seção 9): eixo Y começa em **zero**, eixos com rótulo e
unidade, a dispersão aparece (todos os pontos) e há legenda.

**Como ler:** todas as linhas sobem, ou seja, 26 de 26 chips ficam acima do controle. O controle fica
colado no acaso, e o Real varia bastante entre chips (~31% a ~67%).

**Saída gravada:** `figuras/figura1_pares.png` (300 dpi, pronta para o template).""")
code("""fig, ax = plt.subplots(figsize=(4.2, 4))
for _, r in por_chip.iterrows():                       # uma linha por chip
    ax.plot([0, 1], [r["Random"], r["Real"]], color="0.6", lw=0.8, marker="o", ms=3)
ax.errorbar([0, 1], [por_chip["Random"].mean(), por_chip["Real"].mean()],
            yerr=[tcrit * por_chip[c].std(ddof=1) / np.sqrt(n) for c in ["Random", "Real"]],
            color="k", lw=2, marker="s", ms=7, capsize=5, label="média ± IC95%")
ax.axhline(10, ls="--", color="r", lw=0.8, label="acaso (10 classes)")
ax.set_xticks([0, 1], ["Random (controle)", "Real"])
ax.set_xlim(-0.3, 1.3); ax.set_ylim(0, 75)
ax.set_ylabel("Acurácia de classificação (%)")
ax.set_title(f"n = {n} chips")
ax.legend(fontsize=8, loc="upper left")
plt.tight_layout()
fig.savefig(RAIZ / "figuras/figura1_pares.png", dpi=300)
plt.show()""")

# ---------------------------------------------------------------------------
md("""## 11. Análises exploratórias: robustez às decisões de análise

> **Exploratório:** nada desta seção estava no protocolo. Se for usado no artigo, deve ir na subseção
> **"Análises exploratórias"** (roteiro, Seção 9).

**Pergunta:** a conclusão depende de alguma decisão que tomamos na limpeza ou na agregação? Repetimos o
Wilcoxon variando uma decisão por vez:
| Variante | Decisão alterada |
|---|---|
| principal: média por chip | nenhuma (referência) |
| mediana por chip | agregar sessões pela mediana em vez da média |
| sessão como unidade | ignorar o chip e usar as 45 sessões (pseudorreplicação, mostrada só para comparação) |
| mantendo sessão de 469 spikes | não aplicar a regra dos 500 spikes (volta o 27º chip) |

**Como ler:** em todas as variantes, 100% dos pares ficam com Real > Random, e d_z fica entre 2,9 e 3,1.
A conclusão **não depende** dessas escolhas. O p exato muda só porque o *n* muda (p = 1/2ⁿ quando todos os
pares são positivos); por isso a linha de 45 sessões tem o menor p, e é exatamente esse o engano da
pseudorreplicação.""")
code("""def resumo(df, rotulo):
    dd = (df["Real"] - df["Random"]).round(6).to_numpy()
    w_, p_ = wilcoxon_exato(dd)
    p_as = stats.wilcoxon(dd, alternative="greater", method="asymptotic", correction=False).pvalue
    if not rotulo.startswith("principal"):
        registra("11", f"Wilcoxon pareado, variante '{rotulo}'", "exploratória", p_)
    return {"análise": rotulo, "n": len(dd), "dif média (pp)": dd.mean(), "d_z": dd.mean() / dd.std(ddof=1),
            "W": w_, "p exato": p_, "p assintótico": p_as, "pares Real>Random": f"{(dd > 0).sum()}/{len(dd)}"}

com_469 = bruto.loc[~eh_controle, ["Chip ID", "Real", "Random"]].copy()
com_469[["Real", "Random"]] = (com_469[["Real", "Random"]] * 100).round(1)
chip_com_469 = com_469.groupby("Chip ID")[["Real", "Random"]].mean()
chip_mediana = limpo.groupby("Chip ID")[["Real", "Random"]].median()

robustez = pd.DataFrame([
    resumo(por_chip, "principal: média por chip"),
    resumo(chip_mediana, "mediana por chip"),
    resumo(limpo, "sessão como unidade (pseudorreplicação)"),
    resumo(chip_com_469, "mantendo sessão de 469 spikes"),
])
display(robustez.style.format({"p exato": "{:.1e}", "p assintótico": "{:.1e}", "W": "{:.0f}"}, precision=2).hide(axis="index"))
verifica("todas as variantes de robustez rejeitam H0", (robustez["p assintótico"] <= ALPHA).all())""")

md("""**Controles sem neurônios (validade de construção).** Se o decodificador "acertasse" mesmo sem
neurônios, a acurácia Real poderia ser um artefato do pipeline e não um sinal biológico. Nos controles
`Saline` e `SDK Random Spikes`, a acurácia Real fica **perto do acaso** (~10–11%), o que ajuda a afastar
essa hipótese. Atenção: são só 3 sessões de cada, então isso não elimina a possibilidade de artefatos de
estímulo citados por Loeffler et al. Bloco descritivo, sem teste.""")
code("""ctrl = bruto.loc[eh_controle, ["Cell Type", "Real", "Random"]].copy()
ctrl[["Real", "Random"]] *= 100
ctrl.groupby("Cell Type").agg(["mean", "min", "max", "count"]).round(2)""")

# ---------------------------------------------------------------------------
md("""## 12. Análise exploratória: lotes de gravação

> **Exploratória, não confirmatória.** Este recorte surgiu **depois** de olhar o histograma da seção 6,
> que mostrou diferenças **bimodais**. Não estava no protocolo e **não substitui** H0/H1. Ele serve para
> **descrever uma possível variável de confusão**. Apresentá-lo como hipótese prévia seria **HARKing**.

**Definição de lote** pela data da gravação (coincide com o sufixo do `Chip ID`, checado na seção 3):
- **nov–dez/2024:** 17 chips (`_00001`)
- **mar/2025:** 9 chips (`_00002`)

### 12.1 O efeito do protocolo aparece em cada lote?
A tabela repete, dentro de cada lote, as medidas da hipótese principal: médias, diferença com DP e IC95%,
d_z e Wilcoxon pareado.""")
code("""linhas = []
for lote in LOTES:
    g = por_chip[por_chip["lote"] == lote]
    dd = g["Dif"].to_numpy(); k = len(dd)
    ep_l = dd.std(ddof=1) / np.sqrt(k); tc = stats.t.ppf(0.975, k - 1)
    w_l, p_l = wilcoxon_exato(dd)
    registra("12.1", f"Wilcoxon pareado dentro do lote {lote}", "exploratória", p_l)
    linhas.append({"lote": lote, "chips": k, "sessões": int(g["sessoes"].sum()),
                   "Real (%)": g["Real"].mean(), "Random (%)": g["Random"].mean(),
                   "dif média (pp)": dd.mean(), "DP dif": dd.std(ddof=1),
                   "IC95% inf": dd.mean() - tc * ep_l, "IC95% sup": dd.mean() + tc * ep_l,
                   "d_z": dd.mean() / dd.std(ddof=1), "menor dif": dd.min(),
                   "Real>Random": f"{(dd > 0).sum()}/{k}", "W": w_l, "p exato": p_l})
por_lote = pd.DataFrame(linhas).set_index("lote")
display(por_lote.style.format({"p exato": "{:.1e}", "W": "{:.0f}"}, precision=2))
verifica("o efeito do protocolo aparece nos dois lotes", (por_lote["p exato"] <= ALPHA).all())""")

md("""### 12.2 A magnitude difere entre os lotes? (linha "2 grupos independentes" do mapa)

**Desenho:** os chips de um lote **não são** os mesmos do outro. São dois grupos **independentes**, com
k = 2: linha 1 do mapa. **Paramétrico:** t de Welch. **Não paramétrico:** Mann-Whitney. Como a análise é
exploratória, relatamos os dois.

- **H0:** a diferença Δ tem a mesma posição nos dois lotes. **H1:** difere (bilateral, porque não havia
  direção prevista).
- **Pressupostos:** Shapiro-Wilk em cada lote. Em mar/2025 a normalidade é rejeitada (dois chips, com
  23,9 e 30,7 pp, ficam bem abaixo dos outros sete), então o Mann-Whitney é o mais adequado dos dois.
- **Efeitos (aula 08):** diferença de médias com IC95% (Welch), d de Cohen e **A de Vargha-Delaney** =
  probabilidade de um chip de mar/2025 ter Δ maior que um de nov–dez/2024.

**Sensibilidade:** a mesma comparação **só com chips PDMS não hipocampais**, que existem nos dois lotes
(8 e 7 chips). Serve para ver se a diferença entre lotes é só efeito da mistura de arquiteturas.

**Como ler:** os dois testes rejeitam H0. A diferença entre lotes é de ~18,5 pp (IC95% ~10 a ~27 pp),
com A ≈ 0,91. Ela **persiste** quando se comparam só chips PDMS, então não se explica pela mistura de
arquiteturas.""")
code("""def cohen_d(x, y):
    '''d de Cohen com desvio padrão combinado (aula 06).'''
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return (np.mean(x) - np.mean(y)) / sp

def efeito_A(x, y):
    '''A de Vargha-Delaney = P(x > y), contando empates como meio (apêndice da aula 08).'''
    return stats.mannwhitneyu(x, y).statistic / (len(x) * len(y))

def compara_lotes(df, rotulo, secao):
    a = df.loc[df["lote"] == "mar/2025", "Dif"].to_numpy()
    b = df.loc[df["lote"] == "nov–dez/2024", "Dif"].to_numpy()
    we = stats.ttest_ind(a, b, equal_var=False); ic_ = we.confidence_interval(0.95)
    mw_ = stats.mannwhitneyu(a, b)
    registra(secao, f"Welch entre lotes ({rotulo})", "exploratória", we.pvalue)
    registra(secao, f"Mann-Whitney entre lotes ({rotulo})", "exploratória", mw_.pvalue)
    return {"recorte": rotulo, "n mar/2025": len(a), "n nov–dez/2024": len(b),
            "dif. de médias (pp)": a.mean() - b.mean(), "IC95% inf": ic_.low, "IC95% sup": ic_.high,
            "Welch": f"t({we.df:.1f}) = {we.statistic:.2f}", "p Welch": we.pvalue,
            "Mann-Whitney": f"U = {mw_.statistic:.1f}", "p Mann-Whitney": mw_.pvalue,
            "d de Cohen": cohen_d(a, b), "A": efeito_A(a, b)}

for lote in LOTES:
    x = por_chip.loc[por_chip["lote"] == lote, "Dif"]
    s_ = stats.shapiro(x); registra("12.2", f"Shapiro-Wilk de Δ no lote {lote}", "pressuposto", s_.pvalue)
    print(f"Shapiro-Wilk em {lote} (n = {len(x)}): W = {s_.statistic:.3f}, p = {s_.pvalue:.3f} | DP = {x.std(ddof=1):.2f} pp")

entre_lotes = pd.DataFrame([
    compara_lotes(por_chip, "todos os chips", "12.2"),
    compara_lotes(por_chip[por_chip["tipo"] == "PDMS"], "só PDMS não hipocampal", "12.2"),
]).set_index("recorte")
display(entre_lotes.style.format({"p Welch": "{:.1e}", "p Mann-Whitney": "{:.1e}"}, precision=2))
verifica("Welch e Mann-Whitney concordam na comparação entre lotes",
         ((entre_lotes["p Welch"] <= ALPHA) == (entre_lotes["p Mann-Whitney"] <= ALPHA)).all())""")

md("""### 12.3 Confundimento: o que mais muda junto com o lote?

A tabela cruzada mostra que **mar/2025 só tem arquitetura PDMS**, enquanto nov–dez/2024 inclui as três.
Além disso, o próprio **controle Random** muda de nível entre os lotes (~12,2% contra ~10,1%, sem
sobreposição). Isso sugere que a configuração da tarefa ou do decodificador também mudou.

**Detalhe sobre o controle.** Dentro de cada lote, o Random quase não varia entre chips (DP ≈ 0,1 pp). Se
cada chip tivesse o seu próprio sorteio avaliado em 1 000 dígitos, a variação esperada só por amostragem
seria de ~1 pp (√(0,1 × 0,9 / 1000)). O controle se comporta, portanto, quase como uma **constante do
lote**, e não como uma medida independente por chip. O README não explica como ele é calculado. Isso
entra em validade de construção e reforça a leitura da seção 9: o pareamento aqui é fraco.

Bloco descritivo, sem teste.""")
code("""print("Arquitetura × lote (nº de chips):")
display(pd.crosstab(por_chip["arquitetura"], por_chip["lote"])[LOTES])
print("Tipo de cultura completo × lote (nº de chips):")
display(pd.crosstab(por_chip["tipo"], por_chip["lote"])[LOTES])
print("Random (controle) por lote:")
rand_lote = por_chip.groupby("lote")["Random"].describe()[["count", "mean", "std", "min", "max"]].loc[LOTES]
display(rand_lote.round(2))
print(f"DP esperado de uma acurácia de 10% medida em 1000 dígitos: {100 * np.sqrt(0.1 * 0.9 / 1000):.2f} pp")
verifica("mar/2025 só tem arquitetura PDMS", set(por_chip.loc[por_chip["lote"] == "mar/2025", "arquitetura"]) == {"PDMS"})
verifica("faixas do Random não se sobrepõem entre os lotes",
         rand_lote.loc["mar/2025", "max"] < rand_lote.loc["nov–dez/2024", "min"])""")

md("""**Figura exploratória** (`figuras/exploratoria_lotes.png`):
- **Esquerda:** os mesmos pares da Figura 1, coloridos por lote. As linhas vermelhas (mar/2025) chegam
  mais alto e partem de um controle ligeiramente mais baixo.
- **Direita:** histograma das diferenças, com as cores empilhadas por lote. As linhas tracejadas são as
  médias de cada lote; a pontilhada preta é a média geral (32,6 pp), que cai **entre** os dois grupos.""")
code("""CORES = {"nov–dez/2024": "#1f77b4", "mar/2025": "#d62728"}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})

for _, r in por_chip.iterrows():
    ax[0].plot([0, 1], [r["Random"], r["Real"]], color=CORES[r["lote"]], lw=0.9, marker="o", ms=3, alpha=0.8)
for lote in LOTES:
    ax[0].plot([], [], color=CORES[lote], lw=2, label=f"{lote} (n={int((por_chip['lote'] == lote).sum())})")
ax[0].axhline(10, ls="--", color="0.3", lw=0.8, label="acaso (10 classes)")
ax[0].set_xticks([0, 1], ["Random (controle)", "Real"]); ax[0].set_xlim(-0.3, 1.3); ax[0].set_ylim(0, 75)
ax[0].set_ylabel("Acurácia de classificação (%)"); ax[0].legend(fontsize=8, loc="upper left")
ax[0].set_title("Pares por chip, por lote")

bins = np.arange(15, 61, 3)
ax[1].hist([por_chip.loc[por_chip["lote"] == l, "Dif"] for l in LOTES], bins=bins, stacked=True,
           color=[CORES[l] for l in LOTES], edgecolor="k", label=LOTES)
for lote in LOTES:
    ax[1].axvline(por_lote.loc[lote, "dif média (pp)"], color=CORES[lote], ls="--", lw=1.2)
ax[1].axvline(d.mean(), color="k", ls=":", lw=1.2, label=f"média geral ({d.mean():.1f} pp)")
ax[1].set_xlabel("Real − Random (pp)"); ax[1].set_ylabel("chips"); ax[1].set_ylim(0, 7.5)
ax[1].legend(fontsize=8, loc="upper right")
ax[1].set_title("Diferenças por chip (empilhado por lote)")

plt.tight_layout()
fig.savefig(RAIZ / "figuras/exploratoria_lotes.png", dpi=300)
plt.show()""")

md("""**Leitura (para Ameaças à validade e Análises exploratórias):**
- **Conclusão preservada:** o efeito aparece **nos dois lotes**, com todos os chips acima do controle.
  A decisão sobre H0 não depende do lote.
- **Magnitude heterogênea:** ~26 pp em nov–dez/2024 contra ~45 pp em mar/2025. A média geral (32,6 pp)
  não descreve bem nenhum dos dois regimes.
- **Validade interna (confundimento):** lote, arquitetura (mar/2025 só tem PDMS) e nível do controle
  variam juntos. É o "A à noite, B de dia" da aula 06: os dados não permitem atribuir a diferença de
  magnitude a nenhum desses fatores, e ninguém sorteou qual chip iria para qual lote.
- **Validade de conclusão:** a bimodalidade reforça a escolha de um teste não paramétrico.
- **d_z por lote > d_z geral:** dentro de cada lote a dispersão é menor; misturar os lotes infla o DP
  das diferenças.""")

# ---------------------------------------------------------------------------
md("""## 13. Análise exploratória: arquitetura (ANOVA de um fator e Kruskal-Wallis)

> **Exploratória.** A arquitetura estava no protocolo só como variável **descrita**, "não tratada como
> fator causal". Esta seção não muda isso. Ela aplica a linha "k grupos independentes" do mapa a uma
> pergunta em que essa linha é a **correta**, e mostra na prática o confundimento da seção 12.

**Pergunta:** a diferença Δ (Real − Random) varia entre as três arquiteturas?

**Roteiro de 6 passos (aula 08):**
1. **Quantos tratamentos?** Três arquiteturas: PDMS, Monolayer, Organoid (k = 3).
2. **Independentes ou blocos?** Cada chip tem **uma só** arquitetura: grupos **independentes**.
3. **Linha do mapa:** k grupos independentes. **Paramétrico:** ANOVA de um fator. **Não paramétrico:**
   Kruskal-Wallis. Relatamos os dois.
4. **Pressupostos da ANOVA:** independência (pelo desenho), normalidade dos **resíduos** (Shapiro-Wilk) e
   homocedasticidade (regra da aula: s_max < 2 × s_min).
5. **Pós-teste:** só se a pergunta global rejeitar H0. Paramétrico: **Tukey HSD**. Não paramétrico:
   **Mann-Whitney par a par com correção de Holm**.
6. **Relato:** F ou H, p, **η²** (ANOVA) e **A** para cada par (Kruskal-Wallis).

- **H0:** as três arquiteturas têm a mesma média de Δ (ANOVA) / a mesma posição (Kruskal-Wallis).
- **H1:** pelo menos uma difere. α = 0,05.

**Agrupamento:** as linhagens cortical e hipocampal foram reunidas dentro de cada arquitetura. Separadas,
dariam 6 grupos com 1 a 4 chips, sem condição de análise. Essa decisão foi tomada pelo tamanho dos grupos,
antes de rodar os testes.

**Dois recortes, e por que a ordem importa:**
- **(a) Só nov–dez/2024** (17 chips): é o único lote com as **três** arquiteturas, e nele o controle Random
  tem o mesmo nível para todos. É a comparação **justa**.
- **(b) Todos os chips** (26): mistura os lotes. Os 9 chips de mar/2025 são todos PDMS, então qualquer
  diferença entre lotes vira, artificialmente, diferença "de arquitetura".""")
code("""def eta2(*grupos):
    '''η² = SQ_entre / SQ_total (aula 08).'''
    y = np.concatenate(grupos)
    entre = sum(len(x) * (np.mean(x) - y.mean()) ** 2 for x in grupos)
    return entre / ((y - y.mean()) ** 2).sum()

def holm_manual(ps):
    '''Correção de Holm à mão (gabarito do Exercício 3 da aula 08): ordena, multiplica por m, m-1, ..., 1.'''
    ps = np.asarray(ps, dtype=float); m = len(ps); ordem = np.argsort(ps)
    ajust = np.maximum.accumulate(ps[ordem] * (m - np.arange(m)))
    saida = np.empty(m); saida[ordem] = np.minimum(ajust, 1.0)
    return saida

def analise_k_grupos(df, rotulo, secao):
    '''Linha "k grupos independentes" do mapa: ANOVA de um fator + Kruskal-Wallis, com pós-testes se rejeitar.'''
    grupos = {nome: g["Dif"].to_numpy() for nome, g in df.groupby("arquitetura")}
    k, N = len(grupos), len(df)
    print("=" * 100); print(f"Recorte: {rotulo}  (k = {k} arquiteturas, N = {N} chips)")
    display(df.groupby("arquitetura")["Dif"].agg(n="size", média="mean", DP="std", mediana="median", mín="min", máx="max").round(2))

    # Passo 4: pressupostos da ANOVA
    residuos = np.concatenate([x - x.mean() for x in grupos.values()])
    sw_r = stats.shapiro(residuos)
    dps = [x.std(ddof=1) for x in grupos.values()]; razao = max(dps) / min(dps)
    registra(secao, f"Shapiro-Wilk dos resíduos ({rotulo})", "pressuposto", sw_r.pvalue)
    print(f"Pressupostos: Shapiro-Wilk dos resíduos p = {sw_r.pvalue:.3f} "
          f"({'normalidade violada' if sw_r.pvalue <= ALPHA else 'ok'}) | s_max/s_min = {razao:.2f} "
          f"({'heterocedástico: preferir Kruskal-Wallis' if razao >= 2 else 'ok, menor que 2'})")

    # Passos 3 e 4: os dois testes globais
    an = stats.f_oneway(*grupos.values()); kw = stats.kruskal(*grupos.values()); e2 = eta2(*grupos.values())
    registra(secao, f"ANOVA de um fator ({rotulo})", "exploratória", an.pvalue)
    registra(secao, f"Kruskal-Wallis ({rotulo})", "exploratória", kw.pvalue)
    print(f"ANOVA de um fator: F({k - 1}; {N - k}) = {an.statistic:.2f}, p = {an.pvalue:.3f}, η² = {e2:.2f}  ->  {decisao(an.pvalue)}")
    print(f"Kruskal-Wallis:    H = {kw.statistic:.2f}, gl = {k - 1}, p = {kw.pvalue:.3f}  ->  {decisao(kw.pvalue)}")

    # Passo 5: pós-testes só se a pergunta global rejeitar H0
    pares = list(itertools.combinations(grupos, 2))
    pos = None
    if an.pvalue <= ALPHA or kw.pvalue <= ALPHA:
        tk = pairwise_tukeyhsd(df["Dif"].to_numpy(), df["arquitetura"].to_numpy(), alpha=ALPHA)
        tukey = {(a, b): (dif, lo, hi, p) for (a, b), dif, (lo, hi), p in
                 zip(itertools.combinations(tk.groupsunique, 2), tk.meandiffs, tk.confint, tk.pvalues)}
        p_mw = [stats.mannwhitneyu(grupos[a], grupos[b]).pvalue for a, b in pares]
        p_holm = multipletests(p_mw, alpha=ALPHA, method="holm")[1]
        pos = pd.DataFrame([{
            "par": f"{b} − {a}", "dif. de médias (pp)": tukey[(a, b)][0],
            "IC95% Tukey": f"[{tukey[(a, b)][1]:.1f}; {tukey[(a, b)][2]:.1f}]", "p Tukey": tukey[(a, b)][3],
            "p Mann-Whitney": pm, "p Holm": ph, "A = P(2º > 1º)": efeito_A(grupos[b], grupos[a]),
        } for (a, b), pm, ph in zip(pares, p_mw, p_holm)])
        for (a, b), pm in zip(pares, p_mw):
            registra(secao, f"Tukey HSD {b} − {a} ({rotulo})", "exploratória: pós-teste", tukey[(a, b)][3])
            registra(secao, f"Mann-Whitney {b} × {a} ({rotulo})", "exploratória: pós-teste", pm)
        print("Pós-testes (a pergunta global rejeitou H0). Em 'B − A', A é o 1º grupo e B é o 2º:")
        display(pos.style.format(precision=3).hide(axis="index"))
        verifica(f"Holm à mão = statsmodels ({rotulo})", np.allclose(holm_manual(p_mw), p_holm))
    else:
        print("Pós-testes: não executados, porque a pergunta global não rejeitou H0 (passo 5 do roteiro).")

    gl1, gl2 = k - 1, N - k
    verifica(f"η² = F·gl1 / (F·gl1 + gl2) ({rotulo})", np.isclose(e2, an.statistic * gl1 / (an.statistic * gl1 + gl2)))
    return {"recorte": rotulo, "N": N, "ANOVA": f"F({gl1}; {gl2}) = {an.statistic:.2f}", "p ANOVA": an.pvalue, "η²": e2,
            "Kruskal-Wallis": f"H = {kw.statistic:.2f}", "p Kruskal-Wallis": kw.pvalue,
            "s_max/s_min": razao, "p Shapiro resíduos": sw_r.pvalue}, pos

# o Holm à mão reproduz o exemplo da aula 08? [0,012; 0,045; 0,038] -> [0,036; 0,076; 0,076]
verifica("Holm à mão reproduz o gabarito da aula 08", np.allclose(holm_manual([0.012, 0.045, 0.038]), [0.036, 0.076, 0.076]))

res_a, pos_a = analise_k_grupos(por_chip[por_chip["lote"] == "nov–dez/2024"], "(a) só nov–dez/2024", "13")
res_b, pos_b = analise_k_grupos(por_chip, "(b) todos os chips", "13")

print("=" * 100); print("Resumo dos dois recortes:")
arq = pd.DataFrame([res_a, res_b]).set_index("recorte")
display(arq.style.format(precision=3))
verifica("ANOVA e Kruskal-Wallis concordam nos dois recortes",
         ((arq["p ANOVA"] <= ALPHA) == (arq["p Kruskal-Wallis"] <= ALPHA)).all())""")

md("""**Figura exploratória** (`figuras/exploratoria_arquitetura.png`): cada ponto é um chip, na cor do
lote. O traço preto é a média da arquitetura **dentro de nov–dez/2024**; o traço cinza é a média com
todos os chips.""")
code("""ARQS = ["Monolayer", "Organoid", "PDMS"]
rng_fig = np.random.default_rng(SEMENTE)                 # só para espalhar os pontos na horizontal
fig, ax = plt.subplots(figsize=(5.4, 4))
for i, a in enumerate(ARQS):
    g = por_chip[por_chip["arquitetura"] == a]
    for lote in LOTES:
        y = g.loc[g["lote"] == lote, "Dif"].to_numpy()
        ax.scatter(i + rng_fig.uniform(-0.13, 0.13, len(y)), y, color=CORES[lote], s=28, alpha=0.85,
                   edgecolor="k", lw=0.4, label=lote if i == 0 else None, zorder=3)
    m24 = g.loc[g["lote"] == "nov–dez/2024", "Dif"].mean()
    ax.hlines(m24, i - 0.28, i + 0.28, color="k", lw=2, label="média em nov–dez/2024" if i == 0 else None)
    ax.hlines(g["Dif"].mean(), i - 0.28, i + 0.28, color="0.55", lw=2, ls=":", label="média com todos os chips" if i == 0 else None)
handles, labels = ax.get_legend_handles_labels()
if "mar/2025" not in labels:                              # Monolayer não tem chips de mar/2025
    handles.insert(1, plt.Line2D([], [], marker="o", ls="", color=CORES["mar/2025"], markeredgecolor="k", markeredgewidth=0.4))
    labels.insert(1, "mar/2025")
ax.set_xticks(range(len(ARQS)), [f"{a}\\n(n = {(por_chip['arquitetura'] == a).sum()})" for a in ARQS])
ax.set_ylim(0, 62); ax.set_xlim(-0.5, 2.5)
ax.set_ylabel("Real − Random (pp)"); ax.set_title("Diferença por arquitetura e lote")
ax.legend(handles, labels, fontsize=8, loc="upper left")
plt.tight_layout()
fig.savefig(RAIZ / "figuras/exploratoria_arquitetura.png", dpi=300)
plt.show()""")

md("""**Leitura:**
- **(a) Dentro de nov–dez/2024:** os pressupostos da ANOVA são atendidos (resíduos normais, DPs
  parecidos). ANOVA e Kruskal-Wallis **concordam: não rejeitam H0** (p ≈ 0,13 nos dois). Não há pós-teste.
  As médias vão de ~24 pp (Organoid) a ~28 pp (PDMS).
- **(b) Todos os chips:** ANOVA e Kruskal-Wallis **rejeitam H0**. Os pós-testes apontam Organoid × PDMS.
  Mas a homocedasticidade falha (s_max/s_min ≈ 3,7), e toda a diferença extra vem dos chips PDMS de
  mar/2025.
- **Conclusão:** a "diferença entre arquiteturas" do recorte (b) é o **confundimento com o lote**. É o
  alerta da aula 06 em dados reais: o teste não errou, ele detectou a diferença entre lotes e a atribuiu
  ao fator que estávamos olhando.
- **O que NÃO concluir de (a):** não rejeitar H0 **não prova** que as arquiteturas são equivalentes. O
  η² ≈ 0,25 seria "grande" pelas faixas de Cohen, mas com 17 chips (só 3 Monolayer) o teste tem pouco
  poder e a estimativa é imprecisa.
- **Para o artigo:** no máximo uma frase em "Análises exploratórias" e em Ameaças (validade interna).
  Nenhuma afirmação do tipo "PDMS é melhor": o estudo é observacional e o fator está confundido.""")

# ---------------------------------------------------------------------------
md("""## 14. Quantos testes foram feitos?

O roteiro (Seção 9) pede: "relatem **quantos testes** foram feitos e quantas observações foram excluídas,
e por quê". A tabela conta todos os testes de hipótese executados neste notebook, por papel.

**Como ler:**
- **Protocolo:** 2 testes (Wilcoxon principal e t pareado alternativo) sobre **uma** hipótese. A decisão do
  artigo sai só deles.
- **Pressuposto:** testes de normalidade que orientam a escolha do teste; não decidem a hipótese.
- **Demonstração do mapa:** análises propositalmente inadequadas ou redundantes da seção 9.
- **Exploratória:** tudo que surgiu depois de olhar os dados. Estes p-valores **não têm** correção para
  multiplicidade entre seções (só os pós-testes da seção 13 usam Tukey e Holm) e devem ser lidos como
  descrição, não como confirmação.

**Exclusões:** 7 das 52 linhas (6 controles sem neurônios e 1 sessão com menos de 500 spikes).""")
code("""tab_testes = pd.DataFrame(testes)
contagem = tab_testes.groupby("papel", sort=False).size().rename("nº de testes").to_frame()
display(contagem)
print(f"Total de testes de hipótese executados: {len(tab_testes)}")
display(tab_testes.style.format({"p": "{:.2e}"}).hide(axis="index"))
verifica("exatamente 2 testes sobre a hipótese do protocolo", tab_testes["papel"].str.startswith("protocolo").sum() == 2)""")

# ---------------------------------------------------------------------------
md("""## 15. Resumo da validação

**Checagens internas** (`verifica`): dados íntegros, fórmulas manuais iguais às do SciPy, implementações
diferentes do mesmo teste concordando. Se alguma falhar, a célula **levanta erro** e o notebook não termina:
a análise não deve ser usada.

**Conformidade com o rascunho** (`confere`): cada número citado em `atividade.docx` contra o valor
recalculado. Uma divergência aqui não é erro da análise: é um número a **corrigir no artigo**.""")
code("""res_int = pd.DataFrame(internas)
with pd.option_context("display.max_colwidth", None, "display.max_rows", None):
    display(res_int)
print(f"{res_int['ok'].sum()}/{len(res_int)} checagens internas corretas.")
assert res_int["ok"].all(), "Checagem interna falhou: " + "; ".join(res_int.loc[~res_int["ok"], "checagem interna"])""")
code("""res_ras = pd.DataFrame(rascunho)
display(res_ras.style.format({"rascunho": "{:.6g}", "obtido": "{:.6g}"}))
print(f"{res_ras['ok'].sum()}/{len(res_ras)} números do rascunho conferem.")
for _, r in res_ras[~res_ras["ok"]].iterrows():
    print(f"CORRIGIR NO ARTIGO -> {r['item']}: está {r['rascunho']:.3g}, o valor recalculado é {r['obtido']:.3g}")""")

md("""**Correção pendente no artigo.** O p-valor do Wilcoxon aparece no rascunho como 0,00000415. O valor
assintótico recalculado é 4,14×10⁻⁶, e o exato é 1,5×10⁻⁸. Recomendação: escrever **"W = 351; p < 0,001"**
no resumo e nos resultados. É correto para os dois métodos e evita falsa precisão.

**Números finais para o artigo (n = 26 chips):**
| Item | Valor |
|---|---|
| Real, média (DP) | 44,07% (10,32 pp) |
| Random, média (DP) | 11,47% (1,04 pp) |
| Diferença média [IC95%] | 32,60 pp [28,10; 37,10] |
| Wilcoxon pareado unilateral (principal) | W = 351; p < 0,001 |
| t pareado unilateral (alternativo) | t(25) = 14,91; p < 0,001 |
| Tamanho de efeito | d_z = 2,92; r bisserial = 1,00 |
| Chips com Real > Random | 26/26 |
| Decisão (α = 0,05) | rejeita-se H0 |""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
destino = Path(__file__).resolve().parent.parent / "validacao.ipynb"
nbf.write(nb, destino)
print(f"{destino.name} gerado ({len(C)} células)")
