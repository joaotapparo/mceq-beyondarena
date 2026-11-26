> **Arquivado em 25/11/2026.** Análise anterior do projeto (base Cortical Labs, n = 26 chips), substituída
> pela análise do BeyondArena na raiz do repositório por sugestão do professor (base maior). Para reexecutar,
> rode os comandos abaixo **de dentro desta pasta** (`arquivo/cortical-labs/`), trocando `scripts/gerar_notebook.py`
> por `gerar_notebook.py` e `.venv/` por `../../.venv/`.

# Biocomputação neuronal: desempenho computacional e limites da hipótese de eficiência energética

Pacote de reprodutibilidade do projeto final de **MCEQ 12576 – Métodos de Computação Experimental e
Quantitativa** (PUC-Campinas, Engenharia de Software, 2º semestre de 2026).

**Equipe:** João Victor Rokemback Tapparo · Thiago Ryuji Ogawa

**Vídeo (YouTube, não listado):** _a definir_

## Pergunta de pesquisa

A acurácia de classificação de dígitos obtida a partir de sinais **reais** de culturas neuronais humanas
supera a de um **controle aleatorizado** nos dados públicos da Cortical Labs?

- **Δ** = acurácia Real − acurácia Random, por chip (média das sessões do chip)
- **H0:** μΔ ≤ 0  **H1:** μΔ > 0 (unilateral)  **α = 0,05**
- **Tipo de estudo:** reanálise **observacional e exploratória** de resultados publicados. A hipótese não
  foi pré-registrada antes da inspeção inicial da base, e não fazemos afirmações causais.
- **Desenho:** pareado (Real e Random no mesmo chip); unidade de análise = chip (n = 26)
- **Teste principal:** Wilcoxon pareado unilateral (não paramétrico).
  **Teste alternativo:** t pareado unilateral (paramétrico), relatado separadamente.
  **Efeito:** d_z de Cohen e r bisserial. **IC95%** da diferença média (t de Student).
- **Linha do mapa de decisão (aula 08):** 2 tratamentos pareados. Kruskal-Wallis e ANOVA de um fator são
  para k grupos **independentes**; aqui eles só aparecem (i) como demonstração do que acontece ao ignorar
  o pareamento e (ii) na análise exploratória de arquitetura, onde o desenho é de fato independente.

## Dados

| Item | Valor |
|---|---|
| Arquivo | `file_names.csv` |
| Origem | [Cortical-Labs/handwritten-digit-neural-cultures](https://github.com/Cortical-Labs/handwritten-digit-neural-cultures) |
| Artigo associado | LOEFFLER, A. et al. *Handwritten Digit classification with neural cultures is influenced by neural architecture, network dynamics, and decoding methods.* bioRxiv (preprint), 2026 |
| Licença | CC BY-NC 4.0 (redistribuição permitida com atribuição, para uso não comercial) |
| Acesso | 11–12/11/2026 |
| SHA-256 | `c5e762bd1f51b47762c0f4ba377698ab5525cc56b6f86ee2c881a6b9b4f52d65` |
| Tamanho | 52 sessões × 15 colunas |

Colunas usadas: `Chip ID`, `Date`, `Cell Type`, `Num Spikes`, `Real` e `Random`. Segundo o README de
origem, `Real` e `Random` são as acurácias (proporção de 0 a 1) do decodificador na tarefa MNIST
espaço-temporal com os sinais reais e com o controle aleatorizado.

**Limpeza** (feita pelo script; os dados brutos nunca são editados à mão):
1. remover os 6 controles sem neurônios (`SDK Random Spikes` ×3, `Saline` ×3);
2. remover 1 sessão com `Num Spikes < 500` (limite do artigo de origem). Era a única sessão do seu chip,
   então os chips biológicos passam de 27 para 26.

Restam **45 sessões de 26 chips**, agregadas pela média por chip. `Real` e `Random` são convertidos de
proporção para percentual com 1 casa, e as diferenças por chip são arredondadas a 6 casas para que o
ruído de ponto flutuante não desfaça empates no Wilcoxon.

## Estrutura

```
.
├── README.md
├── requirements.txt
├── validacao.ipynb            # análise completa, executada, com explicações
├── scripts/
│   └── gerar_notebook.py      # gera o validacao.ipynb (fonte do notebook)
├── dados/
│   ├── brutos/file_names.csv  # cópia intacta da fonte original
│   └── limpos/                # gerados pelo notebook
│       ├── sessoes_limpas.csv
│       └── por_chip.csv
└── figuras/                   # gerados pelo notebook
    ├── figura1_pares.png
    ├── exploratoria_lotes.png
    └── exploratoria_arquitetura.png
```

## Como reexecutar

Requer Python 3.12 (o projeto foi testado com 3.12).

```bash
git clone <url-deste-repositorio>
cd computacao-experimental

# opção A: uv
uv venv --python 3.12 .venv
uv pip install --python .venv -r requirements.txt

# opção B: venv + pip
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt

# executar o notebook do início ao fim (regenera dados/limpos e figuras/)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace validacao.ipynb

# ou abrir interativamente
.venv/bin/jupyter lab validacao.ipynb
```

Se `dados/brutos/file_names.csv` não existir, o notebook baixa o arquivo da fonte original e confere o
SHA-256. A execução é determinística (semente 2026 no bootstrap e na permutação).

A última seção do notebook traz dois tipos de checagem:

| Checagem | O que confere | Esperado |
|---|---|---|
| Internas (`verifica`) | Integridade dos dados, fórmulas manuais iguais às do SciPy, implementações diferentes do mesmo teste concordando | **41/41**. Se alguma falhar, o notebook para com erro |
| Conformidade com o rascunho (`confere`) | Cada número citado no rascunho do artigo contra o valor recalculado, com tolerância de meia unidade da última casa citada | **15/16**. A divergência é o p-valor do Wilcoxon (ver abaixo) |

**Divergência conhecida:** o rascunho traz p = 0,00000415 para o Wilcoxon. O valor recalculado pela
aproximação normal é 4,14×10⁻⁶, e o exato é 1,5×10⁻⁸. O artigo final deve relatar "p < 0,001".

Para editar o texto ou o código do notebook, altere `scripts/gerar_notebook.py` e rode:

```bash
.venv/bin/python scripts/gerar_notebook.py
.venv/bin/jupyter nbconvert --to notebook --execute --inplace validacao.ipynb
```

## Resultados (n = 26 chips)

| Métrica | Valor |
|---|---|
| Acurácia Real, média (DP) | 44,07% (10,32 pp) |
| Acurácia Random, média (DP) | 11,47% (1,04 pp) |
| Diferença média [IC95%] | 32,60 pp [28,10; 37,10] |
| Wilcoxon pareado unilateral (principal) | W = 351; p < 0,001 (exato: 1,5×10⁻⁸; aproximação normal: 4,14×10⁻⁶) |
| t pareado unilateral (alternativo) | t(25) = 14,91; p < 0,001 |
| Tamanho de efeito | d_z = 2,92; r bisserial = 1,00 |
| Chips com Real > Random | 26/26 |

**Decisão:** rejeita-se H0 a α = 0,05. Nesta base, a decodificação de sinais neuronais apresentou
acurácia superior ao controle aleatorizado.

**Comparativo de método** (não é hipótese nova): os mesmos pares analisados pelas quatro linhas do mapa
de decisão (Welch, Mann-Whitney, t pareado, Wilcoxon, ANOVA de um fator, Kruskal-Wallis, ANOVA em blocos
e teste dos sinais) rejeitam H0. O pareamento é exigido pela estrutura dos dados, mas aqui não reduz o
erro padrão, porque o controle Random é quase constante entre chips.

**Análises exploratórias** (fora do protocolo; p-valores descritivos, sem correção entre seções):
- **Robustez:** a conclusão se mantém com mediana por chip, com sessão como unidade e mantendo a sessão
  de 469 spikes.
- **Lotes (2 grupos independentes):** as diferenças são **bimodais** e acompanham dois lotes de gravação:
  nov–dez/2024, com 26,2 pp em 17 chips, e mar/2025, com 44,7 pp em 9 chips, todos PDMS. A diferença
  entre lotes é de 18,5 pp (IC95% 10,3 a 26,7; Welch p < 0,001; Mann-Whitney p < 0,001; A = 0,91) e
  persiste quando se comparam só chips PDMS não hipocampais.
- **Arquitetura (k = 3 grupos independentes):** com todos os chips, ANOVA (F(2; 23) = 4,26; p = 0,027;
  η² = 0,27) e Kruskal-Wallis (H = 8,51; p = 0,014) rejeitam H0. Dentro de nov–dez/2024, único lote com
  as três arquiteturas, nenhum dos dois rejeita (F(2; 14) = 2,37; p = 0,129; H = 4,09; p = 0,129). A
  diferença "entre arquiteturas" é confundimento com o lote.
- Lote, arquitetura e nível do controle variam juntos, o que é tratado como ameaça à validade interna.

O notebook executa 32 testes de hipótese no total: 2 do protocolo, 5 de pressupostos, 6 de demonstração
do mapa e 19 exploratórios (a seção 14 lista todos).

## Limitações

- Os dados são resumos de desempenho já processados pelos autores originais. Esta reanálise não
  reproduz a aquisição dos sinais nem o treinamento do decodificador.
- O estudo é observacional, então não há inferência causal entre arquiteturas, datas ou procedimentos.
- A tarefa MNIST não representa cargas de trabalho reais de IA, e a base **não contém medidas de
  energia**. Nada aqui sustenta conclusões sobre eficiência energética.
