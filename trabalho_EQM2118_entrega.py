"""
Trabalho EQM2118 - Ensaios de cisalhamento simples cíclico (versão de entrega)

Este arquivo reúne, em seções numeradas, o código do trabalho: da leitura das 11
planilhas até a curva de resistência e o CSR em N = 15 ciclos. Usa só técnicas
vistas na disciplina: tratamento de dados (valores ausentes, linhas repetidas),
histogramas e boxplots, transformação logarítmica, correlações de Pearson,
Spearman e Kendall, regressão linear (LinearRegression), spline cúbica
(CubicSpline) e, na etapa de Machine Learning, árvore de decisão, SVR e rede
neural MLP, com normalização, GridSearchCV, R2, SSE e gráficos Observado x
Predito. Cada seção tem um cabeçalho de quatro partes: problema, técnica,
por que essa técnica e resultado.

MAPA DAS SEÇÕES
  Preparação (leitura dos dados) ............ Seções  1 a  3
  Tratamento dos dados ...................... Seções  4 a  8
  Análise exploratória e outliers ........... Seções  9 a 12
  Variáveis do problema (N, ru, CSR, e_c) ... Seções 13 a 16
  Transformação log e correlações ........... Seção 17
  Regressão linear em ln-ln ................. Seção 18
  Curva de resistência (spline cúbica) ...... Seção 19
  Machine Learning (ru por ciclo) ........... Seções 20 a 26
  Conclusões ................................ Seção 27

GLOSSÁRIO (cada termo como variável de dados)
  ensaio . unidade de observação: uma amostra de solo submetida a um carregamento
           repetido até romper (11 no total)
  CP, GC, REV  partes do nome do ensaio, como em "CP 05 - GC 95% - REV": CP nn =
           série de ensaios com o mesmo CSR (01, 02, 05 e 06); GC = compactação;
           REV = ensaio refeito. Os dois REV do CP 05 usaram amostra de 5 cm de
           diâmetro (os demais, 7,15 cm); por isso não são réplicas exatas
  N ...... número de ciclos (repetições do carregamento) até a ruptura; variável-
           resposta: quanto menor, mais fraca a amostra
  ruptura  instante em que o critério adotado indica que a amostra perdeu a
           resistência (Seção 14)
  CSR .... intensidade do carregamento (adimensional): tensão cisalhante cíclica
           dividida pela tensão vertical inicial; quanto maior, mais forte o
           "vai e vem". É imposta pelo experimento (4 níveis: CP 01, 02, 05 e 06;
           3 deles usados no ajuste)
  CSR(15)  valor do CSR para N = 15 ciclos, obtido por interpolação: o resultado
           de referência do trabalho
  tau .... tensão cisalhante (kPa): força horizontal dividida pela área da amostra
  sigma'v  tensão vertical efetiva (kPa); sigma'v0 é o seu valor no início do ensaio
  poropressão  pressão da água nos vazios do solo (kPa); "induzida" = aumento
           causado pelo carregamento
  ru ..... razão de poropressão (0 a ~1): fração da tensão vertical que passou a
           ser suportada pela água; perto de 1, a amostra perdeu resistência
  gama ... deformação cisalhante (%): deslocamento horizontal dividido pela altura
           da amostra
  gDA .... gama em dupla amplitude (%): variação total de gama entre um pico e o
           vale seguinte (meio-ciclo)
  deformação axial  encurtamento vertical relativo da amostra (adimensional)
  GC ..... grau de compactação (%): densidade de moldagem relativa a um máximo de
           referência; variável de projeto com 2 níveis (85% e 95%). Nas
           correlações usa-se o valor medido (por exemplo, 85,07%)
  consolidação  compressão inicial da amostra sob carga vertical, antes do
           cisalhamento; recalque = encurtamento vertical nessa fase (mm);
           H0 = altura inicial (mm); e0 = índice de vazios de moldagem
  e_c .... índice de vazios após a consolidação (adimensional): volume de vazios
           dividido pelo volume de sólidos; menor = amostra mais densa
  Dr ..... densidade relativa (%): posição do e_c entre o estado mais fofo
           (emax = 1,200) e o mais denso (emin = 0,622): 0% = o mais fofo, 100% =
           o mais denso. É uma função linear do e_c (mesma informação)
  contador do laboratório  colunas "Horizontal cycles" e "Número de Ciclos": avançam
           por linha do arquivo, e não por tempo (ver Seção 13)

DECISÕES ADOTADAS (cada uma é justificada na seção indicada)
  - Adota-se ru >= 0,95 como critério de ruptura principal porque ru = 1,0 só é
    atingido em 1 dos 11 ensaios; gDA >= 7,5% serve como sensibilidade (Seção 14).
  - Adota-se N contado pelo tempo porque o contador do laboratório avança por
    linha do arquivo, e não por tempo (Seção 13).
  - Mantêm-se as linhas quase repetidas (0,002 s) porque não são duplicatas
    exatas e não afetam N, que é contado pelo tempo (Seções 5, 13 e 14).
  - Adota-se 0 para a poropressão ausente no instante inicial porque ainda não há
    carregamento (Seção 6).
  - Adota-se a altura de 16,90 mm para o CP 02 - GC 95% (registrada como 1,69 mm)
    e reescalam-se as suas deformações, porque a vírgula estava deslocada
    (Seções 4 e 7).
  - Entram nas análises os 11 ensaios, inclusive os 3 REV (ensaios refeitos), para
    não descartar dados: excluí-los muda o CSR(15) em menos de 1% (Seção 19). Os
    CP 06 ficam fora do ajuste CSR x N porque rompem em poucos ciclos, sem picos
    válidos para medir o CSR (Seção 15).
  - Adota-se o índice de vazios e_c como medida de densidade porque é calculado
    diretamente dos dados de cada ensaio; o recalque é última - primeira leitura,
    a convenção do laboratório (Seção 16).
  - Tratam-se GC 85/95 e REV como réplicas de cada nível de CSR porque a densidade
    não mostrou efeito detectável sobre N (Seções 17 e 18).

LIMITAÇÕES
  - Só 9 ensaios em 3 níveis de CSR (os CP 06 ficam fora do ajuste).
  - A regressão em ln-ln (Seção 18) é ajustada com os 9 ensaios, sem separação
    treino/teste (com 9 pontos, a separação enfraqueceria o ajuste). Os valores
    de R2 e SSE dela são, portanto, do ajuste, e não de previsão em dados novos.
    A comparação treino x teste está nas Seções 22 a 26 (Machine Learning).
  - Machine Learning: só 9 ensaios (3 níveis de CSR); as linhas do dataset são
    ciclos, não independentes dentro de um mesmo ensaio. Por isso o teste
    sorteado por linha (Seção 22) é otimista; vale o teste por ensaio (Seções
    23 e 24), cujo teste tem poucos ensaios e depende do sorteio. A grade de
    hiperparâmetros é pequena e o R2 de validação cruzada é baixo.
  - Os ensaios longos (cerca de 115 ciclos) têm muito mais linhas que os curtos
    (cerca de 10): pesam mais no treino e nas métricas gerais (R2 e SSE). A
    Seção 24 mostra o R2 e o SSE de cada ensaio, com o mesmo peso para todos.
  - O ru de cada ciclo é o máximo do ciclo; no ciclo da ruptura ele é cortado no
    instante em que ru chega a 0,95, então esse ciclo pode ser parcial.
  - Não há intervalo de confiança para o CSR(15): a incerteza é vista pelas
    diferenças entre métodos (spline x lei de potência), entre critérios de
    ruptura e com x sem os REV.
  - A altura no início do cisalhamento gravada pelo laboratório não segue sempre a
    mesma convenção (Seção 16); ela não foi alterada.
  - Os ensaios repetidos (REV) foram incluídos nas médias (excluí-los muda o CSR(15)
    em menos de 1%); os dois REV do CP 05 usaram amostra de 5 cm de diâmetro,
    então não são réplicas exatas.
  - Com 9 ensaios, a falta de correlação com a densidade significa "não detectada",
    e não "inexistente" (Seção 18).

PARÂMETROS QUE PODEM SER AJUSTADOS
  PASTA_DADOS (Seção 1); T_CICLO, DELTA_GAMA, DELTA_TAU, N_MIN_PICOS (Seção 13);
  LIM_RU, LIM_GDA (Seção 14); ENSAIOS_FORA_DO_AJUSTE (Seção 15);
  EMAX, EMIN (Seção 16); N_REFERENCIA (Seção 19); SEMENTE e as grades de
  hiperparâmetros `modelos` e as versões de entradas `versoes` (Seção 21).

BIBLIOTECAS (instalar uma vez no terminal, dentro da pasta do trabalho)
    python -m pip install -r requirements_entrega.txt
  - pandas: lê e manipula tabelas (instala também o numpy, de cálculo numérico)
  - openpyxl: permite ao pandas ler arquivos .xlsx
  - matplotlib e seaborn: gráficos (histogramas, boxplots, curvas)
  - scikit-learn: regressão linear (LinearRegression), árvore (DecisionTreeRegressor),
    SVR (svm.SVR), rede neural (MLPRegressor), normalização (MinMaxScaler),
    separação treino/teste e GridSearchCV, e R2 (r2_score)
  - scipy: spline cúbica (CubicSpline)

COMO USAR
  1. Deixe na mesma pasta este arquivo, o requirements_entrega.txt e a pasta
     "DSS CÍCLICO - Raw data" com as 11 planilhas .xlsx (a pasta "figuras_entrega"
     é criada sozinha ao lado do arquivo):
         pasta_do_trabalho/
             trabalho_EQM2118_entrega.py
             requirements_entrega.txt
             DSS CÍCLICO - Raw data/      (as 11 planilhas .xlsx)
  2. Instale as bibliotecas (acima) e execute o arquivo inteiro
     (python trabalho_EQM2118_entrega.py) ou seção a seção, pelas marcas "# %%"
     (VS Code ou Spyder). Funciona a partir de qualquer pasta de trabalho.
  3. Rodando no terminal, cada gráfico abre numa janela e o programa só continua
     quando ela é fechada; as figuras também ficam salvas em "figuras_entrega".
     As planilhas originais só são lidas, nunca alteradas.
"""

# %% ==========================================================================
# SEÇÃO 1 - FERRAMENTAS E CAMINHOS
# -----------------------------------------------------------------------------
# Problema de dados: É preciso localizar as 11 planilhas, em qualquer
#   computador, e deixar prontas as bibliotecas e a pasta das figuras.
# Técnica: Importação das bibliotecas; caminho da pasta de dados (PASTA_DADOS)
#   montado a partir da pasta do próprio arquivo; listagem dos .xlsx sem abri-
#   los.
# Por que essa técnica: Um caminho relativo ao arquivo funciona em qualquer
#   computador, sem editar o código; listar antes de ler confirma que os
#   arquivos existem.
# Resultado: Lista com as 11 planilhas. Elas só são lidas, nunca alteradas.
# =============================================================================
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns; sns.set()
from scipy.interpolate import CubicSpline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Pasta do próprio arquivo: as planilhas e as figuras ficam ao lado dele, qualquer que seja
# a pasta de onde o programa é executado. (Em execução célula a célula, sem __file__,
# usa-se a pasta de trabalho atual.)
try:
    PASTA_BASE = Path(__file__).resolve().parent
except NameError:
    PASTA_BASE = Path.cwd()

# >>> Para usar outra pasta de planilhas, troque a linha abaixo <<<
PASTA_DADOS = PASTA_BASE / "DSS CÍCLICO - Raw data"

PASTA_FIGURAS = PASTA_BASE / "figuras_entrega"   # onde os gráficos são salvos
PASTA_FIGURAS.mkdir(exist_ok=True)

pd.set_option("display.width", 250)         # evita quebrar a tabela em várias linhas
pd.set_option("display.max_columns", None)  # mostra todas as colunas


def mostrar(tabela, **opcoes):
    """Imprime a tabela inteira."""
    print(tabela.to_string(**opcoes))


def nome_curto(arquivo):
    """Nome curto do ensaio a partir do nome da planilha. O nome é 'DSS CÍCLICO - <registro> - CP 01 - GC 85 - EDIT':
    fica o trecho depois do 2º ' - ' (tira o prefixo, com o número de registro) e sem o sufixo ' - EDIT'."""
    return " - ".join(Path(arquivo).stem.split(" - ")[2:]).replace(" - EDIT", "")


arquivos = sorted(PASTA_DADOS.glob("*.xlsx"))
if not arquivos:
    raise FileNotFoundError(f"Nenhuma planilha .xlsx em: {PASTA_DADOS}\n"
                            "Coloque a pasta \"DSS CÍCLICO - Raw data\" ao lado deste arquivo.")
print(f"{len(arquivos)} planilhas encontradas (nomes curtos dos ensaios):\n")
for a in arquivos:
    print(" -", nome_curto(a))


# %% ==========================================================================
# SEÇÃO 2 - CONHECENDO UMA PLANILHA (CP 01 - GC 85)
# -----------------------------------------------------------------------------
# Problema de dados: A estrutura das planilhas é desconhecida: cada arquivo tem
#   várias abas, algumas só de apresentação; a tabela do ensaio cíclico mistura
#   medições com atributos da amostra, tem o título na 1ª linha de dados e as
#   colunas são lidas como texto.
# Técnica: Leitura de todas as abas (pandas.read_excel) sem linha de título
#   (header=None); inspeção das primeiras e últimas linhas (head e tail);
#   altura e área extraídas para variáveis; remoção da coluna vazia e da de
#   atributos; 1ª linha promovida a nomes de colunas; inferência dos tipos.
# Por que essa técnica: Ler o conteúdo como está evita que o pandas interprete
#   mal cabeçalhos e células de formatação. O começo e o fim da tabela revelam
#   o cabeçalho e como o registro termina. Separar medição de atributo deixa uma
#   tabela organizada (uma linha por instante, uma coluna por variável).
# Resultado: 5 abas: Dados (ficha do ensaio), Consol e Cisalham (resumos de cada
#   fase), DataCons e DataCis (dado bruto da consolidação e do cisalhamento
#   cíclico, este com cerca de 7 mil linhas). A tabela arrumada tem 7263 linhas
#   e 13 colunas numéricas; para este ensaio, altura de 16,17 mm e área de
#   4015 mm2.
# =============================================================================
caminho = arquivos[0]       # 1º arquivo da pasta de dados, em ordem alfabética (CP 01 - GC 85)

abas = pd.read_excel(caminho, sheet_name=None, header=None)   # dicionário: nome da aba -> tabela

print(f"Arquivo: {nome_curto(caminho)}\n")
for nome, tabela in abas.items():
    linhas, colunas = tabela.shape
    print(f"Aba {nome!r}: {linhas} linhas x {colunas} colunas")

dados_cis = abas["CP1DataCis"]
print("\nPrimeiras linhas:")
print(dados_cis.head(8))
print("\nÚltimas linhas:")
print(dados_cis.tail(3))

# a) dados da amostra (coluna 14): a lista alterna título, valor, título, valor...
coluna_meta = dados_cis[14].dropna().tolist()
meta = dict(zip(coluna_meta[0::2], coluna_meta[1::2]))
altura_inicial = meta["Altura no início do cisalhamento"]
area_amostra = meta["Área da amostra"]
print("\nAltura no início do cisalhamento (mm):", altura_inicial)
print("Área da amostra (mm2):", area_amostra)

# b) remove as colunas 13 e 14 (vazia e de atributos)
cis = dados_cis.drop(columns=[13, 14])

# c) a primeira linha vira o nome das colunas
cis.columns = cis.iloc[0]
cis = cis.iloc[1:].reset_index(drop=True)

# d) reconhece os tipos (números deixam de ser "texto")
cis = cis.infer_objects()

print(f"\nTabela arrumada: {cis.shape[0]} linhas x {cis.shape[1]} colunas\n")
print(cis.dtypes)
print()
print(cis.head(3))


# %% ==========================================================================
# SEÇÃO 3 - LENDO OS 11 ENSAIOS COM UM LAÇO (for)
# -----------------------------------------------------------------------------
# Problema de dados: A leitura precisa se repetir para 11 planilhas, mas o nome
#   da aba muda (CP1DataCis, CP2DataCis...) e os CP 06 têm colunas de anotações
#   extras.
# Técnica: Função reutilizável ler_ensaio() chamada por um laço for; a aba é
#   achada pelo sufixo "DataCis" e só as 13 colunas de medição são mantidas.
# Por que essa técnica: Evita copiar o código 11 vezes e trata as diferenças de
#   estrutura em um só lugar. Os 3 REV (ensaios refeitos) são lidos como os
#   demais e entram nas análises; a Seção 19 mostra que excluí-los muda o
#   CSR(15) em menos de 1%.
# Resultado: Dicionário `ensaios` (uma tabela por ensaio) e resumo com altura e
#   área. Dois valores se destacam: altura de 1,69 mm no CP 02 - GC 95% e área
#   de 1964 mm2 nos CP 05 REV.
# =============================================================================
N_COLUNAS_MEDIDAS = 13  # as 13 primeiras colunas são as medições do ensaio


def ler_ensaio(caminho):
    """Lê um ensaio e devolve (tabela, altura, área, n_colunas_ignoradas)."""
    with pd.ExcelFile(caminho) as xls:          # "with" fecha o arquivo ao terminar a leitura
        aba = [n for n in xls.sheet_names if n.strip().endswith("DataCis")][0]
        bruto = xls.parse(aba, header=None)

    # altura e área da amostra (coluna 14: título, valor, título, valor)
    lista = bruto[14].dropna().tolist()
    meta = dict(zip(lista[0::2], lista[1::2]))

    # fica só com as colunas de medição e usa a 1ª linha como título
    tabela = bruto.iloc[:, :N_COLUNAS_MEDIDAS]
    tabela.columns = tabela.iloc[0]
    tabela = tabela.iloc[1:].reset_index(drop=True).infer_objects()

    ignoradas = bruto.shape[1] - N_COLUNAS_MEDIDAS
    return (tabela, meta["Altura no início do cisalhamento"],
            meta["Área da amostra"], ignoradas)


ensaios = {}
resumo = []
for arquivo in arquivos:
    # nome curto: tira o prefixo e o sufixo repetidos em todos os arquivos
    nome = nome_curto(arquivo)
    tabela, altura, area, ignoradas = ler_ensaio(arquivo)
    ensaios[nome] = tabela
    resumo.append({"ensaio": nome, "linhas": len(tabela), "colunas": tabela.shape[1],
                   "colunas ignoradas": ignoradas, "altura (mm)": altura,
                   "área (mm2)": area})

resumo = pd.DataFrame(resumo)
print("Resumo dos 11 ensaios lidos (altura e área da amostra):\n")
mostrar(resumo, index=False)
atipicos_altura = resumo.loc[resumo["altura (mm)"] < 5, "ensaio"].tolist()
atipicos_area = resumo.loc[resumo["área (mm2)"] < 3000, "ensaio"].tolist()
print(f"\nInterpretação: {len(resumo)} ensaios lidos. Altura muito menor que a dos demais em: "
      f"{atipicos_altura}; área menor que a dos demais em: {atipicos_area}.")


# %% ==========================================================================
# SEÇÃO 4 - ALTURA ATÍPICA E CONFERÊNCIA DA ÁREA
# -----------------------------------------------------------------------------
# Problema de dados: Dois valores atípicos: altura de 1,69 mm no CP 02 - GC 95%
#   (as demais ficam entre 15 e 17 mm) e área de 1964 mm2 nos CP 05 REV (as
#   demais, cerca de 4016).
# Técnica: Altura: vírgula deslocada, corrigida pelo fator 10 (16,90 mm) com o
#   valor original mantido. Área: checagem de consistência, área implícita =
#   força / tensão.
# Por que essa técnica: Só se corrige com evidência nos próprios dados: aqui,
#   H0 - recalque = 16,90 mm (Seção 16) e deformações cerca de 10 vezes maiores
#   (Seção 7). A área anotada é aceita se coincide com a obtida das medidas.
# Resultado: A área implícita coincide com a anotada nos 11 ensaios (os CP 05
#   REV têm amostra menor); a altura do CP 02 - GC 95% passa a 16,90 mm, a que
#   gera gama na Seção 13.
# =============================================================================
# a) altura corrigida
resumo["altura corrigida (mm)"] = resumo["altura (mm)"]
erro = resumo["ensaio"] == "CP 02 - GC 95%"
resumo.loc[erro, "altura corrigida (mm)"] = resumo.loc[erro, "altura (mm)"] * 10
print("Altura gravada e altura corrigida (mm):\n")
mostrar(resumo[["ensaio", "altura (mm)", "altura corrigida (mm)"]], index=False)

# b) área implícita (mm2) = força horizontal (kN) * 1e6 / tensão cisalhante (kPa)
#    usa só linhas com tensão relevante (> 5 kPa) para evitar dividir por ~0
implicita = []
for nome, t in ensaios.items():
    usar = t["Tensão Cisalhante (kPa)"].abs() > 5
    area_impl = (t.loc[usar, "Horizontal Load (kN)"] * 1e6
                 / t.loc[usar, "Tensão Cisalhante (kPa)"]).abs().median()
    implicita.append(area_impl)
resumo["área implícita (mm2)"] = implicita

# c) carga vertical inicial e tensão vertical efetiva inicial
resumo["carga vertical inicial (kN)"] = [t["Vertical Load (kN)"].iloc[0] for t in ensaios.values()]
resumo["tensão vertical efetiva inicial (kPa)"] = [t["Tensão Vertical Efetiva (kPa)"].iloc[0]
                                                    for t in ensaios.values()]
print("\nÁrea anotada x área implícita (mm2), carga vertical e tensão vertical efetiva iniciais:\n")
mostrar(resumo[["ensaio", "área (mm2)", "área implícita (mm2)", "carga vertical inicial (kN)",
                "tensão vertical efetiva inicial (kPa)"]].round(1), index=False)
dif_area = (resumo["área implícita (mm2)"] / resumo["área (mm2)"] - 1).abs().max()
diametro_cm = 2 * np.sqrt(resumo["área (mm2)"] / np.pi) / 10   # diâmetro equivalente da amostra
print(f"\nDiâmetro equivalente da amostra (cm): {sorted(set(diametro_cm.round(2)))}")
print(f"\nInterpretação: a área implícita difere da anotada em no máximo {100 * dif_area:.3f}%; "
      + ("as áreas anotadas são consistentes com as medidas." if dif_area < 0.01
         else "ATENÇÃO: há áreas anotadas inconsistentes com as medidas."))


# %% ==========================================================================
# SEÇÃO 5 - AUSENTES, DUPLICADAS E LINHAS QUASE REPETIDAS
# -----------------------------------------------------------------------------
# Problema de dados: Descobrir se há valores ausentes e registros duplicados. O
#   equipamento grava a cada 0,2 s, mas cerca de 1 linha em 6 é "quase
#   repetida": separada da anterior por só 0,002 s.
# Técnica: Contagem de células vazias (isna), linhas totalmente iguais
#   (duplicated), tempos repetidos e linhas quase repetidas, em todas as abas
#   dos 11 arquivos. As quase repetidas são mantidas; nada é removido.
# Por que essa técnica: Não são duplicatas: o tempo difere e, na grande
#   maioria, as medidas também (leituras reais). Mantê-las não afeta os
#   resultados: N é contado pelo tempo (Seção 13) e a Seção 14 confere que
#   removê-las não muda N.
# Resultado: Nenhuma duplicata exata nem tempo repetido; nada foi removido. Um
#   único valor ausente por ensaio (poropressão do instante inicial). As linhas
#   quase repetidas são 16 a 17% das linhas.
# =============================================================================
# a) ausentes por coluna
ausentes = pd.DataFrame({nome: t.isna().sum() for nome, t in ensaios.items()}).T
ausentes = ausentes.loc[:, ausentes.sum() > 0]
print("a) Valores ausentes (só as colunas com algum ausente):\n")
mostrar(ausentes)

# b) e c) duplicadas
duplicadas = pd.DataFrame({
    "linhas": {nome: len(t) for nome, t in ensaios.items()},
    "linhas totalmente iguais": {nome: int(t.duplicated().sum()) for nome, t in ensaios.items()},
    "tempo (s) repetido": {nome: int(t["Tempo (s)"].duplicated().sum()) for nome, t in ensaios.items()},
})
print("\nb) e c) Duplicadas:\n")
mostrar(duplicadas)

# d) busca de linhas duplicadas em TODAS as abas de TODAS as planilhas
#    (ignora linhas e colunas totalmente vazias)
total_dup_abas = 0
for arquivo in arquivos:
    for aba, tabela_aba in pd.read_excel(arquivo, sheet_name=None, header=None).items():
        tabela_aba = tabela_aba.dropna(how="all").dropna(axis=1, how="all")
        total_dup_abas += int(tabela_aba.duplicated().sum())
print(f"\nd) Linhas duplicadas em todas as abas dos 11 arquivos: {total_dup_abas}")

# e) linhas quase repetidas: separadas da anterior por menos de 0,05 s (mantidas)
colunas_medidas = [c for c in ensaios["CP 01 - GC 85"].columns
                   if c not in ("Tempo (s)", "Tempo desde o Início do ensaio", "Número de Ciclos",
                                "Horizontal cycles")]
quase = {}
for nome, t in ensaios.items():
    repetida = t["Tempo (s)"].diff() < 0.05
    medidas_iguais = t[colunas_medidas].diff().abs().sum(axis=1) == 0
    quase[nome] = {"linhas": len(t), "linhas quase repetidas": int(repetida.sum()),
                   "% das linhas": round(100 * repetida.mean(), 1),
                   "com medidas iguais às da anterior": int((repetida & medidas_iguais).sum())}
quase = pd.DataFrame.from_dict(quase, orient="index")
print("\ne) Linhas quase repetidas (separadas da anterior por menos de 0,05 s), mantidas:\n")
mostrar(quase)
total_duplicadas = (int(duplicadas[["linhas totalmente iguais", "tempo (s) repetido"]].sum().sum())
                    + total_dup_abas)
print(f"\nInterpretação: {int(ausentes.sum().sum())} valores ausentes no total (coluna: "
      f"{', '.join(ausentes.columns)}) e {total_duplicadas} registros duplicados em todo o conjunto. "
      f"As linhas quase repetidas ({quase['% das linhas'].min():.0f} a {quase['% das linhas'].max():.0f}% "
      "das linhas) são mantidas: não são duplicatas exatas e não afetam N, que é contado pelo tempo.")


# %% ==========================================================================
# SEÇÃO 6 - PREENCHENDO O VALOR AUSENTE
# -----------------------------------------------------------------------------
# Problema de dados: Cada ensaio tem um valor ausente: a poropressão induzida
#   da 1ª linha.
# Técnica: Preenchimento (como fillna) por valor determinado pelo contexto: 0,
#   só na 1ª linha. Ausentes em outras linhas seriam mantidos e avisados.
# Por que essa técnica: A poropressão induzida é o aumento causado pelo
#   carregamento, que no instante inicial ainda é nulo (gama e a deformação
#   axial também valem 0 ali). A média da coluna ou o ffill inventariam um valor
#   que não existe naquele instante.
# Resultado: Nenhum valor ausente restante em nenhum ensaio. A poropressão
#   preenchida entra nas análises das Seções 10 e 11.
# =============================================================================
COLUNA_PORO = "Poropressão Induzida (kPa)"

print("Valores ausentes por ensaio, antes e depois do preenchimento:\n")
for nome, t in ensaios.items():
    antes = int(t[COLUNA_PORO].isna().sum())
    if pd.isna(t.loc[0, COLUNA_PORO]):
        t.loc[0, COLUNA_PORO] = 0.0   # mesmo efeito de fillna(0.0), restrito à 1ª linha
    depois = int(t[COLUNA_PORO].isna().sum())
    aviso = "  <-- ATENÇÃO: ausente fora da 1ª linha" if depois > 0 else ""
    print(f"{nome:22s} ausentes antes: {antes} | depois: {depois}{aviso}")
restantes = sum(int(tab[COLUNA_PORO].isna().sum()) for tab in ensaios.values())
print(f"\nInterpretação: {restantes} valores ausentes restantes nos {len(ensaios)} ensaios.")


# %% ==========================================================================
# SEÇÃO 7 - DEFORMAÇÕES DO CP 02 - GC 95%
# -----------------------------------------------------------------------------
# Problema de dados: As deformações desse ensaio foram calculadas pelo
#   equipamento com a altura errada (1,69 mm), ficando cerca de 10 vezes
#   maiores (gama chega a ~843%).
# Técnica: Reescala por fator (altura errada / altura certa = 0,1) em gama e na
#   deformação axial, seguida de checagem: altura implícita = deslocamento /
#   deformação.
# Por que essa técnica: Deformação = deslocamento / altura, então trocar a
#   altura é uma transformação exata, sem estimar nada; a checagem compara o
#   resultado com a altura corrigida.
# Resultado: O máximo de gama cai para ~84%, na faixa dos demais ensaios; a
#   altura implícita (~16,7 mm) confirma a correção (diferença de cerca de 1%).
#   As deformações reescaladas entram nas Seções 10 a 12; da Seção 13 em diante,
#   gama vem da altura corrigida.
# =============================================================================
ENSAIO_ERRO = "CP 02 - GC 95%"
linha_resumo = resumo.set_index("ensaio").loc[ENSAIO_ERRO]
fator = linha_resumo["altura (mm)"] / linha_resumo["altura corrigida (mm)"]
colunas_def = ["Deformação Cisalhante (%)", "Deformação Axial"]

t = ensaios[ENSAIO_ERRO]
print(f"Fator de correção (altura errada / altura certa): {fator:.4f}")
for col in colunas_def:
    antes = t[col].abs().max()
    t[col] = t[col] * fator
    print(f"{col}: valor máximo em módulo {antes:.4g} -> {t[col].abs().max():.4g}")

# conferência: altura implícita = deslocamento / deformação
desloc_h = t["Horizontal Displacement (mm)"]
usar = t["Deformação Cisalhante (%)"].abs() > 1
altura_impl = (desloc_h[usar] * 100 / t.loc[usar, "Deformação Cisalhante (%)"]).abs().median()
print(f"Altura implícita após a correção: {altura_impl:.2f} mm "
      f"(altura corrigida: {linha_resumo['altura corrigida (mm)']:.2f} mm)")
dif_altura = abs(altura_impl / linha_resumo["altura corrigida (mm)"] - 1)
print(f"\nInterpretação: a altura implícita difere da corrigida em {100 * dif_altura:.1f}%, "
      "o que confirma que a escala das deformações foi restaurada.")


# %% ==========================================================================
# SEÇÃO 8 - CONFERÊNCIA FINAL DAS TABELAS
# -----------------------------------------------------------------------------
# Problema de dados: Garantir que as 11 tabelas estão prontas para a análise.
# Técnica: Verificações automáticas: mesmas 13 colunas, só números, sem
#   ausentes, sem duplicadas e tempo crescente.
# Por que essa técnica: Verificar de forma sistemática (e não por amostragem)
#   evita erros que só apareceriam adiante.
# Resultado: Todas as verificações passam nos 11 ensaios. A tabela mostra
#   também até que ciclo vai cada ensaio, pelo contador do laboratório (de 3 a
#   ~120).
# =============================================================================
colunas_ref = list(ensaios["CP 01 - GC 85"].columns)

conferencia = []
for nome, t in ensaios.items():
    conferencia.append({
        "ensaio": nome,
        "colunas iguais": list(t.columns) == colunas_ref,
        "só números": all(pd.api.types.is_numeric_dtype(t[c]) for c in t.columns),
        "ausentes": int(t.isna().sum().sum()),
        "duplicadas": int(t.duplicated().sum()),
        "tempo crescente": bool(t["Tempo (s)"].is_monotonic_increasing),
        "ciclo horizontal máx. (contador do lab.)": int(t["Horizontal cycles"].max()),
        "número de ciclos máx. (contador do lab.)": round(float(t["Número de Ciclos"].max()), 1),
    })
conferencia = pd.DataFrame(conferencia)
print("Conferência final das tabelas dos 11 ensaios:\n")
mostrar(conferencia, index=False)
tudo_ok = (conferencia[["colunas iguais", "só números", "tempo crescente"]].all().all()
           and (conferencia[["ausentes", "duplicadas"]] == 0).all().all())
print("\nInterpretação: " + ("todas as verificações passam nos 11 ensaios; os dados estão prontos para a análise."
                            if tudo_ok else "há verificações que falham; revisar antes de continuar."))


# %% ==========================================================================
# SEÇÃO 9 - HISTOGRAMA E BOXPLOT DE UM ENSAIO (EXEMPLO)
# -----------------------------------------------------------------------------
# Problema de dados: Conhecer a distribuição dos valores e identificar, de
#   forma objetiva, quais são candidatos a outlier.
# Técnica: Histograma (40 faixas) e boxplot da tensão cisalhante de um ensaio
#   (CP 01 - GC 85). O boxplot usa a regra de Tukey: os bigodes vão até Q1 -
#   1,5·IQR e Q3 + 1,5·IQR (IQR = Q3 - Q1); pontos além deles são candidatos a
#   outlier. Nada é removido. Figuras salvas em PASTA_FIGURAS.
# Por que essa técnica: O histograma mostra onde os valores se concentram sem
#   supor uma distribuição; a regra de Tukey é simples e não supõe distribuição
#   normal. Candidato a outlier não é erro garantido: só marca o que merece
#   olhar.
# Resultado: Valores entre ~-105 e +101 kPa, com barras altas nos extremos (a
#   carga oscila entre positivo e negativo, por isso não há um único pico).
#   Nenhum candidato a outlier em 7263 medições (limites de -285 a +288 kPa):
#   para uma variável que oscila por construção, a regra é pouco sensível.
# =============================================================================
ensaio = "CP 01 - GC 85"
coluna = "Tensão Cisalhante (kPa)"
valores = ensaios[ensaio][coluna]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(valores, bins=40)
ax.set_xlabel(coluna)
ax.set_ylabel("Número de medições")
ax.set_title(f"Distribuição da tensão cisalhante - ensaio {ensaio}")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "hist_exemplo.png", dpi=150)
plt.show()

print(f"Resumo estatístico da tensão cisalhante ({ensaio}):\n")
print(valores.describe().round(2))

q1, q3 = valores.quantile([0.25, 0.75])
iqr = q3 - q1
limite_inf = q1 - 1.5 * iqr
limite_sup = q3 + 1.5 * iqr
fora = valores[(valores < limite_inf) | (valores > limite_sup)]

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.boxplot(valores, orientation="horizontal", whis=1.5)
ax.set_xlabel(coluna)
ax.set_yticks([])
ax.set_title(f"Boxplot da tensão cisalhante - ensaio {ensaio}")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "boxplot_exemplo.png", dpi=150)
plt.show()

print(f"\nQ1 = {q1:.1f} | Q3 = {q3:.1f} | amplitude interquartil = {iqr:.1f}")
print(f"Limites dos bigodes: {limite_inf:.1f} a {limite_sup:.1f}")
print(f"Pontos fora dos limites: {len(fora)} de {len(valores)}")
if len(fora) == 0:
    print(f"\nInterpretação: os valores vão de {valores.min():.1f} a {valores.max():.1f} kPa, com média "
          f"perto de zero ({valores.mean():.1f} kPa): a carga oscila entre positivo e negativo. Nenhum "
          "candidato a outlier; os limites ficam bem além dos dados. Para uma variável que oscila por "
          "construção, a regra é pouco sensível.")
else:
    print(f"\nInterpretação: {len(fora)} candidatos a outlier ({100 * len(fora) / len(valores):.1f}% das medições).")


# %% ==========================================================================
# SEÇÃO 10 - POROPRESSÃO E DEFORMAÇÃO
# -----------------------------------------------------------------------------
# Problema de dados: As duas variáveis ligadas à ruptura (poropressão induzida
#   e deformação cisalhante) precisam ser examinadas.
# Técnica: Função analisar_variavel(): histograma e boxplot lado a lado,
#   limites de Tukey, número de pontos fora e faixa de ciclos em que aparecem.
# Por que essa técnica: A faixa de ciclos dos pontos fora mostra se são ruído
#   espalhado ou um trecho específico do ensaio.
# Resultado: Poropressão: candidatos no início (~0) e no fim (~900 kPa),
#   coerentes com uma variável que cresce no ensaio. Deformação: candidatos só
#   nos últimos ciclos (trecho de ruptura).
# =============================================================================
def analisar_variavel(tabela, coluna, ensaio):
    """Histograma + boxplot de uma coluna; devolve as linhas fora dos bigodes."""
    v = tabela[coluna]
    q1, q3 = v.quantile([0.25, 0.75])
    iqr = q3 - q1
    inf, sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    fora = tabela[(v < inf) | (v > sup)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.hist(v, bins=40)
    ax1.set_xlabel(coluna)
    ax1.set_ylabel("Número de medições")
    ax1.set_title("Histograma")
    ax2.boxplot(v, orientation="horizontal", whis=1.5)
    ax2.set_xlabel(coluna)
    ax2.set_yticks([])
    ax2.set_title("Boxplot")
    fig.suptitle(f"{coluna} - {ensaio}")
    fig.tight_layout()
    return fig, (q1, q3, inf, sup), fora


ensaio = "CP 01 - GC 85"
tabela = ensaios[ensaio]
ciclos_fora = {}
for coluna, arquivo_fig in [("Poropressão Induzida (kPa)", "poropressao"),
                            ("Deformação Cisalhante (%)", "deformacao_cisalhante")]:
    fig, (q1, q3, inf, sup), fora = analisar_variavel(tabela, coluna, ensaio)
    fig.savefig(PASTA_FIGURAS / f"hist_box_{arquivo_fig}.png", dpi=150)
    plt.show()

    print(f"\n{coluna}")
    print(f"  Q1 = {q1:.2f} | Q3 = {q3:.2f} | limites dos bigodes: {inf:.2f} a {sup:.2f}")
    print(f"  Mínimo = {tabela[coluna].min():.2f} | máximo = {tabela[coluna].max():.2f}")
    print(f"  Pontos fora dos limites: {len(fora)} de {len(tabela)}")
    if len(fora) > 0:
        print(f"  Aparecem entre os ciclos {fora['Número de Ciclos'].min():.1f} "
              f"e {fora['Número de Ciclos'].max():.1f} (contador do laboratório)")
        ciclos_fora[coluna] = (len(fora), fora["Número de Ciclos"].min(), fora["Número de Ciclos"].max())

n_g, a_g, b_g = ciclos_fora["Deformação Cisalhante (%)"]
ultimo_ciclo = tabela["Número de Ciclos"].max()
n_p, a_p, b_p = ciclos_fora["Poropressão Induzida (kPa)"]
nas_pontas = a_p <= 0.1 * ultimo_ciclo and b_p >= 0.9 * ultimo_ciclo
print(f"\nInterpretação: na deformação cisalhante, {n_g} candidatos entre os ciclos {a_g:.1f} e {b_g:.1f} "
      + ("(só no trecho final do ensaio, que termina no ciclo " if a_g >= 0.9 * ultimo_ciclo
         else "(espalhados ao longo do ensaio, que termina no ciclo ")
      + f"{ultimo_ciclo:.1f}, pelo contador do laboratório). Na poropressão, {n_p} candidatos entre os ciclos {a_p:.1f} e {b_p:.1f}"
      + (" (nas pontas: início e fim do ensaio)." if nas_pontas else "."))


# %% ==========================================================================
# SEÇÃO 11 - OUTLIERS NOS 11 ENSAIOS
# -----------------------------------------------------------------------------
# Problema de dados: Verificar se o padrão do ensaio-exemplo se repete e se
#   algum ensaio é atípico.
# Técnica: Regra de Tukey (a do boxplot) aplicada a poropressão, deformação e
#   tensão cisalhante de cada ensaio; tabela (pontos, %, máximo, faixa de
#   ciclos) e boxplots lado a lado.
# Por que essa técnica: Comparar os ensaios na mesma escala destaca os
#   atípicos.
# Resultado: Deformação: candidatos concentrados nos últimos ciclos; tensão
#   cisalhante: nenhum. Um valor de poropressão (CP 05 - GC 95% - REV) excede a
#   tensão vertical inicial. Nada é removido: N e CSR usam só dados até a
#   ruptura, e a Seção 14 mostra que esses pontos vêm depois dela.
# =============================================================================
def pontos_fora(v):
    """Devolve os índices dos pontos fora dos bigodes (regra de Tukey)."""
    q1, q3 = v.quantile([0.25, 0.75])
    iqr = q3 - q1
    return v[(v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)].index


variaveis = {"Poropressão Induzida (kPa)": "poro",
             "Deformação Cisalhante (%)": "gama",
             "Tensão Cisalhante (kPa)": "tau"}

linhas = []
for nome, t in ensaios.items():
    linha = {"ensaio": nome, "linhas": len(t)}
    for coluna, curto in variaveis.items():
        idx = pontos_fora(t[coluna])
        linha[f"{curto}: fora"] = len(idx)
        linha[f"{curto}: % do ensaio"] = round(100 * len(idx) / len(t), 1)
        linha[f"{curto}: máx. abs."] = round(t[coluna].abs().max(), 1)
        if len(idx) > 0:
            ciclos = t.loc[idx, "Número de Ciclos"]
            linha[f"{curto}: ciclos (contador do lab.)"] = f"{ciclos.min():.1f} a {ciclos.max():.1f}"
        else:
            linha[f"{curto}: ciclos (contador do lab.)"] = "-"
    linhas.append(linha)
tabela_outliers = pd.DataFrame(linhas)
print("Candidatos a outlier (regra de Tukey) por ensaio e variável; 'máx. abs.' = maior valor em módulo:\n")
mostrar(tabela_outliers, index=False)
total_gama, no_final = 0, 0
for nome, t in ensaios.items():
    ciclos_g = t.loc[pontos_fora(t["Deformação Cisalhante (%)"]), "Número de Ciclos"]
    total_gama += len(ciclos_g)
    no_final += int((ciclos_g >= 0.8 * t["Número de Ciclos"].max()).sum())
n_gama = int((tabela_outliers["gama: fora"] > 0).sum())
n_tau = int((tabela_outliers["tau: fora"] > 0).sum())
print(f"\nInterpretação: a deformação cisalhante tem candidatos em {n_gama} dos {len(tabela_outliers)} ensaios, "
      f"{100 * no_final / total_gama:.0f}% deles nos 20% finais do ensaio; a tensão cisalhante, em {n_tau}.")

fig, eixos = plt.subplots(1, 3, figsize=(20, 6))
for ax, (coluna, curto) in zip(eixos, variaveis.items()):
    ax.boxplot([t[coluna] for t in ensaios.values()], orientation="horizontal", whis=1.5)
    ax.set_yticklabels(list(ensaios.keys()))
    ax.set_xlabel(coluna)
    ax.invert_yaxis()
eixos[1].set_xscale("symlog", linthresh=10)  # escala comprimida: os valores vão a centenas de %
eixos[1].set_xlabel("Deformação Cisalhante (%) - escala symlog (linear até 10, logarítmica além)")
fig.suptitle("Boxplots dos 11 ensaios")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "boxplots_11_ensaios.png", dpi=150)
plt.show()


# %% ==========================================================================
# SEÇÃO 12 - DEFORMAÇÃO AO LONGO DO ENSAIO
# -----------------------------------------------------------------------------
# Problema de dados: O boxplot mistura o ensaio inteiro e não mostra em que
#   momento a deformação dispara.
# Técnica: Série de gama em função do número de ciclos (contador do
#   laboratório), um painel por ensaio, cada um com o seu eixo y; tabela do
#   maior |gama| até 80% do ensaio e depois.
# Por que essa técnica: A forma da curva mostra o momento da ruptura e onde
#   começam os valores extremos.
# Resultado: Até 80% do ensaio, o maior |gama| é de 2,4% a 3,0% nos CP 01, 2,3% a
#   5,3% nos CP 05 e 7,6% a 10,7% nos CP 02; depois dispara (34% a 97%). Os CP
#   06 (3 a 4 ciclos) deformam muito desde o início.
# =============================================================================
fig, eixos = plt.subplots(4, 3, figsize=(16, 14))
eixos = eixos.ravel()
for ax, (nome, t) in zip(eixos, ensaios.items()):
    ax.plot(t["Número de Ciclos"], t["Deformação Cisalhante (%)"], linewidth=0.6)
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.set_title(nome)
    ax.set_xlabel("Número de ciclos (contador do laboratório)")
    ax.set_ylabel("Deformação cisalhante (%)")
for ax in eixos[len(ensaios):]:
    ax.set_visible(False)  # sobra 1 quadro (4 x 3 = 12 e há 11 ensaios)
fig.suptitle("Deformação cisalhante ao longo do ensaio (cada painel tem o seu próprio eixo y)")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "deformacao_ao_longo_do_ensaio.png", dpi=120)
plt.show()

# Tamanho de |gama| até 80% do ensaio e depois (contador do laboratório)
linhas = []
for nome, t in ensaios.items():
    ciclos_t = t["Número de Ciclos"]
    gama_t = t["Deformação Cisalhante (%)"].abs()
    corte = 0.8 * ciclos_t.max()
    linhas.append({"ensaio": nome, "|gama| máx. até 80% do ensaio (%)": gama_t[ciclos_t <= corte].max(),
                   "|gama| máx. depois de 80% (%)": gama_t[ciclos_t > corte].max()})
gama_80 = pd.DataFrame(linhas)
print("\nMaior |gama| até 80% do ensaio e depois (contador do laboratório):\n")
mostrar(gama_80.round(1), index=False)
antes_80 = gama_80["|gama| máx. até 80% do ensaio (%)"]
depois_80 = gama_80["|gama| máx. depois de 80% (%)"]
precoces = gama_80.loc[antes_80 > 15, "ensaio"].tolist()
print(f"\nInterpretação: até 80% do ensaio o maior |gama| vai de {antes_80.min():.1f}% a {antes_80.max():.1f}%; "
      f"depois chega a {depois_80.min():.0f}% a {depois_80.max():.0f}%: a deformação dispara no trecho final. "
      f"Deformam muito antes de 80% do ensaio (|gama| > 15%): {precoces}.")


# %% ==========================================================================
# SEÇÃO 13 - VARIÁVEL N: CONTAGEM DE CICLOS PELO TEMPO
# -----------------------------------------------------------------------------
# Problema de dados: A coluna "Número de Ciclos" do laboratório é um contador
#   por linha do arquivo (+1/128 por linha no começo, +1/60 depois), e não uma
#   medida de tempo; as linhas quase repetidas (Seção 5) também a fazem
#   avançar. N, a variável-resposta, depende dela.
# Técnica: N reconstruído do relógio: com carregamento periódico (T = 10 s), N
#   = (t - t1) / T + 0,25, em que t1 é o instante do 1º pico de tensão (a 1/4
#   de ciclo). Picos achados por zigue-zague, com um limiar mínimo de inversão.
#   Criam-se também gama = deslocamento / altura e ru = 1 - sigma'v / sigma'v0.
# Por que essa técnica: O tempo é medição direta e uniforme; o contador depende
#   do ritmo de gravação, então manter as linhas quase repetidas não afeta N.
#   Os limiares dos picos foram escolhidos por inspeção.
# Resultado: O período medido é de 10 s em todos os ensaios (confirma T) e o
#   contador do laboratório subestima N em cerca de 0,2 a 0,5 ciclo ao fim do
#   ensaio.
# =============================================================================
T_CICLO = 10.0      # s (ensaios a 0,1 Hz)
DELTA_GAMA = 1.0    # %    inversão mínima para contar um pico/vale de gama
DELTA_TAU = 30.0    # kPa  inversão mínima para contar um pico/vale de tensão
N_MIN_PICOS = 0.75  # picos de tensão antes disso (rampa inicial) não entram no CSR


def achar_picos(y, delta):
    """Picos (+1) e vales (-1) alternados de y: lista de (índice, sinal)."""
    picos = []
    i_max = i_min = 0
    sentido = 0                       # 0 = ainda indefinido, +1 subindo, -1 descendo
    for i in range(1, len(y)):
        if y[i] > y[i_max]:
            i_max = i
        if y[i] < y[i_min]:
            i_min = i
        if sentido == 0:
            if y[i] - y[i_min] >= delta:
                sentido, i_max = 1, i
            elif y[i_max] - y[i] >= delta:
                sentido, i_min = -1, i
        elif sentido == 1:
            if y[i_max] - y[i] >= delta:
                picos.append((i_max, 1))
                sentido, i_min = -1, i
        else:
            if y[i] - y[i_min] >= delta:
                picos.append((i_min, -1))
                sentido, i_max = 1, i
    return picos


altura_mm = resumo.set_index("ensaio")["altura corrigida (mm)"]

sinais = {}
for nome, t in ensaios.items():
    tempo = t["Tempo desde o Início do ensaio"].to_numpy(float)
    tau = t["Tensão Cisalhante (kPa)"].to_numpy(float)
    desloc = t["Horizontal Displacement (mm)"].to_numpy(float)
    gama = (desloc - desloc[0]) / altura_mm[nome] * 100
    sv = t["Tensão Vertical Efetiva (kPa)"].to_numpy(float)
    picos_tau = achar_picos(tau, DELTA_TAU)
    sinais[nome] = {"tempo": tempo, "tau": tau, "gama": gama, "ru": 1 - sv / sv[0],
                    "sv0": sv[0], "picos_tau": picos_tau,
                    "picos_gama": achar_picos(gama, DELTA_GAMA),
                    "t1": tempo[picos_tau[0][0]]}   # tempo do 1º pico de tensão


def numero_de_ciclos(s, i):
    """N pelo tempo na linha i do ensaio s."""
    return (s["tempo"][i] - s["t1"]) / T_CICLO + 0.25


linhas = []
for nome, s in sinais.items():
    t_picos = [s["tempo"][i] for i, sinal in s["picos_tau"] if sinal == 1]
    linhas.append({"ensaio": nome,
                   "1º pico de tensão (s)": round(s["t1"], 1),
                   "período medido (s)": round(np.median(np.diff(t_picos)), 2),
                   "N final, contador do laboratório": round(ensaios[nome]["Número de Ciclos"].iloc[-1], 2),
                   "N final, pelo tempo": round(numero_de_ciclos(s, len(s["tempo"]) - 1), 2)})
contagem_n = pd.DataFrame(linhas)
print("Contagem de ciclos por ensaio: contador do laboratório x contagem pelo tempo\n")
mostrar(contagem_n, index=False)
dif_n = contagem_n["N final, pelo tempo"] - contagem_n["N final, contador do laboratório"]
periodos = contagem_n["período medido (s)"]
texto_periodo = (f"é de {periodos.min():.1f} s em todos os ensaios" if periodos.min() == periodos.max()
                 else f"vai de {periodos.min():.1f} a {periodos.max():.1f} s")
sentido = "subestima o" if dif_n.min() > 0 else "difere do"
print(f"\nInterpretação: o período medido entre picos {texto_periodo} (confirma T = {T_CICLO:.0f} s). "
      f"Ao fim do ensaio, o contador do laboratório {sentido} número de ciclos em "
      f"{dif_n.min():.2f} a {dif_n.max():.2f} ciclo.")


# %% ==========================================================================
# SEÇÃO 14 - DEFINIÇÃO DA RUPTURA: CICLO DE RUPTURA POR DOIS CRITÉRIOS
# -----------------------------------------------------------------------------
# Problema de dados: Não há uma definição única de "ruptura", e a escolha pode
#   mudar N.
# Técnica: ru >= 0,95 (principal): primeiro instante com ru >= 0,95. gDA >=
#   7,5% (sensibilidade): primeiro meio-ciclo (pico a vale) em que gama varia
#   7,5%. N pelo tempo; sem ruptura, NaN (valor ausente).
# Por que essa técnica: Adota-se ru >= 0,95: ru = 1,0 só ocorre em 1 dos 11
#   ensaios. gDA >= 7,5% é a sensibilidade: indica a ruptura antes do ru e dá
#   um limite inferior ao CSR(15). 7,5% = 1,5 x 5% de deformação axial em dupla
#   amplitude, acima da amplitude de base (+-1,5% a +-3,4%).
# Resultado: Nos CP 01 os critérios concordam (razão 0,95 a 0,96); nos CP 02
#   divergem (gDA dá cerca da metade do N de ru). N é robusto às linhas quase
#   repetidas, mas com ru >= 0,90 cai de 2% a 12% (35% no CP 06 - GC 95%).
# =============================================================================
LIM_RU = 0.95
# Dedução do limiar: quando a deformação ocorre sem variação de volume, a deformação cisalhante
# é 1,5 vez a deformação axial; assim, 5% de deformação axial em dupla amplitude corresponde
# a 7,5% de gDA.
LIM_GDA = 7.5   # %


def n_ruptura_ru(s, limite):
    achou = np.where(s["ru"] >= limite)[0]
    return numero_de_ciclos(s, achou[0]) if len(achou) else np.nan


def n_ruptura_gda(s, limite):
    picos, g = s["picos_gama"], s["gama"]
    for k in range(len(picos) - 1):
        curso = abs(g[picos[k + 1][0]] - g[picos[k][0]])
        if curso >= limite:
            return numero_de_ciclos(s, picos[k][0])
    return np.nan


ruptura = pd.DataFrame({
    "ensaio": list(sinais),
    "ru máximo": [round(s["ru"].max(), 3) for s in sinais.values()],
    "N (ru >= 0,95) - principal": [n_ruptura_ru(s, LIM_RU) for s in sinais.values()],
    "N (gDA >= 7,5%) - sensibilidade": [n_ruptura_gda(s, LIM_GDA) for s in sinais.values()],
})
ruptura["razão gDA / ru"] = (ruptura["N (gDA >= 7,5%) - sensibilidade"]
                             / ruptura["N (ru >= 0,95) - principal"])
print("Ciclo de ruptura N por critério (NaN = o critério nunca é atingido):\n")
mostrar(ruptura.round(2), index=False)
razao = ruptura["razão gDA / ru"].dropna()
sem_ru = ruptura.loc[ruptura["N (ru >= 0,95) - principal"].isna(), "ensaio"].tolist()
print(f"\nInterpretação: a razão N(gDA) / N(ru) vai de {razao.min():.2f} a {razao.max():.2f} "
      f"(menor que 1: o critério gDA indica a ruptura antes do ru). "
      f"Ensaios que nunca atingem ru >= 0,95: {sem_ru}.")

# Pontos com ru > 1 (fisicamente impossíveis, Seção 11): ficam depois da ruptura?
depois_da_ruptura = True
for nome, s in sinais.items():
    acima = np.where(s["ru"] > 1)[0]
    if len(acima):
        n_ini, n_fim, n_rup = numero_de_ciclos(s, acima[0]), numero_de_ciclos(s, acima[-1]), n_ruptura_ru(s, LIM_RU)
        depois_da_ruptura &= bool(n_ini > n_rup)
        print(f"\nru > 1 em {nome}: {len(acima)} pontos, entre N = {n_ini:.2f} e {n_fim:.2f}; "
              f"a ruptura (ru >= {LIM_RU:g}) ocorre em N = {n_rup:.2f}.")
print("Interpretação: " + ("os pontos com ru > 1 vêm depois da ruptura; não entram no cálculo de N nem de CSR."
                            if depois_da_ruptura else "ATENÇÃO: há pontos com ru > 1 antes da ruptura."))


# Amplitude de base de gama: média de (curso do meio-ciclo) / 2 nos meio-ciclos que começam entre os
# ciclos 2 e 5, antes da ruptura por gDA. Mostra o nível de deformação que o ensaio já tem no
# carregamento "normal"; o limiar de gDA precisa ficar acima dele.
def amplitude_de_base(s):
    n_gda = n_ruptura_gda(s, LIM_GDA)
    picos, g = s["picos_gama"], s["gama"]
    cursos = [abs(g[picos[k + 1][0]] - g[picos[k][0]]) for k in range(len(picos) - 1)
              if 2 <= numero_de_ciclos(s, picos[k][0]) <= 5 and numero_de_ciclos(s, picos[k][0]) < n_gda]
    return (np.mean(cursos) / 2, len(cursos)) if cursos else (np.nan, 0)


bases = pd.DataFrame({nome: dict(zip(["amplitude de base de gama (+-%)", "meio-ciclos usados"],
                                     amplitude_de_base(s))) for nome, s in sinais.items()}).T
bases["meio-ciclos usados"] = bases["meio-ciclos usados"].astype(int)
print("\nAmplitude de base de gama nos ciclos 2 a 5, antes da ruptura por gDA:\n")
mostrar(bases.round(2))
amp = bases["amplitude de base de gama (+-%)"].dropna()
sem_amp = bases.index[bases["amplitude de base de gama (+-%)"].isna()].tolist()
print(f"\nInterpretação: a amplitude de base de gama vai de +-{amp.min():.1f}% a +-{amp.max():.1f}%. O limiar de gDA "
      f"({LIM_GDA:g}%) equivale a +-{LIM_GDA / 2:.2f}%, acima dessa faixa; a margem é menor no {amp.idxmax()} "
      f"(+-{amp.max():.1f}%). Sem ciclos 2 a 5 antes da ruptura por gDA: {sem_amp}.")


# Conferência: N de ruptura sem as linhas quase repetidas (Seção 5)
def n_ru_sem_linhas_quase_repetidas(s, intervalo_minimo=0.05):
    manter = np.concatenate([[True], np.diff(s["tempo"]) >= intervalo_minimo])
    tempo, tau, ru = s["tempo"][manter], s["tau"][manter], s["ru"][manter]
    t1 = tempo[achar_picos(tau, DELTA_TAU)[0][0]]
    achou = np.where(ru >= LIM_RU)[0]
    return (tempo[achou[0]] - t1) / T_CICLO + 0.25 if len(achou) else np.nan


n_ru_ref = np.array([n_ruptura_ru(s, LIM_RU) for s in sinais.values()])
dif_repetidas = np.nanmax(np.abs(np.array([n_ru_sem_linhas_quase_repetidas(s) for s in sinais.values()]) - n_ru_ref))
print(f"\nRobustez do N de ruptura sem as linhas quase repetidas (Seção 5), critério ru: "
      f"diferença máxima de {dif_repetidas:.2f} ciclo entre os ensaios.")

# Sensibilidade ao próprio limite de ru (esta é uma escolha, não só um detalhe de cálculo)
n_ru_090 = np.array([n_ruptura_ru(s, 0.90) for s in sinais.values()])
variacao_090 = 100 * (n_ru_090 / n_ru_ref - 1)      # NaN onde ru >= 0,95 nunca é atingido
nomes_ru = list(sinais)
i_min, i_max = int(np.nanargmin(variacao_090)), int(np.nanargmax(variacao_090))
print(f"\nSensibilidade ao limite de ru: com 0.90 em vez de {LIM_RU:.2f}, o N varia de "
      f"{variacao_090[i_min]:.0f}% ({nomes_ru[i_min]}) a {variacao_090[i_max]:.0f}% ({nomes_ru[i_max]}).")
print("Interpretação: o limite de ru não é neutro (o N muda mais nos ensaios curtos); por isso ele é uma "
      "decisão registrada, justificada acima, e o critério gDA acompanha como sensibilidade.")

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(ruptura["N (ru >= 0,95) - principal"],
           ruptura["N (gDA >= 7,5%) - sensibilidade"])
deslocamentos = [(4, 4), (4, -9), (-72, 4), (-72, -9)]   # evita sobrepor os nomes
for k, (_, linha) in enumerate(ruptura.dropna(subset=["N (ru >= 0,95) - principal"]).iterrows()):
    ax.annotate(linha["ensaio"], (linha["N (ru >= 0,95) - principal"], linha["N (gDA >= 7,5%) - sensibilidade"]),
                textcoords="offset points", xytext=deslocamentos[k % 4], fontsize=6,
                arrowprops={"arrowstyle": "-", "linewidth": 0.4, "color": "gray"})
ax.text(0.02, 0.02, "CP 06 - GC 85% não atinge ru >= 0,95 (fora do gráfico)", transform=ax.transAxes, fontsize=7)
ax.plot([0.1, 200], [0.1, 200], color="gray", linewidth=0.8, label="N iguais")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("N pelo critério ru >= 0,95 (principal)")
ax.set_ylabel("N pelo critério gDA >= 7,5% (sensibilidade)")
ax.set_title("Ciclo de ruptura: comparação dos critérios")
ax.legend()
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "ruptura_criterios.png", dpi=150)
plt.show()


# %% ==========================================================================
# SEÇÃO 15 - CSR MEDIDO POR ENSAIO E POR CRITÉRIO
# -----------------------------------------------------------------------------
# Problema de dados: Falta a variável de intensidade do carregamento (CSR) por
#   ensaio, medida nos dados, e o efeito do critério de ruptura nela.
# Técnica: CSR = média de |tensão cisalhante| nos picos com N >= 0,75 (exclui o
#   1º pico, na rampa inicial de carga) até a ruptura (sem o pós-ruptura),
#   dividida por sigma'v0; um valor por ensaio e por critério. Os CP 06 ficam
#   fora do ajuste das Seções 17 a 19.
# Por que essa técnica: Os CP 06 ficam fora: rompem em 3 a 4 ciclos, sem picos
#   de tensão válidos para medir o CSR (gDA) e longe do N = 15 de interesse.
# Resultado: 9 ensaios com N e CSR no ajuste (CP 01, 02 e 05, em 3 níveis de
#   CSR: cerca de 0,10, 0,15 e 0,13). N e CSR alimentam as Seções 17 a 19.
# =============================================================================
ENSAIOS_FORA_DO_AJUSTE = ["CP 06 - GC 85%", "CP 06 - GC 95%"]


def csr_medido(s, n_ruptura):
    picos = [abs(s["tau"][i]) for i, _ in s["picos_tau"]
             if N_MIN_PICOS <= numero_de_ciclos(s, i) <= n_ruptura]
    return np.mean(picos) / s["sv0"] if picos else np.nan


criterios = {"ru >= 0,95 (principal)": "N (ru >= 0,95) - principal",
             "gDA >= 7,5% (sensibilidade)": "N (gDA >= 7,5%) - sensibilidade"}

pontos = {}   # critério -> tabela com N e CSR por ensaio
for rotulo, coluna_n in criterios.items():
    tabela_c = ruptura[["ensaio", coluna_n]].rename(columns={coluna_n: "N"})
    tabela_c["CSR"] = [csr_medido(sinais[e], n) if np.isfinite(n) else np.nan
                       for e, n in zip(tabela_c["ensaio"], tabela_c["N"])]
    tabela_c["no ajuste"] = ~tabela_c["ensaio"].isin(ENSAIOS_FORA_DO_AJUSTE) & tabela_c["CSR"].notna()
    pontos[rotulo] = tabela_c
    print(f"\nCSR medido - {rotulo}")
    mostrar(tabela_c.round(3), index=False)

fig, ax = plt.subplots(figsize=(9, 6))
for (rotulo, tabela_c), cor in zip(pontos.items(), ["tab:red", "tab:blue"]):
    u = tabela_c[tabela_c["no ajuste"]]
    ax.scatter(u["N"], u["CSR"], color=cor, label=f"{rotulo} - pontos")
    fora = tabela_c[tabela_c["ensaio"].isin(ENSAIOS_FORA_DO_AJUSTE) & tabela_c["CSR"].notna()]
    if len(fora) > 0:
        ax.scatter(fora["N"], fora["CSR"], color=cor, marker="^", facecolors="none", s=80,
                   label=f"{rotulo} - CP 06 (fora do ajuste)")
ax.axvline(15, color="gray", linewidth=0.7, label="N = 15 (referência)")
ax.set_xscale("log")
ax.set_xlabel("N (número de ciclos pelo tempo) - escala log")
ax.set_ylabel("CSR medido (adimensional)")
ax.set_title("CSR x N por critério de ruptura (CP 06 fora do ajuste)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "csr_vs_N_criterios.png", dpi=150)
plt.show()


# %% ==========================================================================
# SEÇÃO 16 - e_c (ÍNDICE DE VAZIOS APÓS A CONSOLIDAÇÃO), Dr E GC
# -----------------------------------------------------------------------------
# Problema de dados: A variável "densidade após a compressão inicial" precisa
#   ser calculada a partir de H0, e0 e do recalque; na planilha, H0 está em cm
#   com rótulo "mm". A altura gravada para o cisalhamento também não segue
#   sempre a mesma convenção.
# Técnica: Leitura de H0, e0 e GC (aba Dados) e do deslocamento vertical (aba
#   DataCons); e_c = e0 - (recalque / H0)·(1 + e0), com H0 em mm. Recalque (a)
#   = última - 1ª leitura; (b) = só a última. Dr = (EMAX - e_c) / (EMAX - EMIN),
#   em %. Comparação da altura gravada com H0 - recalque (tolerância 0,02 mm).
# Por que essa técnica: Adota-se e_c porque é calculado diretamente dos dados
#   de cada ensaio (índice de vazios inicial e recalque medido). Recalque (a):
#   convenção do laboratório na aba Consol, confirmada pelo laboratório; (b),
#   comparação. O Dr só reescreve o e_c em uma escala de 0 a 100% (EMAX = 1,200
#   e EMIN = 0,622 são constantes adotadas); como é uma função linear do e_c, as
#   correlações usam o e_c. A altura gravada só afeta gama (critério gDA); o
#   critério principal (ru) e o CSR não dependem dela, então nada foi corrigido.
# Resultado: e_c vai de 0,70 a 0,95; (b) - (a) é de no máximo 0,04 em 10
#   ensaios e 0,10 no CP 05 - GC 85%. As faixas de e_c dos dois GC se
#   sobrepõem. Quanto à altura gravada: 6 ensaios batem com (b), 2 com (a), 1
#   com ambas e 2 com nenhuma; o efeito estimado em gama é de até 2,2%.
# =============================================================================
EMAX = 1.200   # índice de vazios do estado mais fofo (constante adotada)
EMIN = 0.622   # índice de vazios do estado mais denso (constante adotada)
COL_K, COL_AI = 10, 34   # colunas K e AI (índices a partir de 0) da aba Dados


def valor_rotulo(dados, rotulo, coluna):
    """Acha a célula cujo texto é o rótulo e devolve o valor da mesma linha."""
    for i in range(dados.shape[0]):
        for j in range(dados.shape[1]):
            v = dados.iat[i, j]
            if isinstance(v, str) and v.strip().rstrip(":").split(" (")[0].strip() == rotulo:
                return dados.iat[i, coluna]
    return np.nan


def ler_consolidacao(caminho):
    with pd.ExcelFile(caminho) as xls:
        dados = xls.parse([n for n in xls.sheet_names if n.strip().endswith("Dados")][0], header=None)
        cons = xls.parse([n for n in xls.sheet_names if n.strip().endswith("DataCons")][0], header=None)
    desloc = pd.to_numeric(cons[1].iloc[1:], errors="coerce").dropna()
    return {"H0 (mm)": valor_rotulo(dados, "Altura", COL_K) * 10,       # cm -> mm
            "e0": valor_rotulo(dados, "Índice de Vazios", COL_K),
            "GC (%)": valor_rotulo(dados, "Grau de Compactação", COL_K),
            "leitura inicial (mm)": desloc.iloc[0], "leitura final (mm)": desloc.iloc[-1]}


linhas = []
for arquivo in arquivos:
    nome = nome_curto(arquivo)
    linhas.append({"ensaio": nome, **ler_consolidacao(arquivo)})
consol = pd.DataFrame(linhas).set_index("ensaio")

consol["recalque (a) (mm)"] = consol["leitura final (mm)"] - consol["leitura inicial (mm)"]
consol["recalque (b) (mm)"] = consol["leitura final (mm)"]
for letra in ("a", "b"):
    consol[f"e_c ({letra})"] = (consol["e0"] - consol[f"recalque ({letra}) (mm)"]
                                / consol["H0 (mm)"] * (1 + consol["e0"]))
consol["e_c (b) - (a)"] = consol["e_c (b)"] - consol["e_c (a)"]
consol["Dr (%)"] = 100 * (EMAX - consol["e_c (a)"]) / (EMAX - EMIN)

print("Índice de vazios após a consolidação: e_c (a) = principal, e_c (b) = comparação; Dr a partir do e_c (a):\n")
mostrar(consol[["GC (%)", "e0", "H0 (mm)", "recalque (a) (mm)", "recalque (b) (mm)",
                "e_c (a)", "e_c (b)", "e_c (b) - (a)", "Dr (%)"]].round(3))
print(f"\nMaior diferença em e_c entre (b) e (a): {consol['e_c (b) - (a)'].abs().max():.3f} "
      f"({consol['e_c (b) - (a)'].abs().idxmax()})")
ec85 = consol.loc[consol["GC (%)"] < 90, "e_c (a)"]
ec95 = consol.loc[consol["GC (%)"] > 90, "e_c (a)"]
sobrepoe = ec85.min() < ec95.max() and ec95.min() < ec85.max()
print(f"\nInterpretação: e_c (a) vai de {ec85.min():.2f} a {ec85.max():.2f} no GC 85% e de {ec95.min():.2f} "
      f"a {ec95.max():.2f} no GC 95%; as faixas {'se sobrepõem' if sobrepoe else 'não se sobrepõem'}"
      + (", ou seja, o GC nominal e o e_c carregam informações diferentes." if sobrepoe else "."))

# Registro curto da inconsistência da altura: altura gravada x H0 - recalque
registro = pd.DataFrame(index=consol.index)
registro["altura gravada (mm)"] = resumo.set_index("ensaio")["altura corrigida (mm)"]
registro["H0 - (a)"] = consol["H0 (mm)"] - consol["recalque (a) (mm)"]
registro["H0 - (b)"] = consol["H0 (mm)"] - consol["recalque (b) (mm)"]


def convencao_que_bate(linha, tol=0.02):
    ok_a = abs(linha["altura gravada (mm)"] - linha["H0 - (a)"]) < tol
    ok_b = abs(linha["altura gravada (mm)"] - linha["H0 - (b)"]) < tol
    if ok_a and ok_b:
        return "(a) e (b) iguais"
    return "(a)" if ok_a else "(b)" if ok_b else "nenhuma"


registro["bate com"] = registro.apply(convencao_que_bate, axis=1)
registro["efeito em gama (%)"] = 100 * (registro["H0 - (a)"] / registro["altura gravada (mm)"] - 1)
print("\nAltura no início do cisalhamento x convenção do recalque:")
mostrar(registro.round(3))
print("\n   Contagem:", registro["bate com"].value_counts().to_dict())
print(f"   Maior efeito estimado em gama: {registro['efeito em gama (%)'].abs().max():.1f}%")
print(f"\nInterpretação: a altura gravada pelo laboratório não segue uma única convenção "
      f"({registro['bate com'].value_counts().to_dict()}); o efeito estimado em gama é de até "
      f"{registro['efeito em gama (%)'].abs().max():.1f}% e nada foi alterado.")


# %% ==========================================================================
# SEÇÃO 17 - TRANSFORMAÇÃO LOGARÍTMICA E CORRELAÇÕES
# -----------------------------------------------------------------------------
# Problema de dados: N varia de ~11 a ~120 ciclos, o que distorce medidas
#   lineares; é preciso saber como N se relaciona com o CSR e com a densidade
#   (GC e e_c).
# Técnica: Logaritmo natural (ln N, ln CSR); correlações de Pearson, Spearman e
#   Kendall (dataset.corr(method=...)) de N e ln N com CSR, GC e e_c.
# Por que essa técnica: O log reduz o peso dos ensaios longos; Pearson mede a
#   relação linear e Spearman e Kendall usam só a ordem (não supõem linearidade).
#   Com 9 observações, os três coeficientes juntos dão uma leitura mais segura
#   que um só; não se calculam p-valores.
# Resultado: N depende fortemente do CSR (ln N x CSR: Pearson -0,99, Spearman
#   -0,88, Kendall -0,72). GC e e_c têm correlações bem menores com N (|r| até
#   0,43).
# =============================================================================
NOME_PONTOS = "ru >= 0,95 (principal)"
base = pontos[NOME_PONTOS]
base = base[base["no ajuste"]].set_index("ensaio")[["N", "CSR"]].copy()
base["GC (%)"] = consol.loc[base.index, "GC (%)"]
base["e_c (a)"] = consol.loc[base.index, "e_c (a)"]
base["Dr (%)"] = consol.loc[base.index, "Dr (%)"]
base["ln N"] = np.log(base["N"])
base["ln CSR"] = np.log(base["CSR"])
print("Base da análise (9 ensaios): N pelo critério ru >= 0,95, CSR, GC (%), e_c, Dr e logaritmos:\n")
mostrar(base.round(3))

metodos = ["pearson", "spearman", "kendall"]
colunas_corr = ["N", "ln N", "CSR", "GC (%)", "e_c (a)"]
corr = {m: base[colunas_corr].corr(method=m) for m in metodos}   # uma matriz por método

linhas = []
for y in ["N", "ln N"]:
    for x in ["CSR", "GC (%)", "e_c (a)"]:
        linhas.append({"y": y, "x": x, **{m.capitalize(): corr[m].loc[x, y] for m in metodos}})
tab_simples = pd.DataFrame(linhas)
print("\nCorrelações simples (9 ensaios):\n")
mostrar(tab_simples.round(3), index=False)
lnn_csr = tab_simples[(tab_simples["y"] == "ln N") & (tab_simples["x"] == "CSR")].iloc[0]
dens = tab_simples[tab_simples["x"].isin(["GC (%)", "e_c (a)"])]
print(f"\nInterpretação: ln N tem forte correlação com o CSR (Pearson {lnn_csr['Pearson']:.2f}; "
      f"Spearman {lnn_csr['Spearman']:.2f}; Kendall {lnn_csr['Kendall']:.2f}). Com GC e e_c, a maior "
      f"correlação em módulo é {dens[['Pearson', 'Spearman', 'Kendall']].abs().max().max():.2f}.")

print("\nCorrelações entre as variáveis explicativas (para ver sobreposição):")
linhas = []
for y, x in [("CSR", "GC (%)"), ("CSR", "e_c (a)"), ("GC (%)", "e_c (a)")]:
    linhas.append({"y": y, "x": x, **{m.capitalize(): corr[m].loc[x, y] for m in metodos}})
corr_explicativas = pd.DataFrame(linhas)
mostrar(corr_explicativas.round(3), index=False)
r_csr_gc = corr_explicativas.loc[(corr_explicativas["y"] == "CSR") & (corr_explicativas["x"] == "GC (%)"), "Pearson"].iloc[0]
r_gc_ec = corr_explicativas.loc[(corr_explicativas["y"] == "GC (%)") & (corr_explicativas["x"] == "e_c (a)"), "Pearson"].iloc[0]
n_ec = tab_simples[(tab_simples["y"] == "ln N") & (tab_simples["x"] == "e_c (a)")].iloc[0]
print(f"\nInterpretação: o GC e o e_c se sobrepõem em parte (Pearson {r_gc_ec:.2f}); o CSR é "
      f"independente do GC (Pearson {r_csr_gc:.2f}), como esperado pelo desenho dos ensaios. O sinal de e_c com "
      f"ln N (Pearson {n_ec['Pearson']:+.2f}) "
      + ("é positivo (amostra mais fofa aguentando mais ciclos), contrário ao esperado, " if n_ec["Pearson"] > 0
         else "é negativo, como esperado, ")
      + "mas pequeno e confundido pelo CSR. O Dr (%) é uma função linear decrescente do e_c: tem o mesmo |r|, "
        "com o sinal trocado.")


# %% ==========================================================================
# SEÇÃO 18 - REGRESSÃO LINEAR EM ln-ln (LinearRegression)
# -----------------------------------------------------------------------------
# Problema de dados: Descrever como o CSR cai quando N cresce (lei de potência
#   CSR = a·N^(-b)) e separar o efeito do CSR do efeito da densidade, já que N
#   depende muito do CSR.
# Técnica: LinearRegression em ln-ln, ajustada com os 9 ensaios, com R2, SSE e
#   gráfico Observado x Predito (estilo das aulas). Duas regressões: (1) ln CSR
#   em função de ln N, que dá a e b e o CSR(15) = a·15^(-b), nos dois critérios
#   de ruptura; (2) ln N em função de ln CSR, cujo resíduo (observado -
#   predito) é correlacionado com GC e e_c.
# Por que essa técnica: Uma reta em ln-ln é a forma usual da lei de potência e
#   tem 2 parâmetros para 9 pontos. O resíduo é o que o CSR não explica;
#   correlacioná-lo com a densidade isola o efeito da densidade. Não há
#   normalização (MinMaxScaler): a regressão linear não precisa dela. Ajuste e
#   métricas usam os mesmos 9 ensaios, sem separação treino/teste (com 9 pontos
#   ela enfraqueceria o ajuste); portanto R2 e SSE medem o ajuste, e não a
#   previsão em dados novos (limitação registrada; a comparação treino x teste
#   está nas Seções 22 a 26, de Machine Learning).
# Resultado: Lei de potência, critério ru: a = 0,237, b = 0,174, R2 = 0,976 e
#   CSR(15) = 0,148 (gDA: 0,139). Dobrar N reduz o CSR em 11%. Os resíduos
#   ficam entre -19% e +32% em N e têm correlação pequena com GC e e_c:
#   efeito da densidade não detectado com 9 ensaios.
# =============================================================================
def ajustar_regressao(df, coluna_x, coluna_y):
    """Regressão linear de coluna_y em função de coluna_x, no estilo das aulas."""
    data = np.array(df[[coluna_x, coluna_y]])
    entrada = pd.DataFrame(data[:, [0]])
    saida = pd.DataFrame(data[:, [1]])

    Model = LinearRegression()
    model = Model.fit(entrada, saida)

    pred = pd.DataFrame(model.predict(entrada))
    r2_train = r2_score(saida, pred)
    erro = saida - pred
    sse = float((erro.to_numpy() ** 2).sum())
    return {"model": model, "entrada": entrada, "saida": saida, "pred": pred,
            "erro": erro, "R2": r2_train, "SSE": sse,
            "inclinacao": float(model.coef_[0][0]), "intercepto": float(model.intercept_[0])}


def grafico_observado_predito(ax, ajuste, titulo, ylabel):
    """Observado x Predito: pontos verdes = observado; linha tracejada azul = predito."""
    x = np.array(range(len(ajuste["saida"])))
    ax.plot(x, np.ravel(ajuste["saida"]), 'go', label='Observado')
    ax.plot(x, np.ravel(ajuste["pred"]), '--', color='blue', label='Predito')
    ax.set_xlabel("ensaios, em ordem crescente de N")
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    ax.legend()


N_REFERENCIA = 15
regressao = {}      # critério -> ajuste de ln CSR em função de ln N
fig, eixos = plt.subplots(2, 2, figsize=(14, 9))
for k, (rotulo, tabela_c) in enumerate(pontos.items()):
    usados = tabela_c[tabela_c["no ajuste"]].sort_values("N").copy()
    usados["ln N"], usados["ln CSR"] = np.log(usados["N"]), np.log(usados["CSR"])
    ajuste = ajustar_regressao(usados, "ln N", "ln CSR")
    a, b = np.exp(ajuste["intercepto"]), -ajuste["inclinacao"]
    ajuste.update({"a": a, "b": b, "CSR(15)": a * N_REFERENCIA ** (-b),
                   "N mínimo": usados["N"].min(), "n": len(usados)})
    regressao[rotulo] = ajuste

    grafico_observado_predito(eixos[0, k], ajuste, f"Observado x Predito: {rotulo}", "ln CSR")
    eixos[1, k].scatter(usados["ln N"], usados["ln CSR"], color="green", label="Observado")
    xs = np.linspace(usados["ln N"].min(), usados["ln N"].max(), 50)
    eixos[1, k].plot(xs, ajuste["intercepto"] + ajuste["inclinacao"] * xs, "--", color="blue", label="Reta ajustada")
    eixos[1, k].set_xlabel("ln N")
    eixos[1, k].set_ylabel("ln CSR")
    eixos[1, k].set_title(f"ln CSR x ln N: {rotulo}")
    eixos[1, k].legend()
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "regressao_lei_de_potencia.png", dpi=150)
plt.show()

tab_regressao = pd.DataFrame({r: {"a": v["a"], "b": v["b"], "R2": v["R2"], "SSE (em ln CSR)": v["SSE"],
                                  "n": v["n"], "N mínimo": v["N mínimo"],
                                  "CSR(15) lei de potência": v["CSR(15)"]}
                              for r, v in regressao.items()}).T
print("Regressão ln CSR = ln a - b·ln N (CSR = a·N^(-b)), 9 ensaios (sem os CP 06), LinearRegression:\n")
mostrar(tab_regressao.round(4))
criterio_principal, criterio_sensib = list(regressao)
col = "CSR(15) lei de potência"
dif = tab_regressao.loc[criterio_principal, col] - tab_regressao.loc[criterio_sensib, col]
print(f"{col}: ru - gDA = {dif:+.3f} ({100 * dif / tab_regressao.loc[criterio_sensib, col]:+.1f}%)")
b_ru = tab_regressao.loc[criterio_principal, "b"]
print(f"\nInterpretação: pela lei de potência, CSR(15) = {tab_regressao.loc[criterio_principal, col]:.3f} "
      f"no critério ru e {tab_regressao.loc[criterio_sensib, col]:.3f} no gDA. O menor N usado no ajuste é "
      f"{tab_regressao.loc[criterio_principal, 'N mínimo']:.1f}; N = {N_REFERENCIA} "
      + ("está dentro da faixa medida." if tab_regressao.loc[criterio_principal, "N mínimo"] <= N_REFERENCIA
         else "está fora da faixa medida (seria extrapolação).")
      + f" O expoente b = {b_ru:.3f} significa que dobrar N reduz o CSR em {100 * (1 - 2 ** -b_ru):.0f}%.")

# (2) ln N em função de ln CSR: resíduo x densidade
ordenada = base.sort_values("N")
ajuste_res = ajustar_regressao(ordenada, "ln CSR", "ln N")
ordenada["ln N previsto"] = np.ravel(ajuste_res["pred"])
ordenada["resíduo"] = np.ravel(ajuste_res["erro"])
ordenada["fator exp(resíduo)"] = np.exp(ordenada["resíduo"])
print(f"\nAjuste: ln N = {ajuste_res['intercepto']:.3f} + {ajuste_res['inclinacao']:.3f} * ln CSR   "
      f"(R2 = {ajuste_res['R2']:.3f}, SSE = {ajuste_res['SSE']:.4f}, n = {len(ordenada)})")
mostrar(ordenada[["GC (%)", "e_c (a)", "CSR", "N", "ln N", "ln N previsto", "resíduo",
                  "fator exp(resíduo)"]].round(3))
print(f"\nInterpretação: o ajuste explica {100 * ajuste_res['R2']:.1f}% da variação de ln N; o N observado fica entre "
      f"{100 * (np.exp(ordenada['resíduo'].min()) - 1):+.0f}% e {100 * (np.exp(ordenada['resíduo'].max()) - 1):+.0f}% "
      "do N previsto pela curva.")

print("\nCorrelação do RESÍDUO com GC e e_c:\n")
linhas = []
for x in ["GC (%)", "e_c (a)"]:
    linhas.append({"y": "resíduo", "x": x,
                   **{m.capitalize(): ordenada[["resíduo", x]].corr(method=m).loc[x, "resíduo"] for m in metodos}})
tab_res = pd.DataFrame(linhas)
mostrar(tab_res.round(3), index=False)

fig, eixos = plt.subplots(1, 3, figsize=(16, 4.8))
grafico_observado_predito(eixos[0], ajuste_res, "Observado x Predito: ln N em função de ln CSR", "ln N")
for ax, coluna in zip(eixos[1:], ["GC (%)", "e_c (a)"]):
    ax.scatter(ordenada[coluna], ordenada["resíduo"])
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_xlabel(coluna)
    ax.set_ylabel("resíduo = ln N observado - previsto (positivo: aguentou mais ciclos)")
    ax.set_title(f"Resíduo x {coluna}")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "regressao_residuos.png", dpi=150)
plt.show()

maior_r = tab_res[["Pearson", "Spearman", "Kendall"]].abs().max().max()
print(f"\nInterpretação: as correlações do resíduo com GC e com e_c são pequenas (maior |r| = {maior_r:.2f}).")
print("Conclusão: efeito da densidade NÃO DETECTADO com 9 ensaios; isso NÃO significa que a densidade "
      "não importa (com tão poucos ensaios, só efeitos grandes apareceriam).")
print("Consequência: GC 85/95 e REV são tratados como réplicas do mesmo nível de CSR na Seção 19 "
      "(hipótese de trabalho, não prova).")


# %% ==========================================================================
# SEÇÃO 19 - CURVA DE RESISTÊNCIA (SPLINE CÚBICA) E CSR EM N = 15
# -----------------------------------------------------------------------------
# Problema de dados: Obter o CSR em N = 15, valor de referência, quando nenhum
#   ensaio rompeu em exatamente 15 ciclos.
# Técnica: Médias geométricas por nível de CSR (CP 01, CP 05, CP 02), agrupando
#   GC 85/95 e REV (Seção 18), e spline cúbica (CubicSpline) de ln CSR em função
#   de ln N, avaliada em ln 15. A lei de potência (Seção 18) serve de
#   conferência por outro método.
# Por que essa técnica: Os 9 ensaios são réplicas de só 3 níveis; interpolar
#   por todos faria a curva oscilar (a saída conta os pares fora de ordem).
#   Médias geométricas (média na escala log) reduzem o ruído. Com 3 pontos a
#   spline cúbica (condição "not-a-knot") passa por todos e equivale a uma
#   parábola em ln-ln; N = 15 fica dentro do intervalo, então é interpolação.
# Resultado: CSR(15) = 0,148 (ru) e 0,141 (gDA), a até 1,6% da lei de potência
#   (0,148 e 0,139). Sem os REV, muda menos de 1%. O critério ru fica cerca de
#   5% acima do gDA.
# =============================================================================
# Nota: a lei de potência é uma conferência por outro método. Não é totalmente independente,
# porque usa os mesmos dados e os 3 níveis estão quase alinhados em escala log-log.
def nivel_de_csr(ensaio):
    """'CP 01 - GC 85' -> 'CP 01' (cada CP foi ensaiado com um CSR próprio)."""
    return ensaio.split(" - ")[0]


curvas = {}
for rotulo in criterios:
    pts = pontos[rotulo]
    pts = pts[pts["no ajuste"]].copy()
    pts["nível"] = pts["ensaio"].map(nivel_de_csr)
    pts["ln N"], pts["ln CSR"] = np.log(pts["N"]), np.log(pts["CSR"])

    # quantos pares de pontos violam a ordem esperada (CSR cai quando N cresce)?
    ordenado = pts.sort_values("ln N")
    violacoes = int((np.diff(ordenado["ln CSR"].to_numpy()) > 0).sum())

    medias = pts.groupby("nível").agg(n=("N", "size"), lnN=("ln N", "mean"),
                                      lnCSR=("ln CSR", "mean")).sort_values("lnN")
    medias["N (média geom.)"] = np.exp(medias["lnN"])
    medias["CSR (média geom.)"] = np.exp(medias["lnCSR"])
    spline = CubicSpline(medias["lnN"].to_numpy(), medias["lnCSR"].to_numpy())
    dentro = medias["lnN"].min() <= np.log(N_REFERENCIA) <= medias["lnN"].max()
    csr15_spline = float(np.exp(spline(np.log(N_REFERENCIA))))
    csr15_pot = regressao[rotulo]["CSR(15)"]
    curvas[rotulo] = {"pts": pts, "medias": medias, "spline": spline, "dentro": dentro,
                      "csr15_spline": csr15_spline, "csr15_pot": csr15_pot}

    print(f"\n{rotulo}")
    mostrar(medias[["n", "N (média geom.)", "CSR (média geom.)"]].round(3))
    print(f"  Pares de pontos fora da ordem esperada (entre os 9): {violacoes}")
    print(f"  N = {N_REFERENCIA} dentro do intervalo das médias "
          f"({medias['N (média geom.)'].min():.1f} a {medias['N (média geom.)'].max():.1f})? "
          f"{'sim' if dentro else 'NÃO - seria extrapolação'}")

comparacao = pd.DataFrame({
    rotulo: {"CSR(15) spline cúbica": curva["csr15_spline"],
             "CSR(15) lei de potência": curva["csr15_pot"]}
    for rotulo, curva in curvas.items()}).T
comparacao["spline - potência"] = comparacao["CSR(15) spline cúbica"] - comparacao["CSR(15) lei de potência"]
comparacao["diferença (%)"] = 100 * comparacao["spline - potência"] / comparacao["CSR(15) lei de potência"]
print("\nCSR(15) pela spline cúbica e pela lei de potência:")
mostrar(comparacao.round(4))
print(f"\nInterpretação: o CSR(15) pela spline cúbica é {comparacao.iloc[0]['CSR(15) spline cúbica']:.3f} "
      f"(critério ru) e {comparacao.iloc[1]['CSR(15) spline cúbica']:.3f} (gDA); a spline e a lei de potência "
      f"diferem em no máximo {comparacao['diferença (%)'].abs().max():.1f}%.")
principal_r, sensib_r = comparacao.index
dif_crit = (comparacao.loc[principal_r, "CSR(15) spline cúbica"]
            - comparacao.loc[sensib_r, "CSR(15) spline cúbica"])
pct_criterios = 100 * dif_crit / comparacao.loc[sensib_r, "CSR(15) spline cúbica"]
print(f"\nDiferença entre critérios (spline): ru - gDA = {dif_crit:+.4f} ({pct_criterios:+.1f}%)")


# Sensibilidade: CSR(15) pela spline sem os 3 ensaios REV (6 ensaios, mesmos 3 níveis de CSR)
def csr15_spline_sem_rev(pts):
    pts = pts[~pts["ensaio"].str.contains("REV")]
    m = pts.groupby("nível")[["ln N", "ln CSR"]].mean().sort_values("ln N")
    return float(np.exp(CubicSpline(m["ln N"].to_numpy(), m["ln CSR"].to_numpy())(np.log(N_REFERENCIA))))


sem_rev = {r: csr15_spline_sem_rev(c["pts"]) for r, c in curvas.items()}
pct_rev = {r: 100 * (sem_rev[r] / curvas[r]["csr15_spline"] - 1) for r in curvas}
print("\nSensibilidade: CSR(15) pela spline sem os 3 ensaios REV (6 ensaios, mesmos 3 níveis de CSR):")
for r, c in curvas.items():
    print(f"  {r}: {sem_rev[r]:.4f} (com REV: {c['csr15_spline']:.4f}; diferença {pct_rev[r]:+.2f}%)")
print(f"Interpretação: excluir os REV muda o CSR(15) em até {max(abs(v) for v in pct_rev.values()):.1f}%, "
      f"contra {abs(pct_criterios):.1f}% do efeito da escolha do critério: "
      + ("a decisão de incluir os REV é pouco relevante para o resultado."
         if max(abs(v) for v in pct_rev.values()) < abs(pct_criterios) / 3
         else "ATENÇÃO: a inclusão dos REV pesa no resultado; avaliar."))

fig, eixos = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
for ax, (rotulo, curva) in zip(eixos, curvas.items()):
    pts, medias = curva["pts"], curva["medias"]
    ax.scatter(pts["N"], pts["CSR"], color="tab:gray", label="9 ensaios (individuais)")
    ax.scatter(medias["N (média geom.)"], medias["CSR (média geom.)"], color="black",
               marker="s", s=70, label="médias dos 3 níveis de CSR")
    lnn = np.linspace(medias["lnN"].min(), medias["lnN"].max(), 200)
    ax.plot(np.exp(lnn), np.exp(curva["spline"](lnn)), color="tab:red", label="spline cúbica (ln-ln)")
    xs = np.logspace(np.log10(medias["N (média geom.)"].min()),
                     np.log10(medias["N (média geom.)"].max()), 100)
    ax.plot(xs, regressao[rotulo]["a"] * xs ** (-regressao[rotulo]["b"]), "--", color="tab:blue",
            label="lei de potência (regressão)")
    ax.axvline(N_REFERENCIA, color="gray", linewidth=0.7)
    ax.scatter([N_REFERENCIA], [curva["csr15_spline"]], color="tab:red", marker="*", s=150, zorder=5)
    ax.annotate(f"CSR(15) = {curva['csr15_spline']:.3f}", (N_REFERENCIA, curva["csr15_spline"]),
                textcoords="offset points", xytext=(8, 8), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("N (número de ciclos pelo tempo) - escala log")
    ax.set_title(rotulo)
    ax.legend(fontsize=8)
eixos[0].set_ylabel("CSR (adimensional)")
fig.suptitle("Curva de resistência: spline cúbica pelas médias dos níveis de CSR x lei de potência")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "curva_resistencia_spline.png", dpi=150)
plt.show()


# %% ==========================================================================
# SEÇÃO 20 - MACHINE LEARNING: DATASET COM UM PONTO POR CICLO
# -----------------------------------------------------------------------------
# Problema de dados: Até aqui cada ensaio virou uma linha (9 linhas): pouco para
#   treinar e testar modelos de Machine Learning. O objetivo do ML é prever a
#   razão de poropressão ru (0 = amostra intacta; perto de 1 = ruptura) a partir
#   do ciclo N e do CSR, e responder à pergunta principal: informar a densidade
#   da amostra (e_c) melhora a previsão do ru?
# Técnica: Montagem de um dataset (tabela) com uma linha por ciclo: para cada um
#   dos 9 ensaios do ajuste, lê-se o ru MÁXIMO de cada ciclo (janela de N = k -
#   0,25 a k + 0,75, que contém o pico de ru, perto de N = k + 0,5), até o ciclo de
#   ruptura inclusive (ru >= 0,95, Seção 14), cortado no instante da ruptura. Cada
#   linha usa o N da leitura do máximo. Entradas em
#   escala logarítmica (ln N e ln CSR); e_c é a medida de densidade (o GC fica
#   fora das entradas, por ser redundante com o e_c, Seção 17). Correlações de
#   Pearson, Spearman e Kendall com o ru e gráfico de ru x N. Quatro versões de
#   entradas (Seção 21): A (ln N, ln CSR, e_c), B (ln N, ln CSR, sem densidade),
#   C (N, CSR, e_c, na escala original, só para comparação) e D (híbrida: uma
#   só entrada, N / N_rup, em que N_rup é o ciclo de ruptura estimado pela
#   regressão ln N x ln CSR da Seção 18). Para a versão D, um gráfico de ru x
#   N / N_rup mostra se as curvas dos 9 ensaios se sobrepõem (e uma tabela mede
#   o quanto elas diferem em frações fixas de N_rup).
# Por que essa técnica: Cada ciclo é uma observação, o que dá centenas de linhas.
#   O custo é que as linhas do mesmo ensaio NÃO são independentes (têm o mesmo
#   CSR e e_c e o ru de um ciclo depende do anterior): ao separar treino e teste
#   (Seções 22 a 24), isso pede cuidado. A escala log vem da Seção 18: ln N e ln
#   CSR têm relação linear. O ru máximo do ciclo (e não o ru no pico de tensão) é
#   coerente com o critério de ruptura da Seção 14 (1º instante com ru >= 0,95, um
#   evento de máximo): a última linha de cada ensaio chega a 0,95, o que permite
#   comparar o N previsto com o observado (Seção 25). Usa-se só o trecho até a
#   ruptura porque depois dela o ru perde o sentido (chega a passar de 1). Os mesmos 9 ensaios das Seções 17 a
#   19 são usados (os CP 06 não têm CSR medido válido). Os ensaios longos (cerca de
#   115 ciclos) têm muito mais linhas que os curtos (cerca de 10): pesam mais no
#   ajuste e nas métricas gerais (por isso as Seções 24 e 25 também mostram cada
#   ensaio separado).
# Resultado: 510 linhas (de 11 a 118 por ensaio), sem valores ausentes. O ru máximo
#   por ciclo vai de 0,15 a 0,96 e o último ciclo de cada ensaio chega a 0,95-0,96.
#   O ru se correlaciona com o ciclo (ln N: Pearson 0,66; Spearman 0,71) e quase
#   nada com CSR, GC e e_c (|r| até 0,09: são constantes dentro de cada ensaio). Os 3
#   ensaios mais longos (CP 01) têm 68% das linhas; os CP 02, 2% cada.
#   ru x N / N_rup: com o N_rup observado, as curvas dos 9 ensaios se sobrepõem bem
#   (desvio do ru entre ensaios de 0,03 a 0,07 em N / N_rup de 0,1 a 0,9; 0,003 em 1,
#   por construção). Com o N_rup estimado pela regressão (o caso real de uso), o
#   desvio sobe para 0,04 a 0,14 e as curvas se separam na subida final (N / N_rup
#   acima de 0,75): a forma geral é comum aos ensaios, mas a precisão do N_rup
#   estimado limita a previsão.
#   Curva teórica de Seed, Martin e Lysmer (1976), alfa = 0,7 NÃO ajustado: RMSE de 0,123
#   (por ensaio, 0,085 a 0,169); mesma forma, mas abaixo do observado até N / N_rup = 0,5
#   (hipótese não testada: ru máximo do ciclo x poropressão acumulada da curva).
# =============================================================================
from sklearn import svm
from sklearn.base import clone
from sklearn.model_selection import (GridSearchCV, GroupKFold, GroupShuffleSplit,
                                     LeaveOneGroupOut, train_test_split)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeRegressor

SEMENTE = 42   # fixa os sorteios para o resultado ser reprodutível

linhas = []
for nome in base.index:
    s = sinais[nome]
    n_linha = (s["tempo"] - s["t1"]) / T_CICLO + 0.25    # N pelo tempo, em cada linha do ensaio
    n_ruptura = base.loc[nome, "N"]
    k = 1
    while k - 0.25 <= n_ruptura:       # inclui o ciclo da ruptura (o último pode ser parcial)
        # janela do ciclo k: de N = k - 0,25 a k + 0,75, cortada na ruptura (depois dela o ru perde o sentido)
        janela = np.where((n_linha >= k - 0.25) & (n_linha < k + 0.75) & (n_linha <= n_ruptura))[0]
        i = janela[np.argmax(s["ru"][janela])]           # linha do ru máximo do ciclo
        linhas.append({"ensaio": nome, "N": n_linha[i], "CSR": base.loc[nome, "CSR"],
                       "GC (%)": base.loc[nome, "GC (%)"], "e_c (a)": base.loc[nome, "e_c (a)"],
                       "ru": s["ru"][i]})
        k += 1
dataset = pd.DataFrame(linhas)
dataset["ln N"] = np.log(dataset["N"])
dataset["ln CSR"] = np.log(dataset["CSR"])

print(f"Dataset de ML: {dataset.shape[0]} linhas (ciclos) x {dataset.shape[1]} colunas, de {dataset['ensaio'].nunique()} ensaios.\n")
resumo_ml = dataset.groupby("ensaio").agg(ciclos=("N", "size"), N_max=("N", "max"), ru_min=("ru", "min"),
                                          ru_max=("ru", "max")).sort_values("ciclos")
resumo_ml["% das linhas"] = 100 * resumo_ml["ciclos"] / len(dataset)
mostrar(resumo_ml.round(3))
print("\nValores ausentes no dataset:", int(dataset.isna().sum().sum()))
print("\nEstatísticas das colunas numéricas:\n")
print(dataset.drop(columns="ensaio").describe().round(3).to_string())

colunas_corr_ml = ["N", "ln N", "CSR", "ln CSR", "GC (%)", "e_c (a)"]
corr_ru = pd.DataFrame({m.capitalize(): dataset[colunas_corr_ml + ["ru"]].corr(method=m)["ru"]
                        for m in metodos}).drop(index="ru")
print("\nCorrelação de cada variável com o ru (Pearson, Spearman, Kendall):\n")
mostrar(corr_ru.round(3))
n_longos = int((resumo_ml["ciclos"] > 100).sum())
print(f"\nInterpretação: o ru se correlaciona com o ciclo (N e ln N), e muito pouco com CSR, GC e e_c (maior |r| = "
      f"{corr_ru.drop(index=['N', 'ln N']).abs().max().max():.2f}): eles variam de ensaio para ensaio, não de ciclo para "
      f"ciclo. Os {n_longos} ensaios mais longos (mais de 100 ciclos) têm {resumo_ml.loc[resumo_ml['ciclos'] > 100, '% das linhas'].sum():.0f}% "
      f"das linhas; os mais curtos, {resumo_ml['ciclos'].min()} a {resumo_ml['ciclos'].nsmallest(2).max()} linhas cada.")

fig, ax = plt.subplots(figsize=(9, 5.5))
for nome, g in dataset.groupby("ensaio"):
    ax.plot(g["N"], g["ru"], marker=".", markersize=3, linewidth=0.8, label=nome)
ax.axhline(LIM_RU, color="gray", linewidth=0.7)
ax.set_xscale("log")
ax.set_xlabel("N (número de ciclos pelo tempo) - escala log")
ax.set_ylabel("ru (razão de poropressão)")
ax.set_title("Dataset de ML: ru ao longo dos ciclos, um ponto por ciclo")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "ml_dataset_ru_por_ciclo.png", dpi=150)
plt.show()


def estimar_nrup(ensaios_treino):
    """N_rup estimado de cada um dos 9 ensaios pela regressão ln N x ln CSR (Seção 18), ajustada
    SOMENTE com os ensaios dados (os de treino); o CSR de qualquer ensaio, treino ou teste, entra
    na reta, mas o N observado dos ensaios de teste nunca é usado."""
    ajuste_n = ajustar_regressao(base.loc[list(ensaios_treino)], "ln CSR", "ln N")
    ln_n_prev = ajuste_n["model"].predict(pd.DataFrame(base[["ln CSR"]].to_numpy()))
    return pd.Series(np.exp(np.ravel(ln_n_prev)), index=base.index)


# ru x N / N_rup: as curvas dos 9 ensaios se sobrepõem? (N_rup observado, e N_rup estimado só descritivo)
nrup_obs = base["N"]
nrup_est_todos = estimar_nrup(base.index)     # regressão com os 9 ensaios: só para descrever (sem separar teste)
fig, eixos = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
for ax, (titulo, nrup) in zip(eixos, [("N_rup observado (Seção 14)", nrup_obs),
                                      ("N_rup estimado pela regressão ln N x ln CSR (9 ensaios; só descritivo)", nrup_est_todos)]):
    for nome, g in dataset.groupby("ensaio"):
        ax.plot(g["N"] / nrup[nome], g["ru"], marker=".", markersize=3, linewidth=0.8, label=nome)
    ax.axhline(LIM_RU, color="gray", linewidth=0.7)
    ax.axvline(1, color="gray", linewidth=0.7)
    ax.set_xlabel("N / N_rup")
    ax.set_title(titulo, fontsize=10)
axes_ylabel = eixos[0].set_ylabel("ru (razão de poropressão)")
eixos[0].legend(fontsize=7)
fig.suptitle("ru em função de N / N_rup: as curvas dos 9 ensaios se sobrepõem?")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "ml_ru_x_N_sobre_Nrup.png", dpi=150)
plt.show()

fracoes = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]     # frações de N_rup em que as curvas são comparadas
linhas_s = []
for rotulo, nrup in [("N_rup observado", nrup_obs), ("N_rup estimado", nrup_est_todos)]:
    ru_em_x = pd.DataFrame({nome: np.interp(fracoes, g["N"] / nrup[nome], g["ru"], left=np.nan, right=np.nan)
                            for nome, g in dataset.groupby("ensaio")}, index=fracoes)
    for x in fracoes:
        v_x = ru_em_x.loc[x].dropna()
        linhas_s.append({"x = N/N_rup": rotulo + f", x = {x:g}", "ensaios": len(v_x), "ru médio": v_x.mean(),
                         "ru mínimo": v_x.min(), "ru máximo": v_x.max(), "desvio entre ensaios": v_x.std()})
sobreposicao = pd.DataFrame(linhas_s).set_index("x = N/N_rup")
print("\nru de cada ensaio em frações fixas de N_rup (interpolado; 'ensaios' = quantos ensaios cobrem essa fração):\n")
mostrar(sobreposicao.round(3))
dp_obs = sobreposicao.loc[[i for i in sobreposicao.index if i.startswith("N_rup observado")], "desvio entre ensaios"]
dp_est = sobreposicao.loc[[i for i in sobreposicao.index if i.startswith("N_rup estimado")], "desvio entre ensaios"]
print(f"\nInterpretação: com o N_rup observado, o desvio do ru entre os ensaios vai de {dp_obs.min():.3f} a {dp_obs.max():.3f} "
      f"nas frações de N_rup testadas (ru médio de {sobreposicao['ru médio'].min():.2f} a {sobreposicao['ru médio'].max():.2f}); com o "
      f"N_rup estimado, de {dp_est.min():.3f} a {dp_est.max():.3f}. Quanto menor o desvio, mais as curvas se sobrepõem.")


# --- Curva teórica de Seed, Martin e Lysmer (1976) sobre ru x N / N_rup -------------------------------
# Problema: a forma comum de ru x N / N_rup (acima) coincide com a curva teórica clássica da literatura?
# Técnica: ru = 1/2 + (1/pi) * arcsen[ 2 * (N / N_rup)^(1/alfa) - 1 ] (Seed, Martin e Lysmer, 1976), com
#   N_rup OBSERVADO (Seção 14). Concordância medida pelo erro médio quadrático (RMSE) entre o ru observado
#   (máximo de cada ciclo) e a curva, para os 9 ensaios juntos e por ensaio.
# ATENÇÃO: alfa = 0,7 é o valor típico da literatura e NÃO foi ajustado aos dados (nenhum parâmetro da
#   curva foi estimado com estes ensaios). A curva vai de ru = 0 (N = 0) a ru = 1 (N = N_rup); nos ensaios,
#   o ru da última linha é 0,95 (critério de ruptura), então a curva termina um pouco acima do observado.
# Resultado: RMSE geral de 0,123 (por ensaio, de 0,085 a 0,169). A curva de Seed tem a mesma forma, mas fica
#   abaixo do ru observado em todos os ensaios (erro médio de +0,07 a +0,16): a diferença é de cerca de
#   0,15 a 0,18 até metade da vida (N / N_rup <= 0,5) e some perto da ruptura (RMSE <= 0,05 acima de 0,75).
#   HIPÓTESE, NÃO TESTADA: a diferença inicial pode vir de (a) o dataset usar o ru MÁXIMO de cada ciclo, e
#   não o valor médio ou acumulado, e (b) os ensaios já terem ru alto (0,15 a 0,2) no primeiro ciclo, enquanto a
#   curva de Seed parte de ru = 0 e representa a poropressão acumulada. Não se ajustou alfa nem se refez o ru.
ALFA_SEED = 0.7                                   # valor típico da literatura (não ajustado)


def ru_seed(x, alfa=ALFA_SEED):
    """ru teórico de Seed, Martin e Lysmer (1976) em função de x = N / N_rup (x entre 0 e 1)."""
    return 0.5 + np.arcsin(2 * np.clip(x, 0, 1) ** (1 / alfa) - 1) / np.pi


dataset["x = N/N_rup (obs.)"] = dataset["N"] / dataset["ensaio"].map(nrup_obs)
dataset["ru Seed"] = ru_seed(dataset["x = N/N_rup (obs.)"])
dataset["erro Seed"] = dataset["ru"] - dataset["ru Seed"]          # observado - teórico
rmse_seed = {"9 ensaios juntos": float(np.sqrt((dataset["erro Seed"] ** 2).mean()))}
for nome, g in dataset.groupby("ensaio"):
    rmse_seed[nome] = float(np.sqrt((g["erro Seed"] ** 2).mean()))
tab_seed = pd.DataFrame({"RMSE": pd.Series(rmse_seed),
                         "erro médio (obs. - Seed)": pd.Series({"9 ensaios juntos": dataset["erro Seed"].mean(),
                                                                **{n: g["erro Seed"].mean() for n, g in dataset.groupby("ensaio")}}),
                         "linhas": pd.Series({"9 ensaios juntos": len(dataset),
                                              **{n: len(g) for n, g in dataset.groupby("ensaio")}})})
print(f"\nConcordância com a curva de Seed et al. (1976), alfa = {ALFA_SEED} (não ajustado), N_rup observado:\n")
mostrar(tab_seed.round(3))
# por faixa de x, para ver onde a curva de Seed concorda e onde não
faixas = pd.cut(dataset["x = N/N_rup (obs.)"], [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
por_faixa = dataset.groupby(faixas, observed=True)["erro Seed"].agg(["count", "mean", lambda e: np.sqrt((e ** 2).mean())])
por_faixa.columns = ["linhas", "erro médio (obs. - Seed)", "RMSE"]
print("\nPor faixa de N / N_rup (9 ensaios juntos):\n")
mostrar(por_faixa.round(3))

x_curva = np.linspace(0, 1, 400)
fig, ax = plt.subplots(figsize=(9, 6))
for nome, g in dataset.groupby("ensaio"):
    ax.plot(g["x = N/N_rup (obs.)"], g["ru"], marker=".", markersize=3, linewidth=0.8, label=nome)
ax.plot(x_curva, ru_seed(x_curva), color="black", linewidth=2.5, label=f"Seed et al. (1976), alfa = {ALFA_SEED} (não ajustado)")
ax.axhline(LIM_RU, color="gray", linewidth=0.7)
ax.set_xlabel("N / N_rup (N_rup observado, Seção 14)")
ax.set_ylabel("ru (razão de poropressão)")
ax.set_title(f"ru x N / N_rup: 9 ensaios e curva teórica de Seed et al. (RMSE geral = {rmse_seed['9 ensaios juntos']:.3f})")
ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "ml_ru_x_N_sobre_Nrup_curva_Seed.png", dpi=150)
plt.show()
print(f"\nInterpretação: com alfa = {ALFA_SEED} (sem ajuste), a curva de Seed et al. tem RMSE de {rmse_seed['9 ensaios juntos']:.3f} "
      f"em relação ao ru observado dos 9 ensaios (por ensaio, de {min(v for k, v in rmse_seed.items() if k != '9 ensaios juntos'):.3f} a "
      f"{max(v for k, v in rmse_seed.items() if k != '9 ensaios juntos'):.3f}). A curva fica abaixo do observado, sobretudo até "
      "N / N_rup = 0,5; a diferença inicial é uma hipótese não testada (ru máximo do ciclo x poropressão acumulada da curva de Seed).")


# %% ==========================================================================
# SEÇÃO 21 - MACHINE LEARNING: VERSÕES DE ENTRADAS, MODELOS E FERRAMENTAS
# -----------------------------------------------------------------------------
# Problema de dados: Treinar e comparar quatro modelos da disciplina (regressão
#   linear, árvore de decisão, SVR e rede neural MLP) sempre do mesmo jeito, com
#   as mesmas métricas, em três versões de entradas, para que as comparações
#   (com x sem densidade; escala log x original) sejam justas.
# Técnica: Entrada e saída separadas no estilo das aulas; normalização
#   MinMaxScaler(-1, 1) de entrada e saída, ajustada só no treino; GridSearchCV
#   (scoring = R2) para escolher os hiperparâmetros; funções ajustar(), prever()
#   e metricas() reutilizadas nas Seções 22 a 26; gráfico Observado x Predito.
#   Versões: A = ln N, ln CSR, e_c; B = ln N, ln CSR (nenhuma variável de
#   densidade); C = N, CSR, e_c (comparação); D = N / N_rup (híbrida: uma só
#   entrada, o número de ciclos em relação ao ciclo de ruptura estimado pela
#   regressão da Seção 18; essa regressão é refeita em cada rodada só com os
#   ensaios de treino). A x B responde se a densidade melhora a previsão; A x C,
#   se a escala log ajuda; D, se a curva ru x N / N_rup é comum aos ensaios.
#   Também define o SVR de grade ampliada, só como comparação.
# Por que essa técnica: Funções evitam repetir o mesmo código por modelo, versão e
#   esquema de separação. Diferenças em relação à aula, registradas: (1) o teste
#   é normalizado com transform (escala aprendida no treino), e não com
#   fit_transform; (2) usa-se a melhor configuração do GridSearch (rank 1); (3)
#   random_state fixo; (4) a árvore não precisa de normalização, mas é
#   normalizada igual aos demais por uniformidade (não altera o resultado). Como
#   na aula, a normalização é feita antes do GridSearch (a escala vê todo o
#   treino, não só cada dobra da validação).
# Resultado: Quatro versões e quatro modelos com suas grades definidos (mais o SVR
#   de grade ampliada, só como comparação); nada é treinado ainda. O resultado
#   principal usa sempre as grades da aula.
# =============================================================================
colunas_todas = ["N", "ln N", "CSR", "ln CSR", "e_c (a)"]
data = np.array(dataset[colunas_todas + ["ru"]], dtype=float)
entrada = pd.DataFrame(data[:, 0:5], columns=colunas_todas)
saida = pd.DataFrame(data[:, [5]], columns=["ru"])
grupos = dataset["ensaio"].to_numpy()      # a que ensaio pertence cada linha

versoes = {"A": ["ln N", "ln CSR", "e_c (a)"],
           "B": ["ln N", "ln CSR"],
           "C": ["N", "CSR", "e_c (a)"],
           "D": ["N/N_rup"]}
descricao_versao = {"A": "A: ln N, ln CSR, e_c", "B": "B: ln N, ln CSR (sem densidade)",
                    "C": "C: N, CSR, e_c (comparação)", "D": "D: N / N_rup (híbrida)"}


def entrada_versao(colunas, ensaios_treino):
    """Tabela de entradas da versão pedida. Nas versões A, B e C são colunas prontas do dataset.
    Na versão D (híbrida), a única entrada é x = N / N_rup, em que N_rup é o ciclo de ruptura ESTIMADO
    pela regressão ln N x ln CSR da Seção 18, reajustada só com os ensaios de treino dados
    (estimar_nrup): o N observado dos ensaios de teste nunca entra, então não há vazamento."""
    if colunas == ["N/N_rup"]:
        nrup = estimar_nrup(ensaios_treino).reindex(grupos).to_numpy()
        return pd.DataFrame({"N/N_rup": entrada["N"].to_numpy() / nrup})
    return entrada[colunas]

# GRADES DE HIPERPARÂMETROS: partem das grades usadas nas aulas (notebooks AD_Regressão,
# IA_SVM_Regressão e IA_RNA_Regressão) e as diferenças estão todas listadas aqui:
#   Regressão linear: sem grade (como na aula).
#   Árvore  - aula: criterion [squared_error, friedman_mse, absolute_error], max_depth [3, 5, 8],
#             min_samples_split [2, 4], min_samples_leaf [1, 3, 5].
#             Retirado: friedman_mse, que a versão atual do scikit-learn (1.9.1) não aceita mais na
#             árvore de regressão (os 18 ajustes com ele dariam erro).
#             Acrescentado: max_depth = None (árvore sem limite de profundidade). Motivo: com a grade da
#             aula, o melhor valor foi sempre o maior da grade (max_depth = 8), sinal de que a grade
#             terminava cedo demais.
#   SVR     - aula: C [0.2, 0.5, 1], kernel [linear, sigmoid, rbf] (gamma não é escolhido: fica o padrão).
#             Acrescentado: C = 10 e 100. Motivo: com a grade da aula, o melhor C foi o maior da grade
#             (C = 1) em vários ajustes, sinal de que a grade terminava cedo demais. gamma não foi
#             acrescentado (continua o padrão, como na aula).
#   MLP     - aula: hidden_layer_sizes [(6,), (6, 10), (20,), (6, 6)], activation [logistic, tanh],
#             solver [lbfgs, sgd, adam], learning_rate [constant, adaptive]. Os mesmos valores, sem
#             acréscimos. Só a forma muda: learning_rate só tem efeito com solver = 'sgd', então a
#             grade é dividida em duas partes (lbfgs e adam; sgd com os dois learning_rate), o que
#             evita ajustes repetidos e dá os mesmos modelos.
#             max_iter = 10000 (padrão: 200): com poucas iterações o solver avisa que não convergiu.
# modelo -> (estimador, grade de hiperparâmetros ou None quando não há o que escolher)
modelos = {
    "Regressão linear": (LinearRegression(), None),
    "Árvore": (DecisionTreeRegressor(random_state=SEMENTE),
               [{"criterion": ["squared_error", "absolute_error"],
                 "max_depth": [3, 5, 8, None], "min_samples_split": [2, 4], "min_samples_leaf": [1, 3, 5]}]),
    "SVR": (svm.SVR(),
            [{"C": [0.2, 0.5, 1, 10, 100], "kernel": ["linear", "sigmoid", "rbf"]}]),
    "MLP": (MLPRegressor(max_iter=10000, random_state=SEMENTE),
            [{"hidden_layer_sizes": [(6,), (6, 10), (20,), (6, 6)], "activation": ["logistic", "tanh"],
              "solver": ["lbfgs", "adam"]},
             {"hidden_layer_sizes": [(6,), (6, 10), (20,), (6, 6)], "activation": ["logistic", "tanh"],
              "solver": ["sgd"], "learning_rate": ["constant", "adaptive"]}]),
}


# COMPARAÇÃO: grade ampliada do SVR (usada numa rodada anterior deste trabalho). Acrescenta o parâmetro gamma
# (do kernel rbf) e C = 0,1 a 100. NÃO é o resultado principal (que usa as grades da aula acima); entra na
# tabela final como uma linha extra por versão, "SVR (grade ampliada)". O gamma é escolhido apenas pelo
# GridSearchCV, dentro dos ensaios de TREINO de cada esquema (o resultado do teste nunca é olhado para escolher).
modelos_amplos = {
    "SVR (grade ampliada)": (svm.SVR(),
                             [{"kernel": ["rbf"], "C": [0.1, 1, 10, 100], "gamma": [0.1, 1, 10]},
                              {"kernel": ["linear", "sigmoid"], "C": [0.1, 1, 10, 100]}]),
}


def ajustar(Model, parametros, train_ent, train_sai, cv=None, grupos_treino=None):
    """Normaliza o treino, escolhe hiperparâmetros (se houver grade) e treina o modelo."""
    scaler1 = MinMaxScaler(feature_range=(-1, 1))
    train_entn = scaler1.fit_transform(train_ent)
    scaler2 = MinMaxScaler(feature_range=(-1, 1))
    train_sain = np.ravel(scaler2.fit_transform(train_sai))

    melhores, melhor_r2_cv = {}, np.nan
    if parametros is not None:
        grid = GridSearchCV(estimator=Model, param_grid=parametros, scoring='r2', cv=cv)
        grid.fit(train_entn, train_sain, groups=grupos_treino)
        melhores, melhor_r2_cv = grid.best_params_, grid.best_score_
        Model = clone(Model).set_params(**melhores)        # melhor configuração
    model = Model.fit(train_entn, train_sain)
    return {"model": model, "scaler1": scaler1, "scaler2": scaler2, "params": melhores,
            "R2 validação cruzada": melhor_r2_cv}


def prever(ajuste, ent):
    """Normaliza (com a escala do treino), prediz e desnormaliza."""
    entn = ajuste["scaler1"].transform(ent)
    pred_n = ajuste["model"].predict(entn)
    return np.ravel(ajuste["scaler2"].inverse_transform(pd.DataFrame(pred_n)))


def metricas(sai, pred):
    """R2 e SSE (soma dos quadrados dos erros) na escala original do ru."""
    obs = np.ravel(sai)
    erro = obs - pred
    return r2_score(obs, pred), float((erro ** 2).sum())


def rodar_esquema(colunas, idx_train, idx_test, cv, grupos_treino=None, modelos_usados=None):
    """Treina os modelos (os 4 principais, ou os dados em modelos_usados) com as colunas dadas; devolve as
    métricas de treino e de teste de cada um. Na versão D, N_rup é estimado só com os ensaios do treino."""
    resultados = {}
    ent_versao = entrada_versao(colunas, set(grupos[idx_train]))
    train_ent, test_ent = ent_versao.iloc[idx_train], ent_versao.iloc[idx_test]
    train_sai, test_sai = saida.iloc[idx_train], saida.iloc[idx_test]
    for nome_modelo, (Model, parametros) in (modelos_usados or modelos).items():
        aj = ajustar(Model, parametros, train_ent, train_sai, cv=cv, grupos_treino=grupos_treino)
        pred_tr, pred_te = prever(aj, train_ent), prever(aj, test_ent)
        r2_tr, sse_tr = metricas(train_sai, pred_tr)
        r2_te, sse_te = metricas(test_sai, pred_te)
        resultados[nome_modelo] = {"params": aj["params"], "R2 validação cruzada": aj["R2 validação cruzada"],
                                   "R2 treino": r2_tr, "SSE treino": sse_tr,
                                   "R2 teste": r2_te, "SSE teste": sse_te,
                                   "obs treino": np.ravel(train_sai), "pred treino": pred_tr,
                                   "obs teste": np.ravel(test_sai), "pred teste": pred_te}
    return resultados


def tabela_esquema(res_versoes):
    """Uma tabela com uma linha por (versão, modelo)."""
    linhas_t = {}
    for v, res in res_versoes.items():
        for nome_modelo, r in res.items():
            linhas_t[(v, nome_modelo)] = {"R2 val. cruzada": r["R2 validação cruzada"], "R2 treino": r["R2 treino"],
                                          "R2 teste": r["R2 teste"], "SSE treino": r["SSE treino"],
                                          "SSE teste": r["SSE teste"], "hiperparâmetros": str(r["params"])}
    return pd.DataFrame(linhas_t).T


def grafico_ml(resultados, arquivo, titulo):
    """Observado x Predito (estilo das aulas): uma linha de painéis por modelo; treino e teste."""
    fig, eixos = plt.subplots(len(resultados), 2, figsize=(15, 3.2 * len(resultados)))
    for linha_ax, (nome_modelo, r) in zip(eixos, resultados.items()):
        for ax, parte in zip(linha_ax, ["treino", "teste"]):
            obs, pred = r[f"obs {parte}"], r[f"pred {parte}"]
            x = np.array(range(len(obs)))
            ax.plot(x, obs, 'go', markersize=3, label='Observado')
            ax.plot(x, pred, '--', color='blue', linewidth=0.8, label='Predito')
            ax.set_title(f"{nome_modelo} - {parte}: R2 = {r[f'R2 {parte}']:.3f}, SSE = {r[f'SSE {parte}']:.2f}")
            ax.set_xlabel("linhas (ciclos), na ordem do dataset")
            ax.set_ylabel("ru")
            ax.legend(fontsize=7)
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / arquivo, dpi=130)
    plt.show()


print("Versões de entradas:")
for v, cols in versoes.items():
    print(f" - {descricao_versao[v]}  -> colunas {cols}")
print("\nModelos e grades de hiperparâmetros (GridSearchCV, scoring = R2):\n")
for nome_modelo, (Model, parametros) in modelos.items():
    print(f" - {nome_modelo}: {Model.__class__.__name__}; grade: {parametros if parametros else 'nenhuma (sem hiperparâmetros)'}")
print(f"\nComparação (fora do resultado principal): {', '.join(modelos_amplos)}; grade: {list(modelos_amplos.values())[0][1]}")
print(f"\nInterpretação: 4 versões de entradas, 1 saída (ru), {len(entrada)} linhas e 4 modelos (mais o SVR de grade ampliada, "
      "só como comparação) prontos para as Seções 22 a 24.")


# %% ==========================================================================
# SEÇÃO 22 - ML, ESQUEMA 1: TREINO E TESTE SORTEADOS POR LINHA (ESTILO DA AULA)
# -----------------------------------------------------------------------------
# Problema de dados: Medir se os modelos acertam o ru em dados que não viram no
#   treino.
# Técnica: train_test_split(test_size=0.3) sorteando linhas (ciclos) ao acaso;
#   GridSearchCV com cv=5; R2, SSE e gráfico Observado x Predito de treino e de
#   teste, para os 4 modelos e as versões A, B e C (o sorteio é o mesmo nas três).
# Por que essa técnica: É a receita da aula. Mas aqui ela tem um defeito: ciclos
#   vizinhos do mesmo ensaio são quase iguais, e o sorteio põe uns no treino e
#   outros no teste, então o modelo "já viu" o ensaio (vazamento de dados). O
#   R2 de teste tende a ficar otimista. Este esquema serve de comparação para os
#   Esquemas 2 e 3, que separam por ensaio.
# Resultado: R2 de teste, versão A: árvore 0,96 (treino 1,00), MLP 0,82, regressão
#   linear 0,78, SVR 0,76. Versão B (sem densidade): árvore 0,96, MLP 0,93, regressão
#   linear 0,78, SVR 0,76. Versão C: 0,73 a 0,95. Os 9 ensaios aparecem no treino e
#   no teste: o teste fica perto do treino (vazamento), então os valores são
#   otimistas. Versão D (N / N_rup): 0,81 (árvore) a 0,85 (regressão linear, SVR,
#   MLP). SVR de grade ampliada (comparação): A 0,76; B 0,81; C 0,72; D 0,85.
# =============================================================================
idx_train, idx_test = train_test_split(np.arange(len(dataset)), test_size=0.3, random_state=SEMENTE)
idx_train, idx_test = np.sort(idx_train), np.sort(idx_test)    # só para o gráfico ficar legível
print(f"Treino: {len(idx_train)} linhas; teste: {len(idx_test)} linhas (sorteadas ao acaso).")
print(f"Ensaios no treino: {len(set(grupos[idx_train]))}; no teste: {len(set(grupos[idx_test]))} "
      "(todos aparecem nos dois: vazamento).\n")

res1 = {v: rodar_esquema(cols, idx_train, idx_test, cv=5) for v, cols in versoes.items()}
tab1 = tabela_esquema(res1)
mostrar(tab1.round(4))
res1_amp = {v: rodar_esquema(cols, idx_train, idx_test, cv=5, modelos_usados=modelos_amplos) for v, cols in versoes.items()}
tab1_amp = tabela_esquema(res1_amp)
print("\nComparação: SVR com a grade ampliada (gamma e C escolhidos pelo GridSearchCV só no treino):\n")
mostrar(tab1_amp.round(4))
for v in ["A", "B"]:
    grafico_ml(res1[v], f"ml_esquema1_versao{v}.png", f"Esquema 1 (teste sorteado por linha) - versão {descricao_versao[v]}")
r2_1 = tab1["R2 teste"].astype(float)
print(f"\nInterpretação: no teste sorteado por linha, o R2 de teste vai de {r2_1.min():.3f} a {r2_1.max():.3f} nas "
      f"quatro versões; o melhor é {r2_1.idxmax()[1]} (versão {r2_1.idxmax()[0]}). Este teste é otimista "
      "(vazamento entre ciclos do mesmo ensaio).")


# %% ==========================================================================
# SEÇÃO 23 - ML, ESQUEMA 2: TREINO E TESTE SEPARADOS POR ENSAIO
# -----------------------------------------------------------------------------
# Problema de dados: Medir o desempenho em ensaios inéditos, que é o uso real do
#   modelo (prever o comportamento de uma amostra nova), sem vazamento.
# Técnica: GroupShuffleSplit(test_size=0.3): sorteia ensaios inteiros (e não
#   linhas) para o teste; GridSearchCV com GroupKFold (as dobras da validação
#   cruzada também separam ensaios); mesmas métricas e gráficos do Esquema 1.
# Por que essa técnica: Boa prática além da aula (justificada pelo vazamento do
#   Esquema 1): o teste só vale se os ensaios do teste forem totalmente
#   desconhecidos para o modelo. Com 9 ensaios, o teste fica com apenas 3 e o
#   resultado depende de quais foram sorteados; o Esquema 3 reforça a avaliação.
# Resultado: Teste com CP 01 - GC 85% - REV, CP 05 - GC 85% e CP 05 - GC 95%. R2 de
#   teste, versão A: árvore 0,80, SVR 0,79, regressão linear 0,77, MLP 0,71; versão
#   B: árvore 0,79, MLP 0,78, regressão linear 0,77, SVR 0,76. O teste fica bem
#   abaixo do treino na árvore (B: 1,00 -> 0,79) e na MLP da versão B (0,94 no Esq.
#   1 -> 0,78): overfitting, que o Esquema 1 não mostrava. A versão C vai de 0,62 a 0,80.
#   Versão D: MLP 0,84, regressão linear 0,82, SVR 0,80, árvore 0,79. SVR de grade
#   ampliada (comparação): A 0,65; B 0,86; C 0,61; D 0,80.
# =============================================================================
divisor = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=SEMENTE)
idx_train2, idx_test2 = next(divisor.split(entrada, saida, grupos))
print(f"Treino: {len(idx_train2)} linhas, ensaios {sorted(set(grupos[idx_train2]))}")
print(f"Teste:  {len(idx_test2)} linhas, ensaios {sorted(set(grupos[idx_test2]))}\n")

res2 = {v: rodar_esquema(cols, idx_train2, idx_test2, cv=GroupKFold(n_splits=3), grupos_treino=grupos[idx_train2])
        for v, cols in versoes.items()}
tab2 = tabela_esquema(res2)
mostrar(tab2.round(4))
res2_amp = {v: rodar_esquema(cols, idx_train2, idx_test2, cv=GroupKFold(n_splits=3), grupos_treino=grupos[idx_train2],
                             modelos_usados=modelos_amplos) for v, cols in versoes.items()}
tab2_amp = tabela_esquema(res2_amp)
print("\nComparação: SVR com a grade ampliada (gamma e C escolhidos pelo GridSearchCV só nos ensaios de treino):\n")
mostrar(tab2_amp.round(4))
for v in ["A", "B"]:
    grafico_ml(res2[v], f"ml_esquema2_versao{v}.png", f"Esquema 2 (teste com ensaios inteiros) - versão {descricao_versao[v]}")
r2_2 = tab2["R2 teste"].astype(float)
print(f"\nInterpretação: no teste por ensaio, o R2 de teste vai de {r2_2.min():.3f} a {r2_2.max():.3f}; o melhor é "
      f"{r2_2.idxmax()[1]} (versão {r2_2.idxmax()[0]}).")


# %% ==========================================================================
# SEÇÃO 24 - ML, ESQUEMA 3: UM ENSAIO DE FORA POR VEZ (LeaveOneGroupOut)
# -----------------------------------------------------------------------------
# Problema de dados: O teste do Esquema 2 tem só 3 ensaios e depende do sorteio.
#   É preciso uma avaliação mais estável e que use todos os ensaios como teste.
# Técnica: LeaveOneGroupOut: 9 rodadas; em cada uma, um ensaio inteiro fica de
#   fora para teste e os outros 8 treinam o modelo (hiperparâmetros fixos: os
#   escolhidos no Esquema 2). O R2 geral é calculado JUNTANDO as previsões das 9
#   rodadas (as 506 linhas) e comparando com o observado; o SSE geral é a soma. Por
#   ensaio, calculam-se também o R2 e o SSE de cada ensaio deixado de fora (o
#   R2 de um ensaio usa a média do próprio ensaio como referência, por isso pode
#   ser negativo). O R2 de treino é a média do R2 de treino das 9 rodadas.
# Por que essa técnica: Cada ensaio é previsto por um modelo que nunca o viu, e
#   todos os 9 passam pelo teste. O R2 geral juntando as previsões dá mais peso
#   aos ensaios longos (que têm mais linhas); a tabela por ensaio mostra cada
#   um com o mesmo peso. Limitação: os hiperparâmetros foram escolhidos com 6 dos
#   9 ensaios (Esquema 2), então há uma pequena folga a favor.
# Resultado: R2 geral (previsões juntas), versão A: regressão linear 0,74, árvore
#   0,68, MLP 0,66, SVR 0,65; versão B: MLP 0,77, regressão linear 0,76, SVR 0,75,
#   árvore 0,68; versão C: 0,57 a 0,68. A média dos R2 por ensaio é menor (B: 0,56
#   a 0,70; A, árvore: 0,49). Por ensaio, a árvore tem R2 negativo (A: -0,15 no CP 02
#   - GC 95%; B: -0,57 no CP 05 - GC 95% - REV) e R2 de 0,96 a 0,98 nos CP 01. Os
#   modelos mais suaves (regressão linear, SVR, MLP) ficam entre 0,22 e 0,90 nos
#   ensaios; na versão B, os mais difíceis são os CP 02 e o CP 05 - GC 95% (0,39 a
#   0,63). Versão D: MLP 0,84, regressão linear 0,83, SVR 0,82, árvore 0,80 (R2 de
#   treino de 0,87 a 0,91: diferença treino x teste de 0,03 a 0,10). SVR de
#   grade ampliada (comparação): A 0,65; B 0,85; C 0,59; D 0,82.
# =============================================================================
logo = LeaveOneGroupOut()
ensaios_ml = list(resumo_ml.index)     # em ordem crescente de número de ciclos


def rodar_logo(cols, Model, params_fixos):
    """Esquema 3 para uma versão (colunas) e um modelo, com hiperparâmetros fixos (os do Esquema 2).
    Em cada rodada, a versão D reestima N_rup só com os 8 ensaios de treino."""
    Model_fixo = clone(Model).set_params(**params_fixos)
    pred = np.zeros(len(entrada))
    r2_treinos, ajustes = [], {}
    for idx_tr, idx_te in logo.split(entrada, saida, grupos):
        ens_treino = set(grupos[idx_tr])
        ent_versao = entrada_versao(cols, ens_treino)
        aj = ajustar(Model_fixo, None, ent_versao.iloc[idx_tr], saida.iloc[idx_tr])
        pred[idx_te] = prever(aj, ent_versao.iloc[idx_te])
        r2_treinos.append(metricas(saida.iloc[idx_tr], prever(aj, ent_versao.iloc[idx_tr]))[0])
        aj["N_rup estimado do teste"] = float(estimar_nrup(ens_treino)[grupos[idx_te][0]])   # usado na Seção 25 (versão D)
        ajustes[grupos[idx_te][0]] = aj
    r2_geral, sse_geral = metricas(saida, pred)
    obs_ru = np.ravel(saida)
    r2_ens = {e: metricas(obs_ru[grupos == e], pred[grupos == e])[0] for e in ensaios_ml}
    sse_ens = {e: metricas(obs_ru[grupos == e], pred[grupos == e])[1] for e in ensaios_ml}
    return {"R2 treino": float(np.mean(r2_treinos)), "R2 teste": r2_geral, "SSE teste": sse_geral,
            "R2 médio dos ensaios": float(np.mean(list(r2_ens.values()))),
            "R2 por ensaio": r2_ens, "SSE por ensaio": sse_ens, "pred": pred, "ajustes": ajustes}


res3 = {v: {m: rodar_logo(cols, Model, res2[v][m]["params"]) for m, (Model, parametros) in modelos.items()}
        for v, cols in versoes.items()}
res3_amp = {v: {m: rodar_logo(cols, Model, res2_amp[v][m]["params"]) for m, (Model, parametros) in modelos_amplos.items()}
            for v, cols in versoes.items()}

linhas_t = {(v, m): {"R2 treino (média das rodadas)": r["R2 treino"], "R2 geral (previsões juntas)": r["R2 teste"],
                     "média dos R2 por ensaio": r["R2 médio dos ensaios"], "SSE geral": r["SSE teste"]}
            for v, res in res3.items() for m, r in res.items()}
tab3 = pd.DataFrame(linhas_t).T
print("R2 do Esquema 3: geral (previsões dos 9 ensaios juntas) x média dos R2 de cada ensaio:\n")
mostrar(tab3.round(4))
tab3_amp = pd.DataFrame({(v, m): {"R2 treino (média das rodadas)": r["R2 treino"], "R2 geral (previsões juntas)": r["R2 teste"],
                                  "média dos R2 por ensaio": r["R2 médio dos ensaios"], "SSE geral": r["SSE teste"]}
                         for v, res in res3_amp.items() for m, r in res.items()}).T
print("\nComparação: SVR com a grade ampliada (hiperparâmetros do Esquema 2, escolhidos só nos ensaios de treino dele):\n")
mostrar(tab3_amp.round(4))
print("\nHiperparâmetros escolhidos pelo GridSearchCV para o SVR de grade ampliada (esquemas 1, 2; o 3 usa os do 2):")
for v in versoes:
    print(f" - versão {v}: esq. 1 {res1_amp[v]['SVR (grade ampliada)']['params']} | esq. 2 {res2_amp[v]['SVR (grade ampliada)']['params']}")

for v in ["A", "B"]:
    print(f"\nVersão {descricao_versao[v]}: R2 de cada ensaio deixado de fora")
    mostrar(pd.DataFrame({m: r["R2 por ensaio"] for m, r in res3[v].items()}).round(3))
    print(f"\nVersão {descricao_versao[v]}: SSE de cada ensaio deixado de fora (nº de linhas na 1ª coluna)")
    tab_sse = pd.DataFrame({m: r["SSE por ensaio"] for m, r in res3[v].items()})
    tab_sse.insert(0, "linhas", resumo_ml["ciclos"])
    mostrar(tab_sse.round(3))

fig, eixos = plt.subplots(2, 2, figsize=(12, 10))
paleta = sns.color_palette("tab10", n_colors=len(ensaios_ml))
for ax, (nome_modelo, r) in zip(eixos.ravel(), res3["A"].items()):
    for cor, e in zip(paleta, ensaios_ml):
        ax.scatter(np.ravel(saida)[grupos == e], r["pred"][grupos == e], s=8, color=cor, label=e)
    ax.plot([0, 1], [0, 1], color="gray", linewidth=0.8)
    ax.set_xlabel("ru observado")
    ax.set_ylabel("ru predito")
    ax.set_title(f"{nome_modelo}: R2 geral = {r['R2 teste']:.3f}")
eixos[0, 0].legend(fontsize=6)
fig.suptitle(f"Esquema 3, versão {descricao_versao['A']}: um ensaio de fora por vez (linha cinza = previsão perfeita)")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "ml_esquema3_versaoA.png", dpi=130)
plt.show()
r2_3 = tab3["R2 geral (previsões juntas)"].astype(float)
print(f"\nInterpretação: com cada ensaio previsto sem ser visto no treino, o R2 geral vai de {r2_3.min():.3f} a "
      f"{r2_3.max():.3f}; o melhor é {r2_3.idxmax()[1]} (versão {r2_3.idxmax()[0]}). O R2 de cada ensaio, com a média do "
      "próprio ensaio como referência, é bem menor e varia muito mais.")


# %% ==========================================================================
# SEÇÃO 25 - ML: MELHOR MODELO DO ESQUEMA 3, ru x N E CICLO PREVISTO DE RUPTURA
# -----------------------------------------------------------------------------
# Problema de dados: O R2 resume o erro, mas o que interessa é se o modelo prevê o
#   ciclo em que a amostra rompe (ru >= 0,95), comparado com o observado.
# Técnica: Entre as versões A e B e os 4 modelos, escolhe-se o de maior R2 geral
#   do Esquema 3. Para cada ensaio deixado de fora, usa-se o modelo treinado nos
#   outros 8 para prever o ru em N = 1,25; 2,25... até 500,25 (inclusive além do
#   que o ensaio mediu). O N previsto de ruptura é o primeiro em que o ru previsto
#   chega a 0,95 (interpolação linear entre ciclos). Gráfico ru x N (observado x
#   previsto) por ensaio e tabela N observado x N previsto.
# Por que essa técnica: Compara o modelo com o resultado de interesse do trabalho
#   (o ciclo de ruptura, N, Seção 14), e não só com o ru. Os ensaios só têm
#   dados até a ruptura; a previsão além dela mostra onde o modelo cruzaria 0,95.
# Resultado: Melhor modelo: MLP, versão B (R2 geral = 0,77). O ciclo de ruptura
#   previsto fica muito acima do observado: de +280% (CP 05 - GC 85%) a +1177% (CP 02 -
#   GC 85%: 11 observado, 141 previsto), mediana +433%; em 2 dos 3 CP 01 o ru
#   previsto nem chega a 0,95 até N = 500. O ML acompanha a forma geral do ru, mas não
#   prevê o ciclo de ruptura. O modelo parece não reproduzir a subida final do ru
#   (hipótese, não testada).
#   Parte 2, versão D (x = N / N_rup; MLP, R2 geral 0,843): o erro do N previsto cai
#   para 7% a 82% em módulo (mediana 52%, contra 433% nas versões A e B); os 9 ensaios chegam a 0,95 e
#   8 dos 9 são previstos tarde (de +27% a +82%; só o CP 05 - GC 85% sai cedo, -7%).
#   A regressão ln N x ln CSR sozinha estima o N_rup com erro de 3% a 27% (mediana
#   10%): melhor que o ML. O ganho de R2 da versão D vem de usar o N_rup da regressão
#   como escala, e não de o ML prever a ruptura.
# =============================================================================
candidatos = [(v, m) for v in ["A", "B"] for m in modelos]
v_melhor, m_melhor = max(candidatos, key=lambda vm: res3[vm[0]][vm[1]]["R2 teste"])
cols_melhor = versoes[v_melhor]
print(f"Melhor modelo do Esquema 3 (versões A e B): {m_melhor}, versão {descricao_versao[v_melhor]} "
      f"(R2 geral = {res3[v_melhor][m_melhor]['R2 teste']:.3f}).\n")

N_GRADE = np.arange(1, 501) + 0.25
ensaios_por_n = list(base.sort_values("N").index)
linhas_t, curvas_pred = [], {}
for e in ensaios_por_n:
    aj = res3[v_melhor][m_melhor]["ajustes"][e]
    csr_e, ec_e = base.loc[e, "CSR"], base.loc[e, "e_c (a)"]
    grade = pd.DataFrame({"N": N_GRADE, "ln N": np.log(N_GRADE), "CSR": csr_e, "ln CSR": np.log(csr_e),
                          "e_c (a)": ec_e})
    pred_grade = prever(aj, grade[cols_melhor])
    curvas_pred[e] = pred_grade
    acima = np.where(pred_grade >= LIM_RU)[0]
    if len(acima) == 0:
        n_prev = np.nan
    elif acima[0] == 0:
        n_prev = N_GRADE[0]
    else:
        j = acima[0]
        n_prev = N_GRADE[j - 1] + (LIM_RU - pred_grade[j - 1]) / (pred_grade[j] - pred_grade[j - 1]) * (N_GRADE[j] - N_GRADE[j - 1])
    linhas_t.append({"ensaio": e, "N observado": base.loc[e, "N"], "N previsto": n_prev})
tab_n = pd.DataFrame(linhas_t).set_index("ensaio")
tab_n["diferença (%)"] = 100 * (tab_n["N previsto"] / tab_n["N observado"] - 1)
print(f"N em que o ru previsto atinge {LIM_RU:.2f} (NaN = não atinge até N = {N_GRADE[-1]:.0f}), comparado com o N observado:\n")
mostrar(tab_n.round(2))

fig, eixos = plt.subplots(3, 3, figsize=(16, 12))
for ax, e in zip(eixos.ravel(), ensaios_por_n):
    g = dataset[dataset["ensaio"] == e]
    n_obs, n_prev = tab_n.loc[e, "N observado"], tab_n.loc[e, "N previsto"]
    limite_x = 1.4 * max(n_obs, n_prev if np.isfinite(n_prev) else 0)
    mascara = N_GRADE <= limite_x
    ax.plot(g["N"], g["ru"], 'go', markersize=3, label='Observado')
    ax.plot(N_GRADE[mascara], curvas_pred[e][mascara], '--', color='blue', label='Predito')
    ax.axhline(LIM_RU, color="gray", linewidth=0.7)
    ax.axvline(n_obs, color="green", linewidth=0.7)
    if np.isfinite(n_prev):
        ax.axvline(n_prev, color="blue", linewidth=0.7)
    ax.set_title(f"{e}: N obs. {n_obs:.1f} | N prev. {n_prev:.1f}", fontsize=9)
    ax.set_xlabel("N")
    ax.set_ylabel("ru")
    ax.legend(fontsize=7, loc="lower right")
fig.suptitle(f"Esquema 3, {m_melhor}, versão {descricao_versao[v_melhor]}: ru x N de cada ensaio deixado de fora")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "ml_melhor_modelo_ru_x_N.png", dpi=130)
plt.show()
erro_n = tab_n["diferença (%)"].abs()
print(f"\nInterpretação: o ciclo de ruptura previsto difere do observado em {erro_n.min():.0f}% a {erro_n.max():.0f}% "
      f"(mediana {erro_n.median():.0f}%); em {int(tab_n['N previsto'].isna().sum())} ensaio(s) o ru previsto não chega a "
      f"{LIM_RU:.2f} até N = {N_GRADE[-1]:.0f}.")

# --- Parte 2: versão D (híbrida, x = N / N_rup). O ciclo previsto de ruptura vem do x em que o ru previsto chega a 0,95:
# N previsto = x previsto * N_rup estimado (pela regressão, só com os 8 ensaios de treino). A coluna "N_rup da regressão"
# é a referência: se o ML (modelo de ru x N/N_rup) acertasse x = 1, o N previsto seria igual a ela.
m_D = max(modelos, key=lambda m: res3["D"][m]["R2 teste"])
print(f"\n\nVersão D (N / N_rup): melhor modelo do Esquema 3 = {m_D} (R2 geral = {res3['D'][m_D]['R2 teste']:.3f}).")
print("R2 de teste (Esq. 3) dos 4 modelos na versão D: " +
      "; ".join(f"{m} {res3['D'][m]['R2 teste']:.3f}" for m in modelos) + "\n")
linhas_d, curvas_d = [], {}
for e in ensaios_por_n:
    aj = res3["D"][m_D]["ajustes"][e]
    nrup_e = aj["N_rup estimado do teste"]
    x_grade = N_GRADE / nrup_e
    pred_x = prever(aj, pd.DataFrame({"N/N_rup": x_grade}))
    curvas_d[e] = (x_grade, pred_x)
    acima = np.where(pred_x >= LIM_RU)[0]
    if len(acima) == 0:
        n_prev_d = np.nan
    elif acima[0] == 0:
        n_prev_d = N_GRADE[0]
    else:
        j = acima[0]
        n_prev_d = N_GRADE[j - 1] + (LIM_RU - pred_x[j - 1]) / (pred_x[j] - pred_x[j - 1]) * (N_GRADE[j] - N_GRADE[j - 1])
    linhas_d.append({"ensaio": e, "N observado": base.loc[e, "N"], "N_rup da regressão": nrup_e, "N previsto (ML, D)": n_prev_d})
tab_n_d = pd.DataFrame(linhas_d).set_index("ensaio")
tab_n_d["dif. regressão (%)"] = 100 * (tab_n_d["N_rup da regressão"] / tab_n_d["N observado"] - 1)
tab_n_d["dif. ML D (%)"] = 100 * (tab_n_d["N previsto (ML, D)"] / tab_n_d["N observado"] - 1)
print("N de ruptura previsto pela versão D (NaN = ru previsto não chega a 0,95 até N = 500), comparado com o N observado e com a regressão da Seção 18:\n")
mostrar(tab_n_d.round(2))

fig, eixos = plt.subplots(3, 3, figsize=(16, 12))
for ax, e in zip(eixos.ravel(), ensaios_por_n):
    g = dataset[dataset["ensaio"] == e]
    nrup_e = tab_n_d.loc[e, "N_rup da regressão"]
    x_grade, pred_x = curvas_d[e]
    mascara = x_grade <= 2.0
    ax.plot(g["N"] / nrup_e, g["ru"], 'go', markersize=3, label='Observado')
    ax.plot(x_grade[mascara], pred_x[mascara], '--', color='blue', label='Predito')
    ax.axhline(LIM_RU, color="gray", linewidth=0.7)
    ax.axvline(1, color="gray", linewidth=0.7)
    ax.set_title(f"{e}: N obs. {tab_n_d.loc[e, 'N observado']:.1f} | N prev. {tab_n_d.loc[e, 'N previsto (ML, D)']:.1f}", fontsize=9)
    ax.set_xlabel("N / N_rup (N_rup estimado só com os ensaios de treino)")
    ax.set_ylabel("ru")
    ax.legend(fontsize=7, loc="lower right")
fig.suptitle(f"Esquema 3, {m_D}, versão D: ru x N / N_rup de cada ensaio deixado de fora")
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "ml_versaoD_ru_x_N_sobre_Nrup.png", dpi=130)
plt.show()
erro_reg, erro_d = tab_n_d["dif. regressão (%)"].abs(), tab_n_d["dif. ML D (%)"].abs()
print(f"\nInterpretação: a regressão da Seção 18 estima o N de ruptura com erro de {erro_reg.min():.0f}% a {erro_reg.max():.0f}% "
      f"(mediana {erro_reg.median():.0f}%); o ML da versão D, de {erro_d.min():.0f}% a {erro_d.max():.0f}% (mediana {erro_d.median():.0f}%); "
      f"em {int(tab_n_d['N previsto (ML, D)'].isna().sum())} ensaio(s) o ru previsto não chega a {LIM_RU:.2f}.")


# %% ==========================================================================
# SEÇÃO 26 - ML: TABELA FINAL E EFEITO DA DENSIDADE
# -----------------------------------------------------------------------------
# Problema de dados: Reunir os resultados para responder: (1) a densidade (e_c)
#   melhora a previsão do ru? (2) a escala log ajuda? (3) qual modelo é melhor? (4)
#   quanto o vazamento de dados (Esquema 1) infla o R2?
# Técnica: Tabela final com uma linha por (versão, modelo) e, para cada um dos
#   três esquemas, R2 de treino, R2 de teste e SSE de teste; diferenças A - B
#   (efeito da densidade) e A - C (efeito da escala log) no R2 de teste.
# Por que essa técnica: Só o R2 de treino engana (modelos flexíveis decoram o
#   treino); comparar treino x teste e os três esquemas mostra o que cada modelo
#   de fato generaliza. O SSE de teste só é comparável dentro do mesmo esquema
#   (o número de linhas de teste muda).
# Resultado: A densidade NÃO melhora a previsão: o efeito A - B no R2 de teste (mediana
#   dos 4 modelos) é de -0,003 (esq. 1), +0,005 (esq. 2) e -0,056 (esq. 3); só a árvore
#   e o SVR têm diferenças positivas, de no máximo +0,03. (Com 9 ensaios, é "efeito não
#   detectado", e não "ausente".) A escala log ajuda pouco: A - C = +0,04 (mediana,
#   esq. 3), com a regressão linear e a MLP melhorando 0,08 a 0,09 e a árvore e o SVR
#   sem ganho. Melhor modelo com ensaios inéditos: MLP, versão B (R2 = 0,77). O teste
#   sorteado por linha supera o esq. 3 em 0,01 a 0,28 de R2 (maior na árvore, 0,28).
#   Versão D (N / N_rup) menos B: +0,07 a +0,12 no esq. 3 nos 4 modelos; melhor modelo
#   do esq. 3 passa a ser a MLP da versão D (0,84). Grade ampliada (só comparação, SVR
#   com gamma): B chega a 0,85 no esq. 3 (a D com SVR ampliado, 0,82), mas depende de
#   um hiperparâmetro não visto em aula. A escolha do melhor modelo é sensível à grade
#   (ver o comentário das grades, Seção 21).
# =============================================================================
partes = {"Esq. 1 (por linha)": (tab1, tab1_amp), "Esq. 2 (por ensaio)": (tab2, tab2_amp)}
final, final_amp = {}, {}
for nome_esq, (tab, tab_amp) in partes.items():
    for destino, t in [(final, tab), (final_amp, tab_amp)]:
        destino[(nome_esq, "R2 treino")] = t["R2 treino"].astype(float)
        destino[(nome_esq, "R2 teste")] = t["R2 teste"].astype(float)
        destino[(nome_esq, "SSE teste")] = t["SSE teste"].astype(float)
for destino, t in [(final, tab3), (final_amp, tab3_amp)]:
    destino[("Esq. 3 (um ensaio de fora)", "R2 treino")] = t["R2 treino (média das rodadas)"].astype(float)
    destino[("Esq. 3 (um ensaio de fora)", "R2 teste")] = t["R2 geral (previsões juntas)"].astype(float)
    destino[("Esq. 3 (um ensaio de fora)", "SSE teste")] = t["SSE geral"].astype(float)
tabela_final = pd.DataFrame(final)                    # resultado principal: grades da aula
tabela_final.index.names = ["versão", "modelo"]
tabela_amp = pd.DataFrame(final_amp)                  # comparação: SVR de grade ampliada
tabela_amp.index.names = ["versão", "modelo"]
print(f"Linhas de teste: esquema 1 = {len(idx_test)}; esquema 2 = {len(idx_test2)}; esquema 3 = {len(entrada)} "
      "(as 9 rodadas juntas). Versões: " + "; ".join(descricao_versao.values()) + "\n")
print("RESULTADO PRINCIPAL (grades da aula), com a linha de comparação do SVR de grade ampliada ao fim de cada versão:\n")
tabela_com_amp = pd.concat([pd.concat([tabela_final.loc[[v]], tabela_amp.loc[[v]]]) for v in versoes])
mostrar(tabela_com_amp.round(3))

colunas_r2 = [(e, "R2 teste") for e in partes] + [("Esq. 3 (um ensaio de fora)", "R2 teste")]
r2_teste = tabela_final[colunas_r2].copy()                # só os 4 modelos principais (o SVR ampliado fica de fora)
r2_teste.columns = ["Esq. 1", "Esq. 2", "Esq. 3"]
efeito_densidade = r2_teste.loc["A"] - r2_teste.loc["B"]
efeito_log = r2_teste.loc["A"] - r2_teste.loc["C"]
print("\nEfeito da densidade no R2 de teste (versão A - versão B; positivo = e_c ajuda):\n")
mostrar(efeito_densidade.round(3))
print("\nEfeito da escala log no R2 de teste (versão A - versão C; positivo = ln ajuda):\n")
mostrar(efeito_log.round(3))
efeito_hibrida = r2_teste.loc["D"] - r2_teste.loc["B"]
print("\nVersão híbrida D (N / N_rup) menos versão B (ln N, ln CSR) no R2 de teste (positivo = D melhor):\n")
mostrar(efeito_hibrida.round(3))

fig, eixos = plt.subplots(1, 3, figsize=(17, 4.8), sharey=True)
for ax, esq in zip(eixos, ["Esq. 1", "Esq. 2", "Esq. 3"]):
    pd.DataFrame({descricao_versao[v]: r2_teste.loc[v, esq] for v in versoes}).plot.bar(ax=ax, rot=0)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_title(f"R2 de teste - {esq}")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(PASTA_FIGURAS / "ml_comparacao_versoes.png", dpi=150)
plt.show()

melhor_modelo = (v_melhor, m_melhor)
ed, el = efeito_densidade.median(), efeito_log.median()    # mediana dos 4 modelos, por esquema (resiste a um modelo muito fora)
vazamento = r2_teste.loc[["A", "B"], "Esq. 1"] - r2_teste.loc[["A", "B"], "Esq. 3"]    # versões A e B
print(f"\nInterpretação: com ensaios inéditos (esquema 3), o melhor é {m_melhor} (versão {v_melhor}, R2 = "
      f"{res3[v_melhor][m_melhor]['R2 teste']:.3f}). Efeito da densidade no R2 de teste (A - B, mediana dos 4 modelos): "
      f"{ed['Esq. 1']:+.3f} (esq. 1), {ed['Esq. 2']:+.3f} (esq. 2) e "
      f"{ed['Esq. 3']:+.3f} (esq. 3). Efeito da escala log (A - C, mediana): {el['Esq. 3']:+.3f} no esq. 3. "
      f"Nas versões A e B, o teste sorteado por linha supera o esquema 3 em {vazamento.min():.2f} a "
      f"{vazamento.max():.2f} de R2: efeito do vazamento de dados.")


# %% ===========================================================================
# SEÇÃO 27 - CONCLUSÕES
# -----------------------------------------------------------------------------
# Resumo dos resultados do trabalho. Todos os valores abaixo são calculados a
# partir das variáveis das seções anteriores, e não digitados.
# =============================================================================
r_ru, r_gda = list(curvas)
csr15_ru, csr15_gda = curvas[r_ru]["csr15_spline"], curvas[r_gda]["csr15_spline"]

print("CONCLUSÕES\n")
print("1) Tratamento e exploração dos dados (Seções 4 a 12)")
print(f"   {int(ausentes.sum().sum())} valores ausentes preenchidos (poropressão inicial = 0), {int(erro.sum())} altura corrigida "
      "(CP 02 - GC 95%) e nenhuma linha removida.")
print(f"   As linhas quase repetidas ({quase['% das linhas'].min():.0f} a {quase['% das linhas'].max():.0f}% das linhas) "
      f"foram mantidas: removê-las muda o N de ruptura em no máximo {dif_repetidas:.2f} ciclo (Seção 14).")
print(f"   Os candidatos a outlier de deformação ficam no trecho final ({100 * no_final / total_gama:.0f}% nos 20% finais); "
      "como N e CSR usam só dados até a ruptura, não os afetam.")
print("\n2) CSR em 15 ciclos (intensidade de carregamento que leva a amostra à ruptura em 15 ciclos)")
print(f"   Critério ru >= 0,95 (principal): {csr15_ru:.3f} (spline cúbica)")
print(f"   Critério gDA >= 7,5% (sensibilidade): {csr15_gda:.3f} (spline cúbica)")
print(f"   Pela lei de potência (regressão linear em ln-ln; conferência por outro método, não totalmente independente), "
      f"os valores são próximos: {curvas[r_ru]['csr15_pot']:.3f} (ru) e {curvas[r_gda]['csr15_pot']:.3f} (gDA); "
      f"R2 = {regressao[r_ru]['R2']:.3f} e {regressao[r_gda]['R2']:.3f}.")
print(f"   Sem os 3 REV, o CSR(15) muda {pct_rev[r_ru]:+.1f}% (ru) e {pct_rev[r_gda]:+.1f}% (gDA).")
print("\n3) Efeito da escolha do critério de ruptura")
print(f"   No CSR(15), o critério ru fica {dif_crit:+.4f} ({pct_criterios:+.1f}%) acima do gDA: a escolha do critério "
      "pesa mais que a exclusão dos REV ou a troca do método de interpolação.")
print("\n4) Correlações")
print(f"   N depende fortemente do CSR (ln N x CSR: Pearson {lnn_csr['Pearson']:.2f}, Spearman {lnn_csr['Spearman']:.2f}, "
      f"Kendall {lnn_csr['Kendall']:.2f}).")
print(f"   Efeito da densidade (GC e e_c): NÃO DETECTADO com 9 ensaios (maior |r| do resíduo = {maior_r:.2f}). "
      "Isso não significa que a densidade não importe.")
m_B = max(modelos, key=lambda m: res3["B"][m]["R2 teste"])          # melhor modelo da versão B (grade da aula)
SVR_AMP = "SVR (grade ampliada)"
b_aula, d_aula = res3["B"][m_B]["R2 teste"], res3["D"][m_D]["R2 teste"]
b_amp, d_amp = res3_amp["B"][SVR_AMP]["R2 teste"], res3_amp["D"][SVR_AMP]["R2 teste"]
dif_td_d = res3["D"][m_D]["R2 treino"] - d_aula                      # diferença treino - teste (esq. 3)
dif_td_b = res3_amp["B"][SVR_AMP]["R2 treino"] - b_amp
print("\n5) Machine Learning (prever o ru em cada ciclo; Seções 20 a 26)")
print(f"   Dataset: {dataset.shape[0]} linhas (um ponto por ciclo) de {dataset['ensaio'].nunique()} ensaios; "
      f"o ru se correlaciona com o ciclo (ln N: Pearson {corr_ru.loc['ln N', 'Pearson']:.2f}), muito pouco com CSR, GC e e_c.")
print(f"   Teste sorteado por linha (vazamento), R2 de teste: {r2_teste['Esq. 1'].min():.2f} a {r2_teste['Esq. 1'].max():.2f}. "
      f"Teste com ensaios inéditos (um de fora por vez): {r2_teste['Esq. 3'].min():.2f} a {r2_teste['Esq. 3'].max():.2f}.")
print(f"   Versões A e B (ln N, ln CSR): melhor modelo com ensaios inéditos: {m_melhor} (versão {descricao_versao[v_melhor]}), "
      f"R2 = {res3[v_melhor][m_melhor]['R2 teste']:.2f}; o ciclo de ruptura previsto difere do observado em "
      f"{erro_n.min():.0f}% a {erro_n.max():.0f}% (mediana {erro_n.median():.0f}%).")
print(f"   Densidade (versão A - B), efeito (mediana dos modelos) no R2 de teste: {ed['Esq. 1']:+.3f} (esq. 1), {ed['Esq. 2']:+.3f} (esq. 2), "
      f"{ed['Esq. 3']:+.3f} (esq. 3). Escala log (A - C) no esq. 3: {el['Esq. 3']:+.3f}.")
print(f"   Na versão D (x = N / N_rup), o ML reproduz a forma da curva de ru com R2 = {d_aula:.2f} ({m_D}) em ensaios inéditos, "
      f"mas prevê o ciclo de ruptura com erro mediano de {tab_n_d['dif. ML D (%)'].median():+.0f}% (de {erro_d.min():.0f}% a {erro_d.max():.0f}% "
      f"em módulo), pior que a regressão ln-ln sozinha (mediana de {erro_reg.median():.0f}%, de {erro_reg.min():.0f}% a {erro_reg.max():.0f}%).")
print("   Para o N de ruptura e o CSR(15), o método adequado continua sendo a regressão (Seções 18 e 19); o ML descreve a forma "
      "da curva de ru, mas não melhora a previsão do ciclo de ruptura.")
print("\n   Comparação das grades de hiperparâmetros (R2 de teste, esquema 3, ensaios inéditos):")
print(f"   {'Grade':<10}{'Melhor versão B':<28}{'Melhor versão D':<28}")
print(f"   {'Da aula':<10}{f'{b_aula:.2f} ({m_B})':<28}{f'{d_aula:.2f} ({m_D})':<28}")
print(f"   {'Ampliada':<10}{f'{b_amp:.2f} (SVR, com gamma)':<28}{f'{d_amp:.2f} (SVR)':<28}")
print(f"   Interpretação: com a grade da aula, a versão híbrida D foi a melhor. Com a grade ampliada, a versão B alcança desempenho "
      f"semelhante ({b_amp:.2f} x {d_aula:.2f}), mas depende de um hiperparâmetro (gamma) não visto em aula. A versão D chega ao mesmo "
      f"nível com uma única entrada de significado físico, diferença entre treino e teste parecida ({dif_td_d:.2f} contra {dif_td_b:.2f}) e erro muito "
      f"menor na previsão do ciclo de ruptura (mediana de {erro_d.median():.0f}% contra {erro_n.median():.0f}% nas versões A e B). Ou seja, "
      "uma boa escolha das entradas (com base física) produziu ganho comparável ao de ampliar a busca de hiperparâmetros.")
print("\n6) Limitações")
print("   - Só 9 ensaios em 3 níveis de CSR (os CP 06 ficam fora do ajuste).")
print("   - Não há intervalo de confiança para o CSR(15): a incerteza aparece nas diferenças entre métodos, "
      "critérios e com x sem REV.")
print("   - A regressão em ln-ln foi ajustada com os 9 ensaios, sem separação treino/teste: R2 e SSE medem o ajuste, "
      "não a previsão em dados novos (a comparação treino x teste está na seção de Machine Learning).")
print("   - Machine Learning: só 9 ensaios; o teste sorteado por linha é otimista (vazamento entre ciclos do mesmo "
      "ensaio) e o teste por ensaio tem poucos ensaios e depende do sorteio.")
print("   - Machine Learning: os ensaios longos (cerca de 115 ciclos) têm muito mais linhas que os curtos (cerca de 10) "
      "e pesam mais no treino e nas métricas gerais.")
print("   - Machine Learning: o ru de cada ciclo é o máximo do ciclo, cortado na ruptura (o último ciclo pode ser parcial).")
print("   - Versão D: o N_rup vem da regressão ln N x ln CSR refeita só com os ensaios de treino de cada rodada (sem vazamento do ensaio "
      "de teste); dentro do GridSearchCV, porém, ele é estimado com todos os ensaios de treino, inclusive os da dobra de validação.")
print("   - A grade ampliada do SVR (com gamma) é só comparação; o resultado principal usa as grades da aula.")
print("   - A altura no início do cisalhamento gravada pelo laboratório não segue sempre a mesma convenção "
      f"(efeito em gama de até {registro['efeito em gama (%)'].abs().max():.1f}%).")
print("   - Os ensaios repetidos (REV) foram incluídos nas médias (excluí-los muda o CSR(15) em até "
      f"{max(abs(v) for v in pct_rev.values()):.1f}%); os dois REV do CP 05 usaram amostra de "
      f"{diametro_cm.min():.0f} cm de diâmetro (os demais, {diametro_cm.max():.2f} cm), então não são réplicas exatas.")
print("   - Com 9 ensaios, a falta de correlação com a densidade significa 'não detectada', e não 'inexistente'.")
