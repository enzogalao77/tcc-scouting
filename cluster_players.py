"""
cluster_players.py
------------------
Pipeline de clusterização de jogadores da La Liga.

Etapas:
  1. Carrega laliga_player_advanced_metrics.csv
  2. Filtra jogadores com poucos minutos (< MIN_MINUTOS)
  3. Separa goleiros e jogadores de linha em pipelines independentes
  4. Trata nulos com mediana dentro de cada segmento
  5. Normaliza com StandardScaler
  6. Avalia número ideal de clusters (Elbow + Silhouette)
  7. Treina KMeans com k escolhido
  8. Nomeia clusters automaticamente com base nas features-chave
  9. Visualiza clusters em 2D via PCA
 10. Salva resultados em CSV

Uso:
    python cluster_players.py

Saídas geradas:
    players_clusters.csv          — dataset final com cluster_id + cluster_nome
    cluster_stats_outfield.csv    — médias por cluster (jogadores de linha)
    cluster_stats_gk.csv          — médias por cluster (goleiros)
    elbow_outfield.png            — curva do cotovelo (jogadores de linha)
    silhouette_outfield.png       — silhouette score por k (jogadores de linha)
    pca_outfield.png              — scatter PCA 2D colorido por cluster
    elbow_gk.png                  — curva do cotovelo (goleiros)
    silhouette_gk.png             — silhouette score por k (goleiros)
    pca_gk.png                    — scatter PCA 2D colorido por cluster (goleiros)
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONSTANTES
# ---------------------------------------------------------------------------

# Caminho dos arquivos
CAMINHO_INPUT  = "data/processed/laliga_player_advanced_metrics.csv"
CAMINHO_OUTPUT = "outputs/players_clusters.csv"

# Mínimo de minutos para incluir um jogador na análise
MIN_MINUTOS = 300

# Seed para reprodutibilidade
RANDOM_STATE = 42

# Intervalos de k para avaliação
K_RANGE            = range(1, 11)   # para o Elbow
K_RANGE_SILHOUETTE = range(2, 11)   # para o Silhouette (mínimo 2 clusters)

# k fixo a usar após análise dos gráficos
K_OUTFIELD = 5
K_GK       = 3

# Features usadas para clustering de jogadores de linha (23 features)
# Excluídos: índices compostos (redundantes), totais brutos, métricas de GK
OUTFIELD_FEATURES = [
    # Finalização
    "goals_per90",
    "xg_per90",
    "xg_overperformance",
    "shots_per90",
    "shots_on_target_pct",
    "goal_conversion_rate",
    # Criação de chances
    "key_passes_per90",
    "assists_per90",
    "crosses_per90",
    "through_balls_per90",
    # Drible e progressão
    "dribbles_per90",
    "dribble_success_pct",
    "carries_per90",
    "progressive_actions_per90",
    # Posse e passe
    "passes_per90",
    "pass_completion_pct",
    "pass_avg_length",
    # Defesa
    "pressures_per90",
    "interceptions_per90",
    "clearances_per90",
    "duels_won_pct",
    "defensive_actions_per90",
    # Expected Threat
    "xt_per90",
]

# Features usadas para clustering de goleiros (5 features)
GK_FEATURES = [
    "gk_save_pct",
    "gk_goals_conceded_per90",
    "gk_shots_faced_per90",
    "passes_per90",        # goleiros modernos como jogadores de bola
    "pass_completion_pct",
]

# Perfis esperados para jogadores de linha
# Cada perfil define as features-chave que devem estar ACIMA da média
PERFIS_OUTFIELD = {
    "Finalizador": {
        "features_chave": ["goals_per90", "xg_per90", "shots_per90", "goal_conversion_rate"],
        "descricao": "Atacantes puros com alta taxa de finalização e conversão"
    },
    "Criador": {
        "features_chave": ["key_passes_per90", "assists_per90", "through_balls_per90", "xt_per90"],
        "descricao": "Meias criadores e pontas assistentes com alto volume de passes decisivos"
    },
    "Zagueiro": {
        "features_chave": ["clearances_per90", "duels_won_pct", "defensive_actions_per90"],
        "descricao": "Zagueiros centrais com alto volume de cortes, duelos e ações defensivas"
    },
    "Controlador": {
        "features_chave": ["passes_per90", "pass_completion_pct", "pass_avg_length"],
        "descricao": "Meias de posse com alto volume e precisão de passes"
    },
    "Defensivo": {
        "features_chave": ["pressures_per90", "interceptions_per90", "defensive_actions_per90"],
        "descricao": "Meias e laterais defensivos com alto volume de pressao e interceptacoes"
    },
}

# Perfis esperados para goleiros
PERFIS_GK = {
    "GK_Defensor": {
        "features_chave": ["gk_save_pct", "gk_shots_faced_per90"],
        "descricao": "Goleiros com alta taxa de defesas, shot-stoppers"
    },
    "GK_Jogador": {
        "features_chave": ["passes_per90", "pass_completion_pct"],
        "descricao": "Goleiros com alto envolvimento no jogo com os pés"
    },
    "GK_Baixa_Atividade": {
        "features_chave": [],   # perfil residual: nenhuma feature fortemente acima da média
        "descricao": "Goleiros com baixa exposição (menos minutos ou menos ameaças sofridas)"
    },
}

# Paleta de cores para os clusters (até 8 clusters)
PALETA_CORES = [
    "#E63946",  # vermelho
    "#2196F3",  # azul
    "#4CAF50",  # verde
    "#FF9800",  # laranja
    "#9C27B0",  # roxo
    "#00BCD4",  # ciano
    "#FF5722",  # laranja escuro
    "#607D8B",  # cinza azulado
]


# ===========================================================================
# FUNÇÕES DO PIPELINE
# ===========================================================================

def carregar_dados(caminho: str) -> pd.DataFrame:
    """
    Lê o CSV de métricas avançadas e exibe informações básicas.

    Args:
        caminho: Caminho para o arquivo CSV.

    Returns:
        DataFrame com todos os jogadores.
    """
    print(f"\n{'='*60}")
    print("ETAPA 1 — CARREGANDO DADOS")
    print(f"{'='*60}")

    if not os.path.exists(caminho):
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    df = pd.read_csv(caminho)

    print(f"  Arquivo : {caminho}")
    print(f"  Shape   : {df.shape[0]} jogadores × {df.shape[1]} colunas")
    print(f"  Colunas : {list(df.columns)}")

    return df


def preparar_dados(df: pd.DataFrame, min_minutos: int = MIN_MINUTOS) -> pd.DataFrame:
    """
    Filtra jogadores com minutos abaixo do mínimo, remove duplicatas
    e aplica winsorização (clip no percentil 99) nas features numéricas.

    Jogadores com poucos minutos têm métricas per90 instáveis e ruidosas
    (ex: 1 gol em 45 minutos = 2.0 goals_per90, estatisticamente inválido).

    A winsorização substitui valores extremos pelo limite do percentil 99,
    evitando que um único outlier (ex: acúmulo histórico de minutos de um
    jogador) domine o espaço de features e forme um cluster sozinho.

    Args:
        df: DataFrame completo.
        min_minutos: Mínimo de minutos para incluir o jogador.

    Returns:
        DataFrame filtrado e com outliers tratados.
    """
    print(f"\n{'='*60}")
    print("ETAPA 2 — PREPARANDO DADOS")
    print(f"{'='*60}")

    total_antes = len(df)

    # Remove jogadores com poucos minutos
    df = df[df["total_minutes_played"] >= min_minutos].copy()
    descartados = total_antes - len(df)
    print(f"  Jogadores com < {min_minutos} min descartados : {descartados}")

    # Remove duplicatas de player_id mantendo o registro com mais minutos
    df = df.sort_values("total_minutes_played", ascending=False)
    df = df.drop_duplicates(subset="player_id", keep="first")
    print(f"  Jogadores após filtro de minutos          : {len(df)}")

    # Winsorização: clip em p99 para todas as features numéricas de clustering
    # Evita que outliers extremos (ex: stats históricas acumuladas) distorçam clusters
    features_winsorizacao = OUTFIELD_FEATURES + GK_FEATURES
    colunas_presentes = [c for c in features_winsorizacao if c in df.columns]

    n_winsorizados = 0
    for col in colunas_presentes:
        p99 = df[col].quantile(0.99)
        acima = (df[col] > p99).sum()
        if acima > 0:
            df[col] = df[col].clip(upper=p99)
            n_winsorizados += acima

    print(f"  Valores clipados no p99 (winsorização)    : {n_winsorizados} células")

    return df.reset_index(drop=True)


def separar_goleiros(df: pd.DataFrame) -> tuple:
    """
    Divide o DataFrame em jogadores de linha e goleiros.

    Goleiros têm métricas estruturalmente diferentes (gk_save_pct etc.),
    portanto devem ser clusterizados em pipeline independente.

    Args:
        df: DataFrame filtrado.

    Returns:
        (df_outfield, df_gk) — dois DataFrames separados.
    """
    print(f"\n{'='*60}")
    print("ETAPA 3 — SEPARANDO GOLEIROS")
    print(f"{'='*60}")

    mask_gk = df["position_category"] == "goalkeeper"
    df_gk       = df[mask_gk].copy().reset_index(drop=True)
    df_outfield = df[~mask_gk].copy().reset_index(drop=True)

    print(f"  Jogadores de linha : {len(df_outfield)}")
    print(f"  Goleiros           : {len(df_gk)}")

    return df_outfield, df_gk


def tratar_nulos(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """
    Preenche valores nulos com a mediana de cada feature.

    Usa mediana (não média) por ser robusta a outliers, que são comuns
    em métricas futebolísticas (ex: xg_overperformance pode ter cauda longa).
    A mediana é calculada dentro do segmento recebido (outfield ou GK).

    Args:
        df: DataFrame do segmento.
        features: Lista de features a tratar.

    Returns:
        DataFrame com nulos preenchidos.
    """
    print(f"\n--- Tratando nulos ({len(features)} features) ---")

    df = df.copy()
    algum_nulo = False

    for col in features:
        if col not in df.columns:
            print(f"  [AVISO] Feature '{col}' não encontrada no DataFrame!")
            continue
        n_nulos = df[col].isna().sum()
        if n_nulos > 0:
            pct = 100 * n_nulos / len(df)
            mediana = df[col].median()
            df[col] = df[col].fillna(mediana)
            print(f"  {col:<35} {n_nulos:>4} nulos ({pct:5.1f}%) -> preenchidos com mediana={mediana:.4f}")
            algum_nulo = True

    if not algum_nulo:
        print("  Nenhum valor nulo encontrado.")

    return df


def normalizar_features(df: pd.DataFrame, features: list) -> tuple:
    """
    Aplica StandardScaler (média=0, desvio=1) nas features selecionadas.

    KMeans usa distância euclidiana, portanto features em escalas diferentes
    (ex: passes_per90 ~50 vs goals_per90 ~0.3) distorceriam os clusters.

    Args:
        df: DataFrame do segmento.
        features: Lista de features a normalizar.

    Returns:
        (X_scaled, scaler) — matriz numpy normalizada e objeto scaler treinado.
    """
    scaler = StandardScaler()
    X = df[features].values
    X_scaled = scaler.fit_transform(X)
    print(f"  Shape da matriz normalizada : {X_scaled.shape}")
    return X_scaled, scaler


def avaliar_k_elbow(
    X: np.ndarray,
    k_range: range,
    titulo: str,
    caminho_saida: str
) -> None:
    """
    Calcula WCSS (Within-Cluster Sum of Squares / inertia) para cada k
    e salva o gráfico do cotovelo.

    O ponto de "cotovelo" indica onde adicionar mais clusters começa a
    trazer ganho marginal decrescente.

    Args:
        X: Matriz de features normalizada.
        k_range: Intervalo de valores de k a testar.
        titulo: Título do gráfico.
        caminho_saida: Caminho para salvar o PNG.
    """
    print(f"\n--- Método do Cotovelo ({titulo}) ---")

    wcss = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(X)
        wcss.append(km.inertia_)
        print(f"  k={k:>2}  WCSS={km.inertia_:>10.2f}")

    # Gráfico
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(k_range), wcss, marker="o", linewidth=2, color="#2196F3", markersize=7)
    ax.fill_between(list(k_range), wcss, alpha=0.1, color="#2196F3")
    ax.set_title(f"Método do Cotovelo — {titulo}", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Número de Clusters (k)", fontsize=12)
    ax.set_ylabel("WCSS (Inertia)", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_xticks(list(k_range))
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=150)
    plt.close()
    print(f"  Gráfico salvo em: {caminho_saida}")


def avaliar_k_silhouette(
    X: np.ndarray,
    k_range: range,
    titulo: str,
    caminho_saida: str
) -> int:
    """
    Calcula o Silhouette Score para cada k e salva o gráfico comparativo.

    Silhouette Score ∈ [-1, 1]:
      - Próximo de +1: ponto bem alocado no seu cluster
      - Próximo de  0: ponto na fronteira entre clusters
      - Próximo de -1: ponto possivelmente no cluster errado

    O k recomendado é aquele com o maior score médio.

    Args:
        X: Matriz de features normalizada.
        k_range: Intervalo de valores de k a testar (mínimo k=2).
        titulo: Título do gráfico.
        caminho_saida: Caminho para salvar o PNG.

    Returns:
        Valor de k com o maior Silhouette Score.
    """
    print(f"\n--- Silhouette Score ({titulo}) ---")

    scores = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        score = silhouette_score(X, labels)
        scores[k] = score
        print(f"  k={k:>2}  Silhouette={score:.4f}")

    melhor_k = max(scores, key=scores.get)
    print(f"\n  >> k recomendado pelo Silhouette: k={melhor_k} (score={scores[melhor_k]:.4f})")

    # Gráfico
    ks     = list(scores.keys())
    vals   = list(scores.values())
    cores  = ["#E63946" if k == melhor_k else "#90CAF9" for k in ks]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(ks, vals, color=cores, edgecolor="white", linewidth=0.8)
    ax.axhline(y=scores[melhor_k], color="#E63946", linestyle="--", alpha=0.6, linewidth=1.5)
    ax.set_title(f"Silhouette Score por k — {titulo}", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Número de Clusters (k)", fontsize=12)
    ax.set_ylabel("Silhouette Score médio", fontsize=12)
    ax.set_xticks(ks)
    ax.set_ylim(0, max(vals) * 1.25)

    # Anota valores nas barras
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.3f}",
            ha="center", va="bottom", fontsize=9
        )

    ax.annotate(
        f"Melhor k = {melhor_k}",
        xy=(melhor_k, scores[melhor_k]),
        xytext=(melhor_k + 0.5, scores[melhor_k] + 0.03),
        fontsize=10, color="#E63946",
        arrowprops=dict(arrowstyle="->", color="#E63946", lw=1.5)
    )

    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=150)
    plt.close()
    print(f"  Gráfico salvo em: {caminho_saida}")

    return melhor_k


def treinar_kmeans(X: np.ndarray, k: int, random_state: int = RANDOM_STATE) -> KMeans:
    """
    Treina o modelo KMeans com k clusters.

    n_init=20 executa o algoritmo 20 vezes com centroides iniciais diferentes
    e retorna o resultado com menor inertia, reduzindo a chance de ótimo local.

    Args:
        X: Matriz de features normalizada.
        k: Número de clusters.
        random_state: Seed para reprodutibilidade.

    Returns:
        Modelo KMeans treinado.
    """
    print(f"\n--- Treinando KMeans com k={k} ---")

    modelo = KMeans(n_clusters=k, random_state=random_state, n_init=20, max_iter=500)
    modelo.fit(X)

    print(f"  Inertia final       : {modelo.inertia_:.2f}")
    print(f"  Iterações até conv. : {modelo.n_iter_}")

    contagem = pd.Series(modelo.labels_).value_counts().sort_index()
    for cluster_id, n in contagem.items():
        print(f"  Cluster {cluster_id}: {n} jogadores")

    return modelo


def analisar_clusters(
    df: pd.DataFrame,
    labels: np.ndarray,
    features: list,
    nomes_clusters: dict
) -> pd.DataFrame:
    """
    Calcula e exibe estatísticas médias por cluster.

    Args:
        df: DataFrame do segmento com dados originais (não normalizados).
        labels: Array com o ID de cluster de cada jogador.
        features: Features usadas no clustering.
        nomes_clusters: Dicionário {cluster_id: nome_do_perfil}.

    Returns:
        DataFrame com média de cada feature por cluster.
    """
    print(f"\n--- Análise de Clusters ---")

    df_analise = df[features].copy()
    df_analise["cluster_id"]   = labels
    df_analise["cluster_nome"] = [nomes_clusters.get(l, f"Cluster_{l}") for l in labels]

    # Média por cluster
    stats = df_analise.groupby(["cluster_id", "cluster_nome"])[features].mean().round(4)
    stats = stats.reset_index()

    print("\n  Médias das principais features por cluster:")
    # Seleciona features mais interpretáveis para exibir no terminal
    features_resumo = [
        f for f in [
            "goals_per90", "xg_per90", "key_passes_per90", "assists_per90",
            "dribbles_per90", "passes_per90", "pass_completion_pct",
            "clearances_per90", "defensive_actions_per90", "xt_per90",
            "gk_save_pct", "gk_shots_faced_per90",
        ] if f in features
    ]

    print(f"\n  {'Cluster':<25}", end="")
    for f in features_resumo:
        print(f"  {f[:12]:>12}", end="")
    print()
    print("  " + "-" * (25 + 14 * len(features_resumo)))

    for _, row in stats.iterrows():
        nome = row["cluster_nome"]
        print(f"  {nome:<25}", end="")
        for f in features_resumo:
            if f in row:
                print(f"  {row[f]:>12.3f}", end="")
        print()

    return stats


def nomear_clusters(df_stats: pd.DataFrame, perfis: dict) -> dict:
    """
    Atribui nomes semânticos aos clusters comparando suas médias com os
    perfis esperados via pontuação Z-score das features-chave.

    Lógica:
      Para cada cluster, calcula quanto cada feature-chave de cada perfil
      está ACIMA da média global (em desvios padrão). O perfil cujas
      features-chave somam o maior Z-score positivo é atribuído ao cluster.
      Garante que cada nome seja atribuído no máximo uma vez.

    Args:
        df_stats: DataFrame de médias por cluster (saída de analisar_clusters).
        perfis: Dicionário de perfis com features-chave.

    Returns:
        Dicionário {cluster_id: nome_do_perfil}.
    """
    print(f"\n--- Nomeando Clusters ---")

    # Features numéricas disponíveis no df_stats
    cols_numericas = [c for c in df_stats.columns if c not in ["cluster_id", "cluster_nome"]]

    # Calcula Z-score das médias dos clusters (linha = cluster, coluna = feature)
    media_global = df_stats[cols_numericas].mean()
    std_global   = df_stats[cols_numericas].std().replace(0, 1)  # evita divisão por zero
    z_scores     = (df_stats[cols_numericas] - media_global) / std_global

    # Pontuação de cada cluster para cada perfil
    cluster_ids = df_stats["cluster_id"].tolist()
    nomes_perfis = list(perfis.keys())

    # Matriz de scores: linhas=clusters, colunas=perfis
    scores_matriz = np.zeros((len(cluster_ids), len(nomes_perfis)))

    for j, nome_perfil in enumerate(nomes_perfis):
        feats_chave = perfis[nome_perfil]["features_chave"]
        feats_presentes = [f for f in feats_chave if f in z_scores.columns]
        if not feats_presentes:
            continue
        for i in range(len(cluster_ids)):
            scores_matriz[i, j] = z_scores.iloc[i][feats_presentes].sum()

    # Atribuição gulosa: cluster com maior score para cada perfil, sem repetição
    nomes_clusters = {}
    atribuidos = set()  # perfis já atribuídos

    # Itera do cluster com maior score total para o menor
    for _ in range(len(cluster_ids)):
        melhor_score = -np.inf
        melhor_cluster_idx = -1
        melhor_perfil_idx  = -1

        for i in range(len(cluster_ids)):
            if cluster_ids[i] in nomes_clusters:
                continue
            for j in range(len(nomes_perfis)):
                if nomes_perfis[j] in atribuidos:
                    continue
                if scores_matriz[i, j] > melhor_score:
                    melhor_score = scores_matriz[i, j]
                    melhor_cluster_idx = i
                    melhor_perfil_idx  = j

        if melhor_cluster_idx == -1:
            break

        cluster_id  = cluster_ids[melhor_cluster_idx]
        nome_perfil = nomes_perfis[melhor_perfil_idx]
        nomes_clusters[cluster_id] = nome_perfil
        atribuidos.add(nome_perfil)

        print(f"  Cluster {cluster_id} -> {nome_perfil}  (Z-score chave={melhor_score:.3f})")

    # Atribui nome genérico para clusters sem perfil correspondente
    for cid in cluster_ids:
        if cid not in nomes_clusters:
            nomes_clusters[cid] = f"Misto_{cid}"
            print(f"  Cluster {cid} -> Misto_{cid}  (sem perfil correspondente)")

    return nomes_clusters


def visualizar_pca(
    X: np.ndarray,
    labels: np.ndarray,
    nomes_clusters: dict,
    titulo: str,
    caminho_saida: str,
    df: pd.DataFrame = None
) -> None:
    """
    Reduz a matriz para 2 componentes via PCA e plota scatter colorido.

    PCA é usado APENAS para visualização — o clustering foi feito no
    espaço completo de features. A variância explicada pelos 2 componentes
    é exibida nos eixos para contextualizar a qualidade da projeção.

    Args:
        X: Matriz de features normalizada (espaço completo).
        labels: Array de cluster IDs.
        nomes_clusters: Dicionário {cluster_id: nome}.
        titulo: Título do gráfico.
        caminho_saida: Caminho para salvar o PNG.
        df: DataFrame original (opcional) — usado para anotar nomes de jogadores.
    """
    print(f"\n--- Visualização PCA ({titulo}) ---")

    # Redução dimensional
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_2d = pca.fit_transform(X)
    var1, var2 = pca.explained_variance_ratio_ * 100

    print(f"  Variância explicada: PC1={var1:.1f}%  PC2={var2:.1f}%  Total={var1+var2:.1f}%")

    # Plota
    fig, ax = plt.subplots(figsize=(10, 7))

    cluster_ids_unicos = sorted(nomes_clusters.keys())

    for i, cid in enumerate(cluster_ids_unicos):
        mascara = labels == cid
        cor = PALETA_CORES[i % len(PALETA_CORES)]
        nome = nomes_clusters[cid]
        n = mascara.sum()

        ax.scatter(
            X_2d[mascara, 0],
            X_2d[mascara, 1],
            c=cor,
            label=f"{nome} (n={n})",
            alpha=0.75,
            edgecolors="white",
            linewidths=0.4,
            s=60,
            zorder=3
        )

    # Eixos e título
    ax.set_xlabel(f"Componente Principal 1  ({var1:.1f}% da variância)", fontsize=11)
    ax.set_ylabel(f"Componente Principal 2  ({var2:.1f}% da variância)", fontsize=11)
    ax.set_title(f"Clusters de Jogadores — {titulo}\n(PCA 2D)", fontsize=13, fontweight="bold", pad=14)
    ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
    ax.grid(True, linestyle="--", alpha=0.3, zorder=0)
    ax.axhline(0, color="gray", linewidth=0.5, alpha=0.5)
    ax.axvline(0, color="gray", linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=150)
    plt.close()
    print(f"  Gráfico salvo em: {caminho_saida}")


def salvar_resultados(
    df_outfield: pd.DataFrame,
    df_gk: pd.DataFrame,
    labels_outfield: np.ndarray,
    labels_gk: np.ndarray,
    nomes_outfield: dict,
    nomes_gk: dict,
    caminho_saida: str,
    stats_outfield: pd.DataFrame,
    stats_gk: pd.DataFrame
) -> None:
    """
    Adiciona colunas cluster_id e cluster_nome, concatena outfield+GK
    e salva o CSV final. Também salva tabelas de estatísticas por cluster.

    Args:
        df_outfield: DataFrame de jogadores de linha (dados originais filtrados).
        df_gk: DataFrame de goleiros (dados originais filtrados).
        labels_outfield: Array de cluster IDs para jogadores de linha.
        labels_gk: Array de cluster IDs para goleiros.
        nomes_outfield: {cluster_id: nome} para jogadores de linha.
        nomes_gk: {cluster_id: nome} para goleiros.
        caminho_saida: Caminho do CSV final.
        stats_outfield: DataFrame de médias por cluster (outfield).
        stats_gk: DataFrame de médias por cluster (GK).
    """
    print(f"\n{'='*60}")
    print("ETAPA FINAL — SALVANDO RESULTADOS")
    print(f"{'='*60}")

    # Adiciona colunas de cluster nos DataFrames
    df_out = df_outfield.copy()
    df_out["cluster_id"]   = labels_outfield
    df_out["cluster_nome"] = [nomes_outfield.get(l, f"Cluster_{l}") for l in labels_outfield]

    df_gk_final = df_gk.copy()
    df_gk_final["cluster_id"]   = labels_gk
    df_gk_final["cluster_nome"] = [nomes_gk.get(l, f"Cluster_{l}") for l in labels_gk]

    # Concatena e ordena
    df_final = pd.concat([df_out, df_gk_final], ignore_index=True)
    df_final = df_final.sort_values(["cluster_nome", "player"]).reset_index(drop=True)

    # Salva CSV principal
    df_final.to_csv(caminho_saida, index=False)
    print(f"\n  Arquivo salvo: {caminho_saida}  ({len(df_final)} jogadores)")

    # Exibe distribuição final
    print("\n  Distribuição por cluster:")
    contagem = df_final["cluster_nome"].value_counts().sort_index()
    for nome, n in contagem.items():
        pct = 100 * n / len(df_final)
        print(f"    {nome:<30} {n:>4} jogadores  ({pct:.1f}%)")

    # Salva tabelas de estatísticas
    stats_out_path = "outputs/cluster_stats_outfield.csv"
    stats_gk_path  = "outputs/cluster_stats_gk.csv"

    stats_outfield.to_csv(stats_out_path, index=False)
    stats_gk.to_csv(stats_gk_path, index=False)

    print(f"\n  Estatísticas salvas:")
    print(f"    {stats_out_path}")
    print(f"    {stats_gk_path}")


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    print("\n" + "="*60)
    print("  PIPELINE DE CLUSTERIZAÇÃO DE JOGADORES — LA LIGA")
    print("="*60)

    # ------------------------------------------------------------------
    # 1. Carrega dados
    # ------------------------------------------------------------------
    df = carregar_dados(CAMINHO_INPUT)

    # ------------------------------------------------------------------
    # 2. Filtra minutos mínimos e remove duplicatas
    # ------------------------------------------------------------------
    df = preparar_dados(df, min_minutos=MIN_MINUTOS)

    # ------------------------------------------------------------------
    # 3. Separa goleiros e jogadores de linha
    # ------------------------------------------------------------------
    df_outfield, df_gk = separar_goleiros(df)

    # ------------------------------------------------------------------
    # PIPELINE: JOGADORES DE LINHA
    # ------------------------------------------------------------------
    print(f"\n{'#'*60}")
    print("  PIPELINE — JOGADORES DE LINHA")
    print(f"{'#'*60}")

    print(f"\n{'='*60}")
    print("ETAPA 4 — TRATAMENTO DE NULOS (Jogadores de Linha)")
    print(f"{'='*60}")
    df_outfield = tratar_nulos(df_outfield, OUTFIELD_FEATURES)

    print(f"\n{'='*60}")
    print("ETAPA 5 — NORMALIZAÇÃO (Jogadores de Linha)")
    print(f"{'='*60}")
    X_out, scaler_out = normalizar_features(df_outfield, OUTFIELD_FEATURES)

    print(f"\n{'='*60}")
    print("ETAPA 6 — ESCOLHA DO K (Jogadores de Linha)")
    print(f"{'='*60}")
    avaliar_k_elbow(
        X_out, K_RANGE,
        titulo="Jogadores de Linha",
        caminho_saida="outputs/plots/elbow_outfield.png"
    )
    k_recomendado_out = avaliar_k_silhouette(
        X_out, K_RANGE_SILHOUETTE,
        titulo="Jogadores de Linha",
        caminho_saida="outputs/plots/silhouette_outfield.png"
    )
    # Usa k definido na constante (ajuste após análise dos gráficos)
    k_out = K_OUTFIELD
    print(f"\n  k utilizado (constante K_OUTFIELD): {k_out}")
    print(f"  k sugerido pelo silhouette         : {k_recomendado_out}")
    if k_out != k_recomendado_out:
        print(f"  [INFO] Os valores diferem — ajuste K_OUTFIELD={k_recomendado_out} se preferir.")

    print(f"\n{'='*60}")
    print("ETAPA 7 — TREINAMENTO KMEANS (Jogadores de Linha)")
    print(f"{'='*60}")
    modelo_out    = treinar_kmeans(X_out, k=k_out)
    labels_out    = modelo_out.labels_

    # Nomes provisórios para passar para analisar_clusters
    nomes_provisorios_out = {i: f"Cluster_{i}" for i in range(k_out)}

    print(f"\n{'='*60}")
    print("ETAPA 8 — ANÁLISE DOS CLUSTERS (Jogadores de Linha)")
    print(f"{'='*60}")
    stats_out  = analisar_clusters(df_outfield, labels_out, OUTFIELD_FEATURES, nomes_provisorios_out)
    nomes_out  = nomear_clusters(stats_out, PERFIS_OUTFIELD)

    # Atualiza coluna cluster_nome nas stats com nomes reais
    stats_out["cluster_nome"] = stats_out["cluster_id"].map(nomes_out)

    print(f"\n{'='*60}")
    print("ETAPA 9 — VISUALIZAÇÃO PCA (Jogadores de Linha)")
    print(f"{'='*60}")
    visualizar_pca(
        X_out, labels_out, nomes_out,
        titulo="Jogadores de Linha",
        caminho_saida="outputs/plots/pca_outfield.png",
        df=df_outfield
    )

    # ------------------------------------------------------------------
    # PIPELINE: GOLEIROS
    # ------------------------------------------------------------------
    print(f"\n{'#'*60}")
    print("  PIPELINE — GOLEIROS")
    print(f"{'#'*60}")

    if len(df_gk) < K_GK:
        print(f"\n  [AVISO] Apenas {len(df_gk)} goleiros após filtro de minutos.")
        print(f"  Reduzindo k de goleiros para {len(df_gk)} (ou pulando clustering).")
        k_gk = max(2, len(df_gk))
    else:
        k_gk = K_GK

    print(f"\n{'='*60}")
    print("ETAPA 4 — TRATAMENTO DE NULOS (Goleiros)")
    print(f"{'='*60}")
    df_gk = tratar_nulos(df_gk, GK_FEATURES)

    print(f"\n{'='*60}")
    print("ETAPA 5 — NORMALIZAÇÃO (Goleiros)")
    print(f"{'='*60}")
    X_gk, scaler_gk = normalizar_features(df_gk, GK_FEATURES)

    if len(df_gk) >= 4:
        print(f"\n{'='*60}")
        print("ETAPA 6 — ESCOLHA DO K (Goleiros)")
        print(f"{'='*60}")
        k_range_gk = range(1, min(len(df_gk), 7))
        k_range_sil_gk = range(2, min(len(df_gk), 7))
        avaliar_k_elbow(
            X_gk, k_range_gk,
            titulo="Goleiros",
            caminho_saida="outputs/plots/elbow_gk.png"
        )
        k_recomendado_gk = avaliar_k_silhouette(
            X_gk, k_range_sil_gk,
            titulo="Goleiros",
            caminho_saida="outputs/plots/silhouette_gk.png"
        )
        print(f"\n  k utilizado (constante K_GK): {k_gk}")
        print(f"  k sugerido pelo silhouette   : {k_recomendado_gk}")
        if k_gk != k_recomendado_gk:
            print(f"  [INFO] Os valores diferem — ajuste K_GK={k_recomendado_gk} se preferir.")

    print(f"\n{'='*60}")
    print("ETAPA 7 — TREINAMENTO KMEANS (Goleiros)")
    print(f"{'='*60}")
    modelo_gk  = treinar_kmeans(X_gk, k=k_gk)
    labels_gk  = modelo_gk.labels_

    nomes_provisorios_gk = {i: f"Cluster_{i}" for i in range(k_gk)}

    print(f"\n{'='*60}")
    print("ETAPA 8 — ANÁLISE DOS CLUSTERS (Goleiros)")
    print(f"{'='*60}")
    stats_gk  = analisar_clusters(df_gk, labels_gk, GK_FEATURES, nomes_provisorios_gk)
    nomes_gk  = nomear_clusters(stats_gk, PERFIS_GK)

    stats_gk["cluster_nome"] = stats_gk["cluster_id"].map(nomes_gk)

    print(f"\n{'='*60}")
    print("ETAPA 9 — VISUALIZAÇÃO PCA (Goleiros)")
    print(f"{'='*60}")
    visualizar_pca(
        X_gk, labels_gk, nomes_gk,
        titulo="Goleiros",
        caminho_saida="outputs/plots/pca_gk.png",
        df=df_gk
    )

    # ------------------------------------------------------------------
    # Salva resultados finais
    # ------------------------------------------------------------------
    salvar_resultados(
        df_outfield, df_gk,
        labels_out, labels_gk,
        nomes_out, nomes_gk,
        CAMINHO_OUTPUT,
        stats_out, stats_gk
    )

    print(f"\n{'='*60}")
    print("  PIPELINE CONCLUÍDO COM SUCESSO")
    print(f"{'='*60}")
    print("\nArquivos gerados:")
    arquivos = [
        CAMINHO_OUTPUT,
        "outputs/cluster_stats_outfield.csv",
        "outputs/cluster_stats_gk.csv",
        "outputs/plots/elbow_outfield.png",
        "outputs/plots/silhouette_outfield.png",
        "outputs/plots/pca_outfield.png",
        "outputs/plots/elbow_gk.png",
        "outputs/plots/silhouette_gk.png",
        "outputs/plots/pca_gk.png",
    ]
    for arq in arquivos:
        existe = "[OK]" if os.path.exists(arq) else "[--]"
        print(f"  {existe}  {arq}")

    # ------------------------------------------------------------------
    # Guia de interpretação
    # ------------------------------------------------------------------
    print(f"""
{'='*60}
  COMO INTERPRETAR OS CLUSTERS
{'='*60}

Os clusters identificam perfis comportamentais dos jogadores com
base em como eles jogam, não em qual posição estão cadastrados.

  Finalizador   — Alta xg_per90 e goals_per90. Jogadores que
                  buscam o gol e têm alta taxa de conversão.
                  Geralmente atacantes centrais e centroavantes.

  Criador       — Alto key_passes_per90, assists_per90 e xt_per90.
                  Jogadores que geram oportunidades para colegas.
                  Meias criadores, pontas assistentes, camisa 10.

  Driblador     — Alto dribbles_per90 e carries_per90. Jogadores
                  que progressam individualmente pela bola.
                  Pontas, extremos e atacantes de velocidade.

  Controlador   — Alto passes_per90 e pass_completion_pct.
                  Jogadores que distribuem o jogo e mantêm a posse.
                  Meias defensivos, líberos, armadores.

  Defensivo     — Alto clearances_per90 e defensive_actions_per90.
                  Jogadores focados em desarmar e proteger.
                  Zagueiros e volantes marcadores.

{'='*60}
  COMO USAR EM UM SISTEMA DE SCOUTING
{'='*60}

1. BUSCA POR PERFIL
   Dado que um clube precisa de um "Criador" (substituto de meia),
   filtre players_clusters.csv por cluster_nome == "Criador" e
   ordene por overall_score ou xt_per90 para ver os melhores.

2. COMPARAÇÃO DENTRO DO CLUSTER
   Jogadores do mesmo cluster são comparáveis entre si.
   Use cluster_stats_outfield.csv como referência de benchmark
   — quem está acima da média do cluster em quais dimensões?

3. DETECÇÃO DE TALENTOS SUB-UTILIZADOS
   Combine com laliga_undervalued_talents.csv: jogadores com
   alto undervalued_score dentro de um perfil valioso (Finalizador,
   Criador) são candidatos de alto valor de mercado.

4. ADAPTAÇÃO A NOVOS DADOS
   Para adicionar novos jogadores, escale suas features com os
   scalers retornados pelas funções (scaler_out / scaler_gk)
   e use modelo_out.predict() / modelo_gk.predict() para
   classificá-los diretamente.

5. AJUSTE DO K
   Os gráficos de cotovelo e silhouette mostram se k=5 é ideal.
   Se o silhouette recomendar k=4 ou k=6, edite K_OUTFIELD e
   reexecute — o pipeline renomeia os clusters automaticamente.
""")


if __name__ == "__main__":
    main()
