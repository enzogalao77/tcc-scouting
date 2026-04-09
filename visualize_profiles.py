"""
visualize_profiles.py
---------------------
Análise comparativa de redução dimensional para perfis de jogadores da La Liga.

Técnicas aplicadas (jogadores de linha, outfield):
  - PCA   — Análise de Componentes Principais
  - t-SNE — t-Distributed Stochastic Neighbor Embedding
  - UMAP  — Uniform Manifold Approximation and Projection

Outliers: calculados como distância euclidiana ao centroide do cluster
no espaço completo de 23 features (pré-redução). Os N mais distantes
por cluster são anotados nos PNGs e destacados nos HTMLs interativos.

Saídas geradas:
    outputs/plots/pca_perfis.png         — scatter PCA 2D com outliers anotados
    outputs/plots/tsne_perfis.png        — scatter t-SNE 2D com outliers anotados
    outputs/plots/umap_perfis.png        — scatter UMAP 2D com outliers anotados
    outputs/plots/pca_interativo.html    — PCA interativo (hover + destaque de outliers)
    outputs/plots/tsne_interativo.html   — t-SNE interativo (hover + destaque de outliers)
    outputs/plots/umap_interativo.html   — UMAP interativo (hover + destaque de outliers)

Uso:
    python visualize_profiles.py
"""

import os
import sys
import warnings
import numpy as np

# Força UTF-8 no terminal do Windows para nomes com acentos/caracteres especiais
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import umap
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONSTANTES
# ---------------------------------------------------------------------------

CAMINHO_METRICAS  = "data/processed/laliga_player_advanced_metrics.csv"
CAMINHO_CLUSTERS  = "outputs/players_clusters.csv"
CAMINHO_PLOTS     = "outputs/plots"

MIN_MINUTOS  = 300
RANDOM_STATE = 42

# Número de outliers anotados por cluster nos PNGs
N_OUTLIERS_ANOTADOS = 3

# Mesmas 23 features usadas no cluster_players.py
OUTFIELD_FEATURES = [
    "goals_per90",
    "xg_per90",
    "xg_overperformance",
    "shots_per90",
    "shots_on_target_pct",
    "goal_conversion_rate",
    "key_passes_per90",
    "assists_per90",
    "crosses_per90",
    "through_balls_per90",
    "dribbles_per90",
    "dribble_success_pct",
    "carries_per90",
    "progressive_actions_per90",
    "passes_per90",
    "pass_completion_pct",
    "pass_avg_length",
    "pressures_per90",
    "interceptions_per90",
    "clearances_per90",
    "duels_won_pct",
    "defensive_actions_per90",
    "xt_per90",
]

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

# Parâmetros das técnicas
TSNE_PERPLEXITY  = 30
TSNE_N_ITER      = 1000
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST    = 0.1


# ===========================================================================
# FUNÇÕES
# ===========================================================================

def carregar_preparar_dados() -> tuple:
    """
    Carrega métricas e clusters, filtra e normaliza para jogadores de linha.

    Returns:
        X_scaled   — matriz numpy normalizada (n_jogadores × 23 features)
        df_out     — DataFrame com colunas 'player', 'cluster_nome'
        scaler     — objeto StandardScaler treinado
    """
    print("\n" + "=" * 60)
    print("  CARREGANDO E PREPARANDO DADOS")
    print("=" * 60)

    df = pd.read_csv(CAMINHO_METRICAS)
    print(f"  Métricas carregadas : {df.shape[0]} jogadores × {df.shape[1]} colunas")

    df = df[df["total_minutes_played"] >= MIN_MINUTOS].copy()
    print(f"  Após filtro {MIN_MINUTOS}min  : {len(df)} jogadores")

    df = df.sort_values("total_minutes_played", ascending=False)
    df = df.drop_duplicates(subset="player_id", keep="first")
    print(f"  Após dedup player_id: {len(df)} jogadores")

    for col in OUTFIELD_FEATURES:
        if col in df.columns:
            p99 = df[col].quantile(0.99)
            df[col] = df[col].clip(upper=p99)

    df_out = df[df["position_category"] != "goalkeeper"].copy().reset_index(drop=True)
    print(f"  Jogadores de linha  : {len(df_out)}")

    df_clusters = pd.read_csv(CAMINHO_CLUSTERS)
    df_clusters = df_clusters[
        [c for c in ["player_id", "cluster_nome"] if c in df_clusters.columns]
    ].drop_duplicates(subset="player_id")

    df_out = df_out.merge(df_clusters[["player_id", "cluster_nome"]], on="player_id", how="left")
    df_out["cluster_nome"] = df_out["cluster_nome"].fillna("Desconhecido")
    print(f"  Clusters mapeados   : {df_out['cluster_nome'].nunique()} perfis únicos")
    print(f"  Distribuição: {df_out['cluster_nome'].value_counts().to_dict()}")

    features_presentes = [f for f in OUTFIELD_FEATURES if f in df_out.columns]
    for col in features_presentes:
        if df_out[col].isna().any():
            df_out[col] = df_out[col].fillna(df_out[col].median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_out[features_presentes].values)
    print(f"  Matriz normalizada  : {X_scaled.shape}")

    return X_scaled, df_out, scaler


def calcular_outliers(X_scaled: np.ndarray, cluster_nomes: pd.Series, n: int = N_OUTLIERS_ANOTADOS) -> pd.Series:
    """
    Calcula a distância euclidiana de cada jogador ao centroide do seu cluster
    no espaço completo de 23 features (pré-redução dimensional).

    O centroide é a média aritmética dos pontos do cluster nesse espaço.
    Jogadores mais distantes têm perfil atípico dentro do próprio cluster —
    são os outliers comportamentais.

    Args:
        X_scaled      — matriz normalizada (n_jogadores × 23)
        cluster_nomes — Series com nome do cluster por jogador
        n             — top-N outliers por cluster a marcar como outlier

    Returns:
        Series booleana: True = outlier (top-N mais distante do centroide no cluster)
    """
    distancias = np.zeros(len(cluster_nomes))
    clusters_unicos = cluster_nomes.unique()

    for nome in clusters_unicos:
        idx = np.where(cluster_nomes == nome)[0]
        centroide = X_scaled[idx].mean(axis=0)
        dists = np.linalg.norm(X_scaled[idx] - centroide, axis=1)
        distancias[idx] = dists

    dist_series = pd.Series(distancias, index=cluster_nomes.index, name="dist_centroide")

    # Marca top-N por cluster como outlier
    eh_outlier = pd.Series(False, index=cluster_nomes.index)
    for nome in clusters_unicos:
        idx_cluster = cluster_nomes[cluster_nomes == nome].index
        top_n = dist_series[idx_cluster].nlargest(n).index
        eh_outlier[top_n] = True

    return dist_series, eh_outlier


def plot_scatter_png(
    X_2d: np.ndarray,
    df_out: pd.DataFrame,
    dist_series: pd.Series,
    eh_outlier: pd.Series,
    titulo: str,
    xlabel: str,
    ylabel: str,
    caminho_saida: str,
) -> None:
    """
    Gera scatter plot 2D colorido por cluster com outliers destacados.

    Outliers: mesmo círculo da cor do cluster, porém maior e com borda preta
    espessa. Nome anotado apenas para o outlier mais extremo por cluster
    (o mais distante), mantendo o gráfico limpo.

    Args:
        X_2d          — coordenadas 2D (n × 2)
        df_out        — DataFrame com 'player' e 'cluster_nome'
        dist_series   — distâncias ao centroide
        eh_outlier    — Series booleana indicando outliers
        titulo / xlabel / ylabel — textos do gráfico
        caminho_saida — caminho do PNG de saída
    """
    cluster_nomes = df_out["cluster_nome"]
    player_col = "player" if "player" in df_out.columns else df_out.columns[0]
    clusters_unicos = sorted(cluster_nomes.unique())

    fig, ax = plt.subplots(figsize=(13, 9))

    cor_por_cluster = {
        nome: PALETA_CORES[i % len(PALETA_CORES)]
        for i, nome in enumerate(clusters_unicos)
    }

    # Pontos normais
    for nome in clusters_unicos:
        mascara_idx = ((cluster_nomes == nome) & (~eh_outlier)).values
        cor = cor_por_cluster[nome]
        ax.scatter(
            X_2d[mascara_idx, 0], X_2d[mascara_idx, 1],
            c=cor,
            label=f"{nome} (n={int((cluster_nomes == nome).sum())})",
            alpha=0.68, edgecolors="white", linewidths=0.4, s=50, zorder=3,
        )

    # Outliers: círculo maior, borda preta espessa — mesma cor do cluster
    for nome in clusters_unicos:
        mascara = (cluster_nomes == nome) & eh_outlier
        mascara_idx = mascara.values
        if not mascara.any():
            continue
        cor = cor_por_cluster[nome]

        ax.scatter(
            X_2d[mascara_idx, 0], X_2d[mascara_idx, 1],
            c=cor, s=160, edgecolors="black", linewidths=1.6,
            alpha=1.0, zorder=5,
        )

        # Anota apenas o outlier mais extremo do cluster (1 nome por cluster)
        idx_mais_extremo = dist_series[mascara].idxmax()
        pos = df_out.index.get_loc(idx_mais_extremo)
        nome_jogador = df_out.loc[idx_mais_extremo, player_col]
        ax.annotate(
            nome_jogador,
            xy=(X_2d[pos, 0], X_2d[pos, 1]),
            xytext=(9, 5),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold",
            color="black",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=cor, alpha=0.9, lw=1.0),
            zorder=6,
        )

    # Legenda com indicador de outlier
    from matplotlib.lines import Line2D
    outlier_marker = Line2D(
        [0], [0], marker="o", color="w",
        markerfacecolor="gray", markeredgecolor="black",
        markeredgewidth=1.6, markersize=10,
        label=f"Outlier do cluster (borda preta | top {N_OUTLIERS_ANOTADOS})",
    )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles + [outlier_marker],
        labels + [f"Outlier do cluster (borda preta | top {N_OUTLIERS_ANOTADOS})"],
        loc="upper right", fontsize=9.5, framealpha=0.92,
    )

    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(titulo, fontsize=14, fontweight="bold", pad=14)
    ax.grid(True, linestyle="--", alpha=0.3, zorder=0)
    ax.axhline(0, color="gray", linewidth=0.5, alpha=0.4)
    ax.axvline(0, color="gray", linewidth=0.5, alpha=0.4)

    plt.tight_layout()
    plt.savefig(caminho_saida, dpi=150)
    plt.close()
    print(f"  Salvo: {caminho_saida}")


def gerar_interativo(
    X_2d: np.ndarray,
    df_out: pd.DataFrame,
    dist_series: pd.Series,
    eh_outlier: pd.Series,
    tecnica: str,
    eixo_x: str,
    eixo_y: str,
    subtitulo: str,
    caminho_saida: str,
) -> None:
    """
    Gera HTML interativo com Plotly para qualquer técnica de redução dimensional.

    - Hover: nome do jogador, cluster, distância ao centroide, coordenadas
    - Outliers: marcador estrela (★) com borda preta, nome exibido no plot
    - Jogadores normais: círculo padrão

    Args:
        X_2d          — coordenadas 2D (n × 2)
        df_out        — DataFrame com 'player' e 'cluster_nome'
        dist_series   — distâncias ao centroide (23D)
        eh_outlier    — Series booleana indicando outliers
        tecnica       — nome da técnica para títulos ("PCA", "t-SNE", "UMAP")
        eixo_x / eixo_y — rótulos dos eixos
        subtitulo     — linha de subtítulo (ex: variância explicada, parâmetros)
        caminho_saida — caminho do HTML de saída
    """
    print(f"\n--- {tecnica} Interativo (Plotly) ---")

    cluster_nomes = df_out["cluster_nome"]
    clusters_unicos = sorted(cluster_nomes.unique())
    player_col = "player" if "player" in df_out.columns else df_out.columns[0]

    fig = go.Figure()

    for i, nome in enumerate(clusters_unicos):
        cor = PALETA_CORES[i % len(PALETA_CORES)]
        n_total = (cluster_nomes == nome).sum()

        # Jogadores normais
        mascara_normal = ((cluster_nomes == nome) & (~eh_outlier)).values
        if mascara_normal.any():
            nomes_j = df_out.loc[mascara_normal, player_col].values
            dists_j = dist_series[mascara_normal].values
            fig.add_trace(go.Scatter(
                x=X_2d[mascara_normal, 0],
                y=X_2d[mascara_normal, 1],
                mode="markers",
                name=f"{nome} (n={n_total})",
                legendgroup=nome,
                customdata=np.column_stack([nomes_j, [nome] * len(nomes_j), dists_j]),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Perfil: %{customdata[1]}<br>"
                    "Dist. centroide: %{customdata[2]:.3f}<br>"
                    f"{eixo_x.split()[0]}: %{{x:.2f}} | {eixo_y.split()[0]}: %{{y:.2f}}"
                    "<extra></extra>"
                ),
                marker=dict(size=8, color=cor, opacity=0.80, line=dict(width=0.5, color="white")),
            ))

        # Outliers: mesmo círculo, maior, borda preta espessa — nome no hover
        mascara_out = ((cluster_nomes == nome) & eh_outlier).values
        if mascara_out.any():
            nomes_o = df_out.loc[mascara_out, player_col].values
            dists_o = dist_series[mascara_out].values
            fig.add_trace(go.Scatter(
                x=X_2d[mascara_out, 0],
                y=X_2d[mascara_out, 1],
                mode="markers",
                name=f"Outlier — {nome}",
                legendgroup=nome,
                showlegend=True,
                customdata=np.column_stack([nomes_o, [nome] * len(nomes_o), dists_o]),
                hovertemplate=(
                    "<b>⚠ OUTLIER — %{customdata[0]}</b><br>"
                    "Perfil: %{customdata[1]}<br>"
                    "Dist. centroide: %{customdata[2]:.3f}<br>"
                    f"{eixo_x.split()[0]}: %{{x:.2f}} | {eixo_y.split()[0]}: %{{y:.2f}}"
                    "<extra></extra>"
                ),
                marker=dict(
                    symbol="circle", size=14, color=cor, opacity=1.0,
                    line=dict(width=2.5, color="black"),
                ),
            ))

    fig.update_layout(
        title=dict(
            text=(
                f"Perfis de Jogadores — {tecnica} Interativo<br>"
                f"<sup>{subtitulo} | La Liga | ≥300 min | "
                f"Outlier = borda preta (top {N_OUTLIERS_ANOTADOS} mais distante do centroide)</sup>"
            ),
            x=0.5,
            font=dict(size=17),
        ),
        xaxis_title=eixo_x,
        yaxis_title=eixo_y,
        legend=dict(
            title="Perfil / Cluster",
            bordercolor="#cccccc",
            borderwidth=1,
            font=dict(size=11),
            groupclick="toggleitem",
        ),
        plot_bgcolor="#f8f9fa",
        paper_bgcolor="white",
        width=1200,
        height=800,
        hovermode="closest",
    )

    fig.write_html(caminho_saida)
    print(f"  Salvo: {caminho_saida}")


def imprimir_outliers(df_out: pd.DataFrame, dist_series: pd.Series, eh_outlier: pd.Series) -> None:
    """Exibe tabela de outliers por cluster no terminal."""
    player_col = "player" if "player" in df_out.columns else df_out.columns[0]
    print("\n" + "=" * 60)
    print(f"  OUTLIERS POR CLUSTER (top {N_OUTLIERS_ANOTADOS} por dist. ao centroide)")
    print("=" * 60)
    for nome in sorted(df_out["cluster_nome"].unique()):
        mascara = (df_out["cluster_nome"] == nome) & eh_outlier
        jogadores = df_out.loc[mascara, player_col].values
        dists = dist_series[mascara].values
        ordem = np.argsort(dists)[::-1]
        print(f"\n  {nome}:")
        for j, d in zip(jogadores[ordem], dists[ordem]):
            print(f"    {j:<35}  dist={d:.3f}")


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    print("\n" + "=" * 60)
    print("  ANÁLISE DE PERFIS — PCA | t-SNE | UMAP")
    print("=" * 60)

    os.makedirs(CAMINHO_PLOTS, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Dados
    # ------------------------------------------------------------------
    X_scaled, df_out, _ = carregar_preparar_dados()
    cluster_nomes = df_out["cluster_nome"]

    # ------------------------------------------------------------------
    # 2. Outliers (calculados 1x no espaço original de 23 features)
    # ------------------------------------------------------------------
    print("\n--- Calculando outliers (distância ao centroide, 23D) ---")
    dist_series, eh_outlier = calcular_outliers(X_scaled, cluster_nomes)
    imprimir_outliers(df_out, dist_series, eh_outlier)

    # ------------------------------------------------------------------
    # 3. PCA
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  PCA — Análise de Componentes Principais")
    print("=" * 60)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    var1, var2 = pca.explained_variance_ratio_ * 100
    print(f"  Variância explicada: PC1={var1:.1f}%  PC2={var2:.1f}%  Total={var1+var2:.1f}%")

    plot_scatter_png(
        X_pca, df_out, dist_series, eh_outlier,
        titulo=f"Perfis de Jogadores — PCA 2D\n(Variância explicada: PC1={var1:.1f}% | PC2={var2:.1f}%)",
        xlabel=f"Componente Principal 1  ({var1:.1f}% da variância)",
        ylabel=f"Componente Principal 2  ({var2:.1f}% da variância)",
        caminho_saida=os.path.join(CAMINHO_PLOTS, "pca_perfis.png"),
    )

    gerar_interativo(
        X_pca, df_out, dist_series, eh_outlier,
        tecnica="PCA",
        eixo_x=f"PC1 ({var1:.1f}% da variância)",
        eixo_y=f"PC2 ({var2:.1f}% da variância)",
        subtitulo=f"PC1={var1:.1f}% | PC2={var2:.1f}% | Total={var1+var2:.1f}%",
        caminho_saida=os.path.join(CAMINHO_PLOTS, "pca_interativo.html"),
    )

    # ------------------------------------------------------------------
    # 4. t-SNE
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  t-SNE — t-Distributed Stochastic Neighbor Embedding")
    print("=" * 60)
    print(f"  Parâmetros: perplexity={TSNE_PERPLEXITY}, n_iter={TSNE_N_ITER}")

    tsne = TSNE(
        n_components=2,
        perplexity=TSNE_PERPLEXITY,
        max_iter=TSNE_N_ITER,
        random_state=RANDOM_STATE,
        init="pca",
        learning_rate="auto",
    )
    X_tsne = tsne.fit_transform(X_scaled)
    print(f"  KL divergence final: {tsne.kl_divergence_:.4f}")

    plot_scatter_png(
        X_tsne, df_out, dist_series, eh_outlier,
        titulo=f"Perfis de Jogadores — t-SNE 2D\n(perplexity={TSNE_PERPLEXITY} | KL divergence={tsne.kl_divergence_:.3f})",
        xlabel="t-SNE Dimensão 1",
        ylabel="t-SNE Dimensão 2",
        caminho_saida=os.path.join(CAMINHO_PLOTS, "tsne_perfis.png"),
    )

    gerar_interativo(
        X_tsne, df_out, dist_series, eh_outlier,
        tecnica="t-SNE",
        eixo_x="t-SNE Dimensão 1",
        eixo_y="t-SNE Dimensão 2",
        subtitulo=f"perplexity={TSNE_PERPLEXITY} | KL divergence={tsne.kl_divergence_:.3f}",
        caminho_saida=os.path.join(CAMINHO_PLOTS, "tsne_interativo.html"),
    )

    # ------------------------------------------------------------------
    # 5. UMAP
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  UMAP — Uniform Manifold Approximation and Projection")
    print("=" * 60)
    print(f"  Parâmetros: n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST}")

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        random_state=RANDOM_STATE,
    )
    X_umap = reducer.fit_transform(X_scaled)

    plot_scatter_png(
        X_umap, df_out, dist_series, eh_outlier,
        titulo=f"Perfis de Jogadores — UMAP 2D\n(n_neighbors={UMAP_N_NEIGHBORS} | min_dist={UMAP_MIN_DIST})",
        xlabel="UMAP Dimensão 1",
        ylabel="UMAP Dimensão 2",
        caminho_saida=os.path.join(CAMINHO_PLOTS, "umap_perfis.png"),
    )

    # ------------------------------------------------------------------
    # 6. UMAP interativo (Plotly)
    # ------------------------------------------------------------------
    gerar_interativo(
        X_umap, df_out, dist_series, eh_outlier,
        tecnica="UMAP",
        eixo_x="UMAP Dimensão 1",
        eixo_y="UMAP Dimensão 2",
        subtitulo=f"n_neighbors={UMAP_N_NEIGHBORS} | min_dist={UMAP_MIN_DIST}",
        caminho_saida=os.path.join(CAMINHO_PLOTS, "umap_interativo.html"),
    )

    # ------------------------------------------------------------------
    # Resumo final
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  CONCLUÍDO — Arquivos gerados:")
    print("=" * 60)
    arquivos = [
        os.path.join(CAMINHO_PLOTS, "pca_perfis.png"),
        os.path.join(CAMINHO_PLOTS, "tsne_perfis.png"),
        os.path.join(CAMINHO_PLOTS, "umap_perfis.png"),
        os.path.join(CAMINHO_PLOTS, "pca_interativo.html"),
        os.path.join(CAMINHO_PLOTS, "tsne_interativo.html"),
        os.path.join(CAMINHO_PLOTS, "umap_interativo.html"),
    ]
    for arq in arquivos:
        existe = "[OK]" if os.path.exists(arq) else "[--]"
        print(f"  {existe}  {arq}")


if __name__ == "__main__":
    main()
