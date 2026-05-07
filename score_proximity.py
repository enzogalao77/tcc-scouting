"""
score_proximity.py
------------------
Novo modelo de score: distância ao melhor jogador do cluster no espaço UMAP.

Lógica:
  1. Projeta todos os jogadores no espaço UMAP 2D (mesmos parâmetros de visualize_profiles.py)
  2. Define o "jogador de referência" de cada cluster = maior overall_score
  3. Calcula a distância euclidiana de cada jogador ao seu referencial
  4. Normaliza a distância dentro do cluster → umap_proximity (0=longe, 1=idêntico)
  5. Se disponível, integra valor de mercado (Transfermarkt):
       proximity_undervalue_score = umap_proximity × (1 / market_value_norm_log)
     Sem valor de mercado:
       proximity_undervalue_score = umap_proximity × exposure_bonus

Score interpretação:
  - Alta proximidade  + baixo valor de mercado  →  ALTAMENTE subvalorizado
  - Alta proximidade  + alto valor de mercado   →  bem precificado
  - Baixa proximidade + qualquer valor          →  perfil diferente do melhor

Saídas:
    outputs/players_proximity_scores.csv  — todos os jogadores com novo score
    outputs/proximity_top_talents.csv     — top 50 talentos jovens sub-valorizados
    outputs/plots/umap_proximity.html     — HTML interativo (Plotly)

Uso:
    python score_proximity.py
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import umap
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Garante que os scores refinados estejam atualizados antes de rodar
import refine_scores as _refine
_refine.main()

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Configuração — idêntica ao visualize_profiles.py para consistência
# ---------------------------------------------------------------------------

CAMINHO_METRICAS      = "data/processed/laliga_player_advanced_metrics.csv"
CAMINHO_CLUSTERS      = "outputs/players_refined_scores.csv"
CAMINHO_CLUSTER_STATS = "outputs/cluster_stats_outfield.csv"
CAMINHO_MV            = "data/processed/player_market_values.csv"
OUTPUT_DIR         = Path("outputs")
PLOTS_DIR          = OUTPUT_DIR / "plots"

MIN_MINUTOS        = 300
MAX_AGE_SCOUT      = 23
MIN_MIN_SCOUT      = 600
MIN_MIN_REFERENCIA = 1800  # mínimo de minutos para ser elegível como referência (~20 jogos)
RANDOM_STATE  = 42

UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST    = 0.1

OUTFIELD_FEATURES = [
    "goals_per90", "xg_per90", "xg_overperformance",
    "shots_per90", "shots_on_target_pct", "goal_conversion_rate",
    "key_passes_per90", "assists_per90", "crosses_per90", "through_balls_per90",
    "dribbles_per90", "dribble_success_pct", "carries_per90", "progressive_actions_per90",
    "passes_per90", "pass_completion_pct", "pass_avg_length",
    "pressures_per90", "interceptions_per90", "clearances_per90",
    "duels_won_pct", "defensive_actions_per90", "xt_per90",
]

CLUSTER_COLORS = {
    # Módulo A — Atacantes (vermelhos/laranjas)
    "A1_Finalizador_Puro":     "#E63946",
    "A2_9_Associativo":        "#FF6B35",
    "A3_Ala_Finalizadora":     "#FF9800",
    "A4_Ala_Profundidade":     "#FFC107",
    "A5_Atacante_Transicao":   "#FF5722",
    "A6_10_Classico":          "#E91E63",
    # Módulo B — Meias (azuis)
    "B1_Meia_Ruptura":         "#2196F3",
    "B2_Organizador_Classico": "#03A9F4",
    "B3_Box_to_Box":           "#00BCD4",
    "B4_Meia_Shadow":          "#3F51B5",
    "B5_Volante_Ancora":       "#9C27B0",
    "B6_Pivo_Tecnico":         "#673AB7",
    # Módulo C — Defensivos (verdes/neutros)
    "C1_Zagueiro_Saida":       "#4CAF50",
    "C2_Zagueiro_Marcacao":    "#8BC34A",
    "C3_Libero_Moderno":       "#CDDC39",
    "C4_Lateral_Ofensivo":     "#009688",
    "C5_Lateral_Defensivo":    "#607D8B",
    "C6_Zagueiro_Cobertura":   "#795548",
    # Fallback para clusters com nomes inesperados
    "Misto_0": "#AAAAAA", "Misto_1": "#BBBBBB", "Misto_2": "#CCCCCC",
    "Misto_3": "#DDDDDD", "Misto_4": "#EEEEEE", "Misto_5": "#999999",
}


# ===========================================================================
# 1. CARREGAR E PREPARAR DADOS
# ===========================================================================

def carregar_dados():
    print("\n" + "=" * 60)
    print("  1. CARREGANDO DADOS")
    print("=" * 60)

    df_adv = pd.read_csv(CAMINHO_METRICAS)
    df_ref = pd.read_csv(CAMINHO_CLUSTERS)

    # Colunas necessárias do refined_scores
    cols_ref = [
        "player_id", "cluster_id", "cluster_nome", "overall_score",
        "refined_undervalued_score", "exposure_bonus",
        "age_at_last_season", "is_elite_club", "birth_year",
    ]
    cols_ref_available = [c for c in cols_ref if c in df_ref.columns]

    # overall_score existe nos dois arquivos — usa o do refined_scores (mais completo)
    df_adv_clean = df_adv.drop(columns=["overall_score"], errors="ignore")
    df = df_adv_clean.merge(df_ref[cols_ref_available], on="player_id", how="inner")

    # Filtro outfield + minutos mínimos
    df = df[
        (df["total_minutes_played"] >= MIN_MINUTOS) &
        (~df["cluster_nome"].str.startswith("GK", na=True))
    ].copy()

    # Sem duplicatas de player_id (mantém com mais minutos)
    df = df.sort_values("total_minutes_played", ascending=False)
    df = df.drop_duplicates(subset="player_id", keep="first").reset_index(drop=True)

    print(f"  Jogadores de linha (≥{MIN_MINUTOS}min): {len(df)}")
    print(f"  Clusters: {df['cluster_nome'].value_counts().to_dict()}")
    return df


# ===========================================================================
# 2. PREPROCESSAMENTO
# ===========================================================================

def preprocessar(df):
    print("\n" + "=" * 60)
    print("  2. PREPROCESSAMENTO")
    print("=" * 60)

    X = df[OUTFIELD_FEATURES].copy()

    # Imputação por mediana
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    # Winsorização p99 (mesmo que cluster_players.py)
    p99 = np.percentile(X_imp, 99, axis=0)
    p01 = np.percentile(X_imp, 1,  axis=0)
    X_imp = np.clip(X_imp, p01, p99)

    # Normalização
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    print(f"  Features: {X_scaled.shape[1]}")
    print(f"  Jogadores: {X_scaled.shape[0]}")
    return X_scaled


# ===========================================================================
# 3. UMAP
# ===========================================================================

def computar_umap(X_scaled):
    print("\n" + "=" * 60)
    print("  3. UMAP")
    print("=" * 60)

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        random_state=RANDOM_STATE,
    )
    print("  Ajustando UMAP...")
    coords = reducer.fit_transform(X_scaled)
    print(f"  Projeção: {coords.shape}")
    return coords


# ===========================================================================
# 4. REFERÊNCIA E DISTÂNCIA POR CLUSTER
# ===========================================================================

def _calcular_cluster_fit(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula cluster_fit_score: média do percentil de cada jogador nas
    features DEFINIDORAS do seu cluster (derivadas dos centroides KMeans).

    Por que não usar overall_score?
      overall_score é normalizado por position_category (min-max dentro do grupo
      posicional), então Song (Midfielder) e Messi (Attacking Mid) estão em
      escalas diferentes e não podem ser comparados diretamente.

    cluster_fit_score resolve isso:
      1. Carrega os centroides do cluster (cluster_stats_outfield.csv)
      2. Para cada cluster, identifica as N features onde aquele cluster se
         destaca mais (Z-score do centroide mais alto = feature definidora)
      3. Para cada jogador, calcula o percentil dentro do cluster nessas features
      4. cluster_fit_score = média dos percentis nas features definidoras
    """
    N_DEFINING = 6   # features mais características por cluster

    cluster_stats = pd.read_csv(CAMINHO_CLUSTER_STATS)
    feature_cols  = [c for c in cluster_stats.columns
                     if c not in ("cluster_id", "cluster_nome")]

    # Z-score dos centroides (entre clusters) → identifica o que diferencia cada um
    stats_z = cluster_stats[feature_cols].apply(
        lambda x: (x - x.mean()) / (x.std() + 1e-9), axis=0
    )

    # Mapa cluster_id → lista de features definidoras
    cluster_defining: dict[int, list[str]] = {}
    for i, row in cluster_stats.iterrows():
        cid     = int(row["cluster_id"])
        z_row   = stats_z.iloc[i]
        defining = z_row.nlargest(N_DEFINING).index.tolist()
        cluster_defining[cid] = defining

    print("  Features definidoras por cluster:")
    for cid, feats in cluster_defining.items():
        cname = cluster_stats.loc[cluster_stats["cluster_id"] == cid, "cluster_nome"].iloc[0]
        print(f"    {cname:<14} → {feats}")

    # Calcula cluster_fit_score = média dos percentis intra-cluster
    def fit_score_group(group):
        cid      = int(group["cluster_id"].iloc[0])
        defining = cluster_defining.get(cid, feature_cols[:N_DEFINING])
        group    = group.copy()
        pcts = []
        for feat in defining:
            if feat in group.columns:
                pcts.append(group[feat].rank(pct=True))
        group["cluster_fit_score"] = sum(pcts) / len(pcts) if pcts else 0.5
        return group

    df = df.groupby("cluster_id", group_keys=False).apply(fit_score_group)
    return df


def calcular_proximidade(df):
    print("\n" + "=" * 60)
    print("  4. JOGADORES DE REFERÊNCIA E PROXIMIDADE")
    print("=" * 60)

    # Calcula cluster_fit_score (substitui overall_score para a referência)
    print("\n  Calculando cluster-fit scores...")
    df = _calcular_cluster_fit(df)

    # Jogador de referência = maior cluster_fit_score entre elegíveis (≥ MIN_MIN_REFERENCIA)
    # Fallback por cluster: se < 3 candidatos no threshold principal, usa 700 min
    # Evita viés de amostra pequena E garante referência razoável em clusters heterogêneos
    # Fallback adaptativo: se o melhor fit disponível com 1800 min for baixo (< 0.75),
    # o cluster é heterogêneo e não há arquétipo claro com amostra grande —
    # cai para 700 min para encontrar um representante mais típico do perfil
    MIN_MIN_FALLBACK  = 700
    FIT_FALLBACK_TRIG = 0.75
    idx_ref_list = []
    for cid, group in df.groupby("cluster_id"):
        eligible = group[group["total_minutes_played"] >= MIN_MIN_REFERENCIA]
        best_fit = eligible["cluster_fit_score"].max() if not eligible.empty else 0
        if best_fit < FIT_FALLBACK_TRIG:
            eligible_fb = group[group["total_minutes_played"] >= MIN_MIN_FALLBACK]
            cname = group["cluster_nome"].iloc[0]
            print(f"  [fallback {MIN_MIN_FALLBACK}min] {cname} — melhor fit com {MIN_MIN_REFERENCIA}min: {best_fit:.3f} < {FIT_FALLBACK_TRIG}")
            eligible = eligible_fb if not eligible_fb.empty else eligible
        if not eligible.empty:
            idx_ref_list.append(eligible["cluster_fit_score"].idxmax())
    idx_ref = pd.Index(idx_ref_list)
    ref_map = df.loc[
        idx_ref,
        ["cluster_id", "player", "team", "umap_x", "umap_y",
         "cluster_fit_score", "overall_score"]
    ].copy()
    ref_map.columns = [
        "cluster_id", "ref_player", "ref_team", "ref_x", "ref_y",
        "ref_fit_score", "ref_overall_score"
    ]
    # MV do referencial será adicionada depois do merge com market values
    # (guardamos o player_id do ref para cruzar depois)

    print("\n  Jogadores de referência por cluster:")
    for _, r in ref_map.iterrows():
        cluster_name = df.loc[df["cluster_id"] == r["cluster_id"], "cluster_nome"].iloc[0]
        print(f"    {cluster_name:<15} → {r['ref_player']:<30} ({r['ref_team']}) — fit: {r['ref_fit_score']:.3f}")

    df = df.merge(ref_map, on="cluster_id", how="left")

    # Expõe cluster_fit_score na coluna ref_ para consistência
    df["ref_cluster_fit_score"] = df["ref_fit_score"]

    # Distância euclidiana no UMAP
    df["umap_dist_to_ref"] = np.sqrt(
        (df["umap_x"] - df["ref_x"]) ** 2 +
        (df["umap_y"] - df["ref_y"]) ** 2
    )

    # Normaliza dentro do cluster (0=mais distante, 1=referência)
    def norm_dist(group):
        d_max = group["umap_dist_to_ref"].max()
        group = group.copy()
        if d_max > 0:
            group["umap_proximity"] = 1 - group["umap_dist_to_ref"] / d_max
        else:
            group["umap_proximity"] = 1.0
        return group

    df = df.groupby("cluster_id", group_keys=False).apply(norm_dist)

    # Percentil de proximidade dentro do cluster
    def prox_percentile(group):
        group = group.copy()
        group["proximity_percentile"] = group["umap_proximity"].rank(pct=True)
        return group

    df = df.groupby("cluster_id", group_keys=False).apply(prox_percentile)

    print(f"\n  Distância média ao referencial por cluster:")
    for cname, g in df.groupby("cluster_nome"):
        print(f"    {cname:<15} — média: {g['umap_dist_to_ref'].mean():.3f} | max: {g['umap_dist_to_ref'].max():.3f}")

    return df


# ===========================================================================
# 5. VALOR DE MERCADO
# ===========================================================================

def integrar_market_value(df):
    print("\n" + "=" * 60)
    print("  5. VALOR DE MERCADO")
    print("=" * 60)

    mv_path = Path(CAMINHO_MV)
    if not mv_path.exists():
        print("  [INFO] Arquivo de valores de mercado não encontrado.")
        print("         Execute fetch_market_values.py primeiro.")
        print("         Usando exposure_bonus como proxy de visibilidade.")
        df["market_value_eur"] = np.nan
        df["market_value_norm"] = np.nan
        df["has_market_value"] = False
        return df, False

    mv = pd.read_csv(mv_path)

    # Agrega por player_id: usa o valor de PICO (máximo entre temporadas)
    # Justificativa: o pico reflete o momento de maior reconhecimento de mercado.
    mv_peak = (mv.dropna(subset=["market_value_eur"])
                 .sort_values("market_value_eur", ascending=False)
                 .drop_duplicates("player_id")[["player_id", "market_value_eur", "season"]]
                 .rename(columns={"season": "mv_peak_season"}))

    n_before = len(df)
    df = df.merge(mv_peak, on="player_id", how="left")

    n_matched = df["market_value_eur"].notna().sum()
    print(f"  Jogadores com valor de mercado: {n_matched}/{n_before} ({100*n_matched/n_before:.1f}%)")

    if n_matched == 0:
        df["market_value_norm"] = np.nan
        df["has_market_value"] = False
        return df, False

    # Valor de mercado do jogador de referência de cada cluster
    ref_mv = (df[df["player"] == df["ref_player"]]
              [["cluster_id", "market_value_eur"]]
              .drop_duplicates("cluster_id")
              .rename(columns={"market_value_eur": "ref_market_value_eur"}))
    df = df.merge(ref_mv, on="cluster_id", how="left")

    print(f"  Valor mín:    €{df['market_value_eur'].min()/1e6:.1f}M")
    print(f"  Valor mediana: €{df['market_value_eur'].median()/1e6:.1f}M")
    print(f"  Valor máx:    €{df['market_value_eur'].max()/1e6:.1f}M")
    print(f"\n  MV dos referenciais por cluster:")
    for _, r in ref_mv.iterrows():
        cname = df.loc[df["cluster_id"] == r["cluster_id"], "cluster_nome"].iloc[0]
        ref_name = df.loc[df["cluster_id"] == r["cluster_id"], "ref_player"].iloc[0]
        mv_str = f"€{r['ref_market_value_eur']/1e6:.1f}M" if pd.notna(r["ref_market_value_eur"]) else "—"
        print(f"    {cname:<14} {ref_name:<32} {mv_str}")

    df["has_market_value"] = True
    return df, True


# ===========================================================================
# 6. SCORE FINAL
# ===========================================================================

def calcular_score(df, has_market_value: bool):
    print("\n" + "=" * 60)
    print("  6. PROXIMITY UNDERVALUE SCORE")
    print("=" * 60)

    if has_market_value:
        # Score = proximidade × gap de valor em relação ao referencial
        #
        # mv_gap = (ref_mv - player_mv) / ref_mv
        #   → 0   se o jogador vale igual ao referencial (sem oportunidade)
        #   → 1   se o jogador vale €0 (máxima oportunidade)
        #   → neg se o jogador vale MAIS que o referencial (não subvalorizado)
        #
        # proximity_undervalue_score = umap_proximity × mv_gap
        #
        # Interpretação: jogador próximo ao outlier do cluster E muito mais
        # barato que ele → alto score → candidato subvalorizado.

        mask_both = df["market_value_eur"].notna() & df["ref_market_value_eur"].notna()
        mask_ref_zero = df["ref_market_value_eur"].fillna(0) == 0

        # Calcula mv_gap (clipa em 0: não penaliza quem vale mais que o ref)
        df["mv_gap"] = np.nan
        valid = mask_both & ~mask_ref_zero
        df.loc[valid, "mv_gap"] = (
            (df.loc[valid, "ref_market_value_eur"] - df.loc[valid, "market_value_eur"])
            / df.loc[valid, "ref_market_value_eur"]
        ).clip(lower=0, upper=1)

        df.loc[valid, "proximity_undervalue_score"] = (
            df.loc[valid, "umap_proximity"] * df.loc[valid, "mv_gap"]
        )

        # Sem MV do jogador ou do ref: usa exposure_bonus como proxy
        no_mv = ~valid
        df.loc[no_mv, "proximity_undervalue_score"] = (
            df.loc[no_mv, "umap_proximity"] * df.loc[no_mv, "exposure_bonus"]
        )
        print("  Fórmula (com MV): umap_proximity × (ref_mv − player_mv) / ref_mv")
        print("  Interpretação: próximo do melhor + muito mais barato → score alto")
    else:
        df["proximity_undervalue_score"] = df["umap_proximity"] * df["exposure_bonus"]
        print("  Fórmula (sem MV): proximity × exposure_bonus")

    print(f"\n  Score — média:  {df['proximity_undervalue_score'].mean():.3f}")
    print(f"  Score — máximo: {df['proximity_undervalue_score'].max():.3f}")

    # Top geral
    top_all = df.nlargest(10, "proximity_undervalue_score")
    print("\n  Top 10 (geral):")
    for _, r in top_all.iterrows():
        mv_str = f"€{r['market_value_eur']/1e6:.1f}M" if pd.notna(r.get("market_value_eur")) else "—"
        print(f"    {r['player']:<28} {r['cluster_nome']:<14} prox:{r['umap_proximity']:.2f}  score:{r['proximity_undervalue_score']:.3f}  MV:{mv_str}")

    return df


# ===========================================================================
# 7. SALVAR RESULTADOS
# ===========================================================================

def salvar_resultados(df):
    print("\n" + "=" * 60)
    print("  7. SALVANDO RESULTADOS")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base_cols = [
        "player_id", "player", "team", "position_category",
        "cluster_id", "cluster_nome",
        "total_minutes_played", "age_at_last_season", "is_elite_club",
        "overall_score", "cluster_fit_score", "refined_undervalued_score", "exposure_bonus",
        "ref_player", "ref_team", "ref_fit_score",
        "umap_x", "umap_y",
        "umap_dist_to_ref", "umap_proximity", "proximity_percentile",
        "proximity_undervalue_score",
    ]
    mv_cols = ["market_value_eur", "mv_peak_season", "ref_market_value_eur", "mv_gap"] if "market_value_eur" in df.columns else []
    out_cols = [c for c in base_cols + mv_cols if c in df.columns]

    df[out_cols].to_csv(OUTPUT_DIR / "players_proximity_scores.csv", index=False)
    print(f"  Salvo: outputs/players_proximity_scores.csv ({len(df)} jogadores)")

    # Top talentos jovens (mesmo critério do refined_scores)
    top_mask = (
        (~df["is_elite_club"]) &
        (df["age_at_last_season"] <= MAX_AGE_SCOUT) &
        (df["total_minutes_played"] >= MIN_MIN_SCOUT)
    )
    top = df[top_mask].sort_values("proximity_undervalue_score", ascending=False).head(50)
    top[out_cols].to_csv(OUTPUT_DIR / "proximity_top_talents.csv", index=False)
    print(f"  Salvo: outputs/proximity_top_talents.csv ({len(top)} talentos)")

    print("\n  Top 20 talentos jovens (≤23, não-elite, ≥600min):")
    for i, (_, r) in enumerate(top.head(20).iterrows(), 1):
        mv_str = f"€{r['market_value_eur']/1e6:.1f}M" if "market_value_eur" in r and pd.notna(r["market_value_eur"]) else "—"
        age = int(r["age_at_last_season"]) if pd.notna(r.get("age_at_last_season")) else "?"
        print(
            f"  {i:>2}. {r['player']:<28} {r['cluster_nome']:<14} "
            f"age:{age}  prox:{r['umap_proximity']:.2f}  score:{r['proximity_undervalue_score']:.3f}  MV:{mv_str}"
        )

    return top


# ===========================================================================
# 8. VISUALIZAÇÃO UMAP INTERATIVA
# ===========================================================================

def gerar_html(df, top_talentos):
    print("\n" + "=" * 60)
    print("  8. GERANDO HTML INTERATIVO")
    print("=" * 60)

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Referências (um por cluster)
    refs = df.drop_duplicates("cluster_id").set_index("cluster_id")

    # -----------------------------------------------------------------------
    # Traços: jogadores normais + referências + top talentos (3 modos de cor)
    # -----------------------------------------------------------------------

    fig = go.Figure()

    # ---- Modo 1: COLORIDO POR CLUSTER (sempre visível no início) ----

    for cluster_name, group in df.groupby("cluster_nome"):
        color = CLUSTER_COLORS.get(cluster_name, "#888888")

        # Filtra referências e top talentos para separar visualmente
        is_ref   = group["player"] == group["ref_player"]
        is_top   = group["player_id"].isin(top_talentos["player_id"])
        normal   = group[~is_ref & ~is_top]
        top_grp  = group[~is_ref & is_top]
        ref_grp  = group[is_ref]

        # Hover text comum
        def hover(g):
            lines = []
            for _, r in g.iterrows():
                mv = f"€{r['market_value_eur']/1e6:.1f}M" if "market_value_eur" in r and pd.notna(r.get("market_value_eur")) else "—"
                age = int(r["age_at_last_season"]) if pd.notna(r.get("age_at_last_season")) else "?"
                lines.append(
                    f"<b>{r['player']}</b><br>"
                    f"Time: {r['team']}<br>"
                    f"Cluster: {r['cluster_nome']}<br>"
                    f"Ref: {r['ref_player']} ({r['ref_team']})<br>"
                    f"Proximidade: {r['umap_proximity']:.3f}<br>"
                    f"Distância ao ref: {r['umap_dist_to_ref']:.2f}<br>"
                    f"Proximity Score: {r['proximity_undervalue_score']:.3f}<br>"
                    f"Overall Score: {r['overall_score']:.3f}<br>"
                    f"Valor de Mercado: {mv}<br>"
                    f"Idade: {age}<br>"
                    f"Minutos: {int(r['total_minutes_played'])}"
                )
            return lines

        # Jogadores normais
        if len(normal) > 0:
            fig.add_trace(go.Scatter(
                x=normal["umap_x"], y=normal["umap_y"],
                mode="markers",
                name=cluster_name,
                legendgroup=cluster_name,
                showlegend=True,
                marker=dict(color=color, size=7, opacity=0.65,
                            line=dict(width=0.5, color="white")),
                text=hover(normal), hovertemplate="%{text}<extra></extra>",
                visible=True,
            ))

        # Top talentos do cluster (destaque leve)
        if len(top_grp) > 0:
            fig.add_trace(go.Scatter(
                x=top_grp["umap_x"], y=top_grp["umap_y"],
                mode="markers",
                name=f"{cluster_name} ★ Talento",
                legendgroup=cluster_name,
                showlegend=False,
                marker=dict(color=color, size=11, opacity=0.95,
                            symbol="diamond",
                            line=dict(width=1.5, color="black")),
                text=hover(top_grp), hovertemplate="%{text}<extra></extra>",
                visible=True,
            ))

        # Referência (um por cluster)
        if len(ref_grp) > 0:
            fig.add_trace(go.Scatter(
                x=ref_grp["umap_x"], y=ref_grp["umap_y"],
                mode="markers+text",
                name=f"{cluster_name} — Referência",
                legendgroup=cluster_name,
                showlegend=True,
                marker=dict(color=color, size=16, opacity=1.0,
                            symbol="circle",
                            line=dict(width=2.5, color="black")),
                text=ref_grp["player"],
                textposition="top center",
                textfont=dict(size=9, color="black"),
                hovertext=hover(ref_grp), hovertemplate="%{hovertext}<extra></extra>",
                visible=True,
            ))

    # ---- Modo 2: COLORIDO POR PROXIMITY SCORE (heatmap contínuo) ----

    fig.add_trace(go.Scatter(
        x=df["umap_x"], y=df["umap_y"],
        mode="markers",
        name="Proximity Score (escala)",
        showlegend=True,
        marker=dict(
            color=df["proximity_undervalue_score"],
            colorscale="RdYlGn",
            cmin=0, cmax=df["proximity_undervalue_score"].max(),
            size=7,
            opacity=0.8,
            colorbar=dict(title="Proximity<br>Score", thickness=12, x=1.02),
            line=dict(width=0.5, color="white"),
        ),
        text=[
            f"<b>{r['player']}</b><br>"
            f"Time: {r['team']}<br>"
            f"Cluster: {r['cluster_nome']}<br>"
            f"Proximity Score: {r['proximity_undervalue_score']:.3f}<br>"
            f"Proximidade: {r['umap_proximity']:.3f}<br>"
            f"Overall Score: {r['overall_score']:.3f}"
            for _, r in df.iterrows()
        ],
        hovertemplate="%{text}<extra></extra>",
        visible=False,  # visível ao mudar modo
    ))

    # ---- Modo 3: COLORIDO POR VALOR DE MERCADO ----

    if "market_value_eur" in df.columns and df["market_value_eur"].notna().sum() > 0:
        df_mv = df.copy()
        mv_vals = df_mv["market_value_eur"].fillna(-1)
        fig.add_trace(go.Scatter(
            x=df_mv["umap_x"], y=df_mv["umap_y"],
            mode="markers",
            name="Valor de Mercado (escala)",
            showlegend=True,
            marker=dict(
                color=mv_vals,
                colorscale="Blues",
                size=7, opacity=0.8,
                colorbar=dict(title="Valor (€)", thickness=12, x=1.02),
                line=dict(width=0.5, color="white"),
            ),
            text=[
                f"<b>{r['player']}</b><br>"
                f"Valor: {'€{:.1f}M'.format(r['market_value_eur']/1e6) if pd.notna(r.get('market_value_eur')) else '—'}<br>"
                f"Cluster: {r['cluster_nome']}<br>"
                f"Proximity Score: {r['proximity_undervalue_score']:.3f}"
                for _, r in df_mv.iterrows()
            ],
            hovertemplate="%{text}<extra></extra>",
            visible=False,
        ))
        has_mv_trace = True
    else:
        has_mv_trace = False

    # -----------------------------------------------------------------------
    # Botões de modo de visualização
    # -----------------------------------------------------------------------

    n_cluster_traces = len(fig.data) - (2 if has_mv_trace else 1)

    def make_visible(mode):
        """Retorna lista de visibilidade de cada trace."""
        total = len(fig.data)
        if mode == "cluster":
            return [True] * n_cluster_traces + [False] * (total - n_cluster_traces)
        elif mode == "score":
            return [False] * n_cluster_traces + [True] + ([False] if has_mv_trace else [])
        elif mode == "mv":
            return [False] * n_cluster_traces + [False, True]

    buttons = [
        dict(label="Por Cluster", method="update",
             args=[{"visible": make_visible("cluster")}]),
        dict(label="Por Proximity Score", method="update",
             args=[{"visible": make_visible("score")}]),
    ]
    if has_mv_trace:
        buttons.append(dict(label="Por Valor de Mercado", method="update",
                            args=[{"visible": make_visible("mv")}]))

    # -----------------------------------------------------------------------
    # Anotação dos top 5 talentos (setas)
    # -----------------------------------------------------------------------

    annotations = []
    for i, (_, r) in enumerate(top_talentos.head(5).iterrows()):
        row_data = df[df["player_id"] == r["player_id"]]
        if row_data.empty:
            continue
        rx = row_data.iloc[0]["umap_x"]
        ry = row_data.iloc[0]["umap_y"]
        annotations.append(dict(
            x=rx, y=ry,
            xref="x", yref="y",
            text=f"  {r['player']}",
            showarrow=True,
            arrowhead=2, arrowsize=1, arrowwidth=1.5,
            arrowcolor="#333",
            ax=20, ay=-30,
            font=dict(size=9, color="#333"),
            bgcolor="rgba(255,255,255,0.7)",
            bordercolor="#aaa",
            borderwidth=1,
        ))

    # -----------------------------------------------------------------------
    # Layout
    # -----------------------------------------------------------------------

    fig.update_layout(
        title=dict(
            text=(
                "<b>UMAP — Proximidade ao Melhor Jogador do Cluster</b><br>"
                "<sup>◆ Talentos jovens destacados  •  ○ Jogador de referência do cluster  •  Hover para detalhes</sup>"
            ),
            x=0.5, xanchor="center",
            font=dict(size=16),
        ),
        updatemenus=[dict(
            type="buttons",
            direction="right",
            x=0.5, xanchor="center",
            y=1.08, yanchor="top",
            buttons=buttons,
            pad={"r": 10, "t": 5},
            showactive=True,
            bgcolor="#f0f0f0",
            bordercolor="#ccc",
        )],
        annotations=annotations,
        legend=dict(
            title="Clusters",
            itemsizing="constant",
            bordercolor="#ccc",
            borderwidth=1,
        ),
        hovermode="closest",
        plot_bgcolor="#FAFAFA",
        paper_bgcolor="white",
        xaxis=dict(title="UMAP 1", showgrid=True, gridcolor="#E0E0E0"),
        yaxis=dict(title="UMAP 2", showgrid=True, gridcolor="#E0E0E0"),
        margin=dict(l=60, r=80, t=100, b=60),
        width=1100, height=720,
    )

    out_path = PLOTS_DIR / "umap_proximity.html"
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    print(f"  Salvo: {out_path}")

    return out_path


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    print("=" * 60)
    print("  SCORE PROXIMITY — Distância ao Melhor do Cluster (UMAP)")
    print("=" * 60)

    # 1. Dados
    df = carregar_dados()

    # 2. Preprocessamento
    X_scaled = preprocessar(df)

    # 3. UMAP
    coords = computar_umap(X_scaled)
    df["umap_x"] = coords[:, 0]
    df["umap_y"] = coords[:, 1]

    # 4. Referência + distâncias
    df = calcular_proximidade(df)

    # 5. Valor de mercado
    df, has_mv = integrar_market_value(df)

    # 6. Score final
    df = calcular_score(df, has_mv)

    # 7. Salvar CSVs
    top = salvar_resultados(df)

    # 8. HTML interativo
    out_html = gerar_html(df, top)

    print("\n" + "=" * 60)
    print("  CONCLUÍDO")
    print("=" * 60)
    print(f"  HTML interativo: {out_html}")
    print(f"  CSV completo:    outputs/players_proximity_scores.csv")
    print(f"  CSV talentos:    outputs/proximity_top_talents.csv")


if __name__ == "__main__":
    main()
