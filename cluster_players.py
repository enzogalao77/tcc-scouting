"""
cluster_players.py  (v4.0 — pipeline de 3 camadas)
---------------------------------------------------
Camada 1 — PositionNormalizer
  Z-score por posicao: remove vies de liga, posse e sistema tatico.

Camada 2 — ClusteringEngine
  K-Means sobre PCA dos z-scores ponderados.
  K otimizado via Silhouette dentro de uma janela em torno do K_VALUES fixo.

Camada 3 — TalentDetector
  Dentro de cada cluster, calcula a media intra-cluster de cada feature-chave.
  talent_score = media dos z-scores intra-cluster nas KEY_FEATURES do arquetipo.
  Jogadores com talent_score > +1.0 sao destaques claros; > +1.5 sao talentos raros.

Modulos: atk (A1-A6) | mid (B1-B6) | def (C1-C6) | gk

Uso:
    python cluster_players.py

Saidas:
    outputs/players_clusters.csv          — cluster_nome + talent_score por jogador
    outputs/cluster_stats_<modulo>.csv
    outputs/plots/elbow_<modulo>.png
    outputs/plots/silhouette_<modulo>.png
    outputs/plots/pca_<modulo>.png
    outputs/cluster_stats_outfield.csv    — combinado ATK+MID+DEF
"""

import os, sys, io, warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONSTANTES
# ---------------------------------------------------------------------------

CAMINHO_INPUT  = "data/processed/laliga_player_advanced_metrics.csv"
CAMINHO_OUTPUT = "outputs/players_clusters.csv"
MIN_MINUTOS    = 300
RANDOM_STATE   = 42

K_VALUES = {'atk': 6, 'mid': 6, 'def': 6, 'gk': 3}
# K_WINDOW = 0: usa k_fixo sem busca por silhouette.
# Os arquétipos são uma decisão tática — não derivada dos dados.
K_WINDOW = 0

# Features invertidas por modulo: alto valor = ruim -> z-score e negado
INVERTED_FEATURES = {
    'atk': set(),
    'mid': set(),
    'def': {'xg_overperformance'},   # proxy de erros — menor e melhor
    'gk':  {'gk_goals_conceded_per90'},
}

# ---------------------------------------------------------------------------
# MAPEAMENTO DE POSICOES -> MODULO
# ---------------------------------------------------------------------------

POSICOES_ATK = {
    "forward", "attacker", "striker", "winger", "attacking_winger",
    "forward_winger", "second_striker", "center_forward", "left_winger",
    "right_winger", "left_forward", "right_forward",
    "attacking_mid",
}
POSICOES_MID = {
    "midfielder", "central_midfielder", "attacking_midfielder",
    "defensive_midfielder", "box_to_box", "playmaker", "left_midfielder",
    "right_midfielder", "holding_midfielder", "deep_lying_playmaker",
}
POSICOES_DEF = {
    "defender", "center_back", "full_back", "wing_back", "sweeper",
    "left_back", "right_back", "left_wing_back", "right_wing_back",
    "central_defender",
}
POSICOES_GK = {"goalkeeper", "gk", "porteiro"}

# ---------------------------------------------------------------------------
# FEATURES E PESOS POR MODULO
# (nomes reais das colunas do CSV)
# ---------------------------------------------------------------------------

FEATURES = {
    'atk': [
        'xg_per90', 'xg_overperformance', 'shots_per90', 'shots_on_target_pct',
        'goal_conversion_rate', 'assists_per90', 'key_passes_per90',
        'through_balls_per90', 'dribbles_per90', 'dribble_success_pct',
        'crosses_per90', 'xt_per90', 'carries_per90',
        'pressures_per90', 'progressive_actions_per90',
    ],
    'mid': [
        'xt_per90', 'progressive_actions_per90', 'carries_per90',
        'assists_per90', 'key_passes_per90', 'through_balls_per90',
        'passes_per90', 'pass_completion_pct',
        'pressures_per90', 'defensive_actions_per90', 'interceptions_per90',
    ],
    'def': [
        'duels_won_pct', 'interceptions_per90', 'clearances_per90',
        'defensive_actions_per90', 'progressive_actions_per90', 'carries_per90',
        'passes_per90', 'pass_avg_length', 'pass_completion_pct',
        'xt_per90', 'crosses_per90', 'xg_overperformance',
    ],
    'gk': [
        'gk_save_pct', 'gk_goals_conceded_per90', 'gk_shots_faced_per90',
        'passes_per90', 'pass_completion_pct',
    ],
}

WEIGHTS = {
    'atk': {
        'xg_per90': 2.0, 'xg_overperformance': 1.3, 'shots_per90': 1.4,
        'shots_on_target_pct': 1.2, 'goal_conversion_rate': 1.5,
        'assists_per90': 2.2, 'key_passes_per90': 1.8,
        'through_balls_per90': 1.6, 'dribbles_per90': 1.8,
        'dribble_success_pct': 1.5, 'crosses_per90': 1.6,
        'xt_per90': 2.0, 'carries_per90': 1.5,
        'pressures_per90': 1.2, 'progressive_actions_per90': 1.5,
    },
    'mid': {
        'xt_per90': 2.2, 'progressive_actions_per90': 2.0, 'carries_per90': 1.8,
        'assists_per90': 1.8, 'key_passes_per90': 1.8,
        'through_balls_per90': 1.8, 'passes_per90': 1.3,
        'pass_completion_pct': 1.2, 'pressures_per90': 2.0,
        'defensive_actions_per90': 1.5, 'interceptions_per90': 1.3,
    },
    'def': {
        'duels_won_pct': 1.8, 'interceptions_per90': 2.0,
        'clearances_per90': 1.3, 'defensive_actions_per90': 2.3,
        'progressive_actions_per90': 2.2, 'carries_per90': 2.0,
        'passes_per90': 1.2, 'pass_avg_length': 1.6,
        'pass_completion_pct': 1.3, 'xt_per90': 2.5,
        'crosses_per90': 1.5, 'xg_overperformance': 2.0,
    },
    'gk': {
        'gk_save_pct': 2.0, 'gk_goals_conceded_per90': 1.8,
        'gk_shots_faced_per90': 1.5, 'passes_per90': 1.5,
        'pass_completion_pct': 1.2,
    },
}

# ---------------------------------------------------------------------------
# PERFIS PARA NOMEACAO AUTOMATICA DOS CLUSTERS
# features_chave: alto z -> contribuicao positiva
# features_negativas: baixo z -> contribuicao positiva (subtrai)
# ---------------------------------------------------------------------------

PERFIS = {
    'atk': {
        'A1_Finalizador_Puro':  {
            'features_chave': ['xg_per90', 'shots_per90', 'goal_conversion_rate', 'shots_on_target_pct'],
            'features_negativas': ['assists_per90', 'pressures_per90'],
        },
        'A2_9_Associativo': {
            'features_chave': ['assists_per90', 'key_passes_per90', 'pressures_per90', 'through_balls_per90'],
            'features_negativas': [],
        },
        'A3_Ala_Finalizadora': {
            'features_chave': ['xt_per90', 'xg_per90', 'dribbles_per90', 'carries_per90'],
            'features_negativas': ['crosses_per90'],
        },
        'A4_Ala_Profundidade': {
            'features_chave': ['crosses_per90', 'dribbles_per90', 'progressive_actions_per90'],
            'features_negativas': ['xg_per90', 'goal_conversion_rate'],
        },
        'A5_Atacante_Transicao': {
            'features_chave': ['pressures_per90', 'xt_per90', 'carries_per90'],
            'features_negativas': [],
        },
        'A6_10_Classico': {
            'features_chave': ['assists_per90', 'key_passes_per90', 'through_balls_per90'],
            'features_negativas': ['xg_per90', 'shots_per90'],
        },
    },
    'mid': {
        'B1_Meia_Ruptura':   {'features_chave': ['carries_per90', 'xt_per90', 'progressive_actions_per90', 'pressures_per90'], 'features_negativas': []},
        'B2_Organizador_Classico': {'features_chave': ['progressive_actions_per90', 'xt_per90', 'passes_per90'], 'features_negativas': ['pressures_per90', 'defensive_actions_per90']},
        'B3_Box_to_Box':     {'features_chave': ['pressures_per90', 'defensive_actions_per90', 'interceptions_per90'], 'features_negativas': []},
        'B4_Meia_Shadow':    {'features_chave': ['assists_per90', 'key_passes_per90', 'through_balls_per90', 'xt_per90'], 'features_negativas': []},
        'B5_Volante_Ancora': {'features_chave': ['defensive_actions_per90', 'interceptions_per90', 'pressures_per90', 'pass_completion_pct'], 'features_negativas': ['xt_per90', 'assists_per90']},
        'B6_Pivo_Tecnico':   {'features_chave': ['pass_completion_pct', 'passes_per90', 'progressive_actions_per90'], 'features_negativas': []},
    },
    'def': {
        'C1_Zagueiro_Saida':      {'features_chave': ['progressive_actions_per90', 'pass_avg_length', 'passes_per90', 'pass_completion_pct'], 'features_negativas': ['xg_overperformance']},
        'C2_Zagueiro_Marcacao':   {'features_chave': ['duels_won_pct', 'interceptions_per90', 'defensive_actions_per90', 'clearances_per90'], 'features_negativas': ['xt_per90', 'carries_per90']},
        'C3_Libero_Moderno':      {'features_chave': ['carries_per90', 'pass_avg_length', 'xt_per90', 'progressive_actions_per90'], 'features_negativas': []},
        'C4_Lateral_Ofensivo':    {'features_chave': ['xt_per90', 'crosses_per90', 'carries_per90', 'progressive_actions_per90'], 'features_negativas': []},
        'C5_Lateral_Defensivo':   {'features_chave': ['duels_won_pct', 'defensive_actions_per90', 'interceptions_per90'], 'features_negativas': ['xt_per90', 'crosses_per90']},
        'C6_Zagueiro_Cobertura':  {'features_chave': ['interceptions_per90', 'clearances_per90', 'defensive_actions_per90'], 'features_negativas': ['xg_overperformance']},
    },
    'gk': {
        'GK_Defensor':         {'features_chave': ['gk_save_pct', 'gk_shots_faced_per90'], 'features_negativas': []},
        'GK_Jogador':          {'features_chave': ['passes_per90', 'pass_completion_pct'], 'features_negativas': []},
        'GK_Baixa_Atividade':  {'features_chave': [], 'features_negativas': []},
    },
}

# ---------------------------------------------------------------------------
# CAMADA 3 — features-chave por cluster para o TalentDetector
# Subset das features que definem o VALOR do arquetipo.
# Nomes reais das colunas do CSV.
# ---------------------------------------------------------------------------

KEY_FEATURES_BY_CLUSTER = {
    'A1_Finalizador_Puro':     ['xg_per90', 'shots_per90', 'goal_conversion_rate'],
    'A2_9_Associativo':        ['assists_per90', 'key_passes_per90', 'pressures_per90'],
    'A3_Ala_Finalizadora':     ['xt_per90', 'dribbles_per90', 'xg_per90'],
    'A4_Ala_Profundidade':     ['crosses_per90', 'dribbles_per90', 'carries_per90'],
    'A5_Atacante_Transicao':   ['pressures_per90', 'xt_per90', 'carries_per90'],
    'A6_10_Classico':          ['assists_per90', 'key_passes_per90', 'through_balls_per90'],
    'B1_Meia_Ruptura':         ['carries_per90', 'xt_per90', 'progressive_actions_per90'],
    'B2_Organizador_Classico': ['progressive_actions_per90', 'passes_per90', 'xt_per90'],
    'B3_Box_to_Box':           ['pressures_per90', 'defensive_actions_per90', 'interceptions_per90'],
    'B4_Meia_Shadow':          ['assists_per90', 'key_passes_per90', 'through_balls_per90'],
    'B5_Volante_Ancora':       ['defensive_actions_per90', 'interceptions_per90', 'pass_completion_pct'],
    'B6_Pivo_Tecnico':         ['pass_completion_pct', 'passes_per90', 'progressive_actions_per90'],
    'C1_Zagueiro_Saida':       ['progressive_actions_per90', 'pass_avg_length', 'pass_completion_pct'],
    'C2_Zagueiro_Marcacao':    ['duels_won_pct', 'interceptions_per90', 'clearances_per90'],
    'C3_Libero_Moderno':       ['carries_per90', 'xt_per90', 'pass_avg_length'],
    'C4_Lateral_Ofensivo':     ['xt_per90', 'crosses_per90', 'carries_per90'],
    'C5_Lateral_Defensivo':    ['duels_won_pct', 'defensive_actions_per90', 'interceptions_per90'],
    'C6_Zagueiro_Cobertura':   ['interceptions_per90', 'clearances_per90', 'defensive_actions_per90'],
    'GK_Defensor':             ['gk_save_pct', 'gk_shots_faced_per90'],
    'GK_Jogador':              ['passes_per90', 'pass_completion_pct'],
    'GK_Baixa_Atividade':      ['gk_save_pct', 'passes_per90', 'pass_completion_pct'],
}

PALETA_CORES = [
    "#E63946", "#2196F3", "#4CAF50", "#FF9800",
    "#9C27B0", "#00BCD4", "#FF5722", "#607D8B",
]


# ===========================================================================
# CAMADA 1 — PositionNormalizer
# ===========================================================================

class PositionNormalizer:
    """
    Converte features raw em z-scores relativos a posicao.
    Remove vies de posse, liga e sistema tatico.
    Salva mu e sigma no fit() para reusar em novos jogadores.
    """

    def __init__(self, features: list, inverted: set = None):
        self.features  = features
        self.inverted  = inverted or set()
        self.stats_    = {}  # {feat: {pos: (mean, std)}}

    def fit(self, df: pd.DataFrame, position_col: str = 'position_category') -> 'PositionNormalizer':
        for feat in self.features:
            self.stats_[feat] = {}
            for pos, grp in df.groupby(position_col):
                mu  = grp[feat].mean()
                sig = max(grp[feat].std(), 1e-6)
                self.stats_[feat][pos] = (mu, sig)
        return self

    def transform(self, df: pd.DataFrame, position_col: str = 'position_category') -> pd.DataFrame:
        out = df.copy()
        for feat in self.features:
            if feat not in self.stats_:
                continue
            mu  = df[position_col].map({p: v[0] for p, v in self.stats_[feat].items()})
            sig = df[position_col].map({p: v[1] for p, v in self.stats_[feat].items()})
            z = (df[feat] - mu) / sig
            if feat in self.inverted:
                z = -z
            out[feat] = z.fillna(0.0)
        return out

    def fit_transform(self, df: pd.DataFrame, position_col: str = 'position_category') -> pd.DataFrame:
        return self.fit(df, position_col).transform(df, position_col)


# ===========================================================================
# CAMADA 2 — ClusteringEngine
# ===========================================================================

class ClusteringEngine:
    """
    Recebe features ja normalizadas pela Camada 1 (z-scores ponderados).
    Produz: labels_, centroides por cluster, reducao PCA 2D.
    """

    def __init__(self, k_fixo: int, k_window: int = K_WINDOW):
        self.k_fixo   = k_fixo
        self.k_window = k_window
        self.pca_     = None
        self.kmeans_  = None
        self.labels_  = None
        self.X_pca_   = None

    def fit(self, X_weighted: np.ndarray) -> 'ClusteringEngine':
        n_comp = min(10, X_weighted.shape[1], X_weighted.shape[0] - 1)
        self.pca_ = PCA(n_components=n_comp, random_state=RANDOM_STATE)
        X_pca = self.pca_.fit_transform(X_weighted)
        self.X_pca_ = X_pca

        k_min = max(2, self.k_fixo - self.k_window)
        k_max = min(self.k_fixo + self.k_window + 1, X_weighted.shape[0] // 2)

        best_k, best_score = self.k_fixo, -1.0
        for k in range(k_min, k_max):
            km    = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE)
            labs  = km.fit_predict(X_pca)
            score = silhouette_score(X_pca, labs) if len(set(labs)) > 1 else 0.0
            if score > best_score:
                best_score, best_k = score, k

        self.kmeans_ = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE)
        self.kmeans_.fit(X_pca)
        self.labels_    = self.kmeans_.labels_
        self.best_k_    = best_k
        self.sil_score_ = best_score
        return self

    def predict(self, X_weighted: np.ndarray) -> np.ndarray:
        X_pca = self.pca_.transform(X_weighted)
        return self.kmeans_.predict(X_pca)

    def centroids(self, X_weighted: np.ndarray, feature_names: list) -> pd.DataFrame:
        """Centroide de cada cluster no espaco z-score ponderado original."""
        df_tmp = pd.DataFrame(X_weighted, columns=feature_names)
        df_tmp['cluster'] = self.labels_
        return df_tmp.groupby('cluster').mean()


# ===========================================================================
# CAMADA 3 — TalentDetector
# ===========================================================================

class TalentDetector:
    """
    Dentro de cada cluster, calcula media intra-cluster das KEY_FEATURES.
    talent_score = media dos z-scores intra-cluster do jogador nessas features.

    Interpretacao:
      > +1.5  talento raro      (top ~7% do arquetipo)
      +1.0..+1.5  destaque claro   (top ~16%)
      +0.5..+1.0  acima da media   (top ~31%)
      -0.5..+0.5  jogador medio
      < -0.5  abaixo da media
    """

    def __init__(self, nomes_clusters: dict):
        """nomes_clusters: {cluster_id: 'nome_do_arquetipo'}"""
        self.nomes_clusters = nomes_clusters
        self.intra_stats_   = {}

    def fit(self, df_z: pd.DataFrame, labels: np.ndarray) -> 'TalentDetector':
        """df_z: DataFrame com features ja normalizadas pela Camada 1."""
        df = df_z.copy()
        df['_cluster'] = labels
        global_std = df_z.std()
        for c_idx, c_nome in self.nomes_clusters.items():
            grp = df[df['_cluster'] == c_idx].drop(columns='_cluster')
            # Floor = 10% do std global: evita scores idênticos em clusters homogêneos
            std_floor = global_std * 0.1
            intra_std = grp.std().combine(std_floor, max)
            self.intra_stats_[c_idx] = {
                'nome': c_nome,
                'mean': grp.mean(),
                'std':  intra_std,
                'n':    len(grp),
            }
        return self

    def score(self, df_z: pd.DataFrame, labels: np.ndarray) -> pd.Series:
        """
        Retorna Series com talent_score de cada jogador.
        talent_score = media dos intra_z nas KEY_FEATURES do cluster.
        """
        scores = []
        for idx, (_, row) in enumerate(df_z.iterrows()):
            c_idx  = int(labels[idx])
            c_nome = self.nomes_clusters.get(c_idx, '')
            stats  = self.intra_stats_.get(c_idx, {})
            if not stats:
                scores.append(0.0)
                continue

            key_feats = KEY_FEATURES_BY_CLUSTER.get(c_nome, list(df_z.columns))
            key_feats = [f for f in key_feats if f in df_z.columns]

            if not key_feats:
                scores.append(0.0)
                continue

            intra_z_vals = [
                (row[f] - stats['mean'][f]) / stats['std'][f]
                for f in key_feats
            ]
            scores.append(float(np.mean(intra_z_vals)))

        return pd.Series(scores, index=df_z.index)

    def summary(self, df_z: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
        """Resumo por cluster: n, talent_score medio, % destaques, % talentos raros."""
        ts = self.score(df_z, labels)
        rows = []
        for c_idx, stats in self.intra_stats_.items():
            mask = labels == c_idx
            ts_c = ts[mask]
            rows.append({
                'cluster':           c_idx,
                'cluster_nome':      stats['nome'],
                'n':                 stats['n'],
                'ts_medio':          round(ts_c.mean(), 3),
                'pct_acima_media':   round((ts_c > 0).mean(), 2),
                'pct_destaque':      round((ts_c > 1.0).mean(), 2),
                'pct_talento_raro':  round((ts_c > 1.5).mean(), 2),
            })
        return pd.DataFrame(rows).set_index('cluster')


# ===========================================================================
# FUNCOES UTILITARIAS
# ===========================================================================

def carregar_dados(caminho: str) -> pd.DataFrame:
    print(f"\n{'='*60}\nETAPA 1 — CARREGANDO DADOS\n{'='*60}")
    if not os.path.exists(caminho):
        raise FileNotFoundError(f"Arquivo nao encontrado: {caminho}")
    df = pd.read_csv(caminho)
    print(f"  Shape   : {df.shape[0]} x {df.shape[1]}")
    if 'position_category' in df.columns:
        print(f"  Posicoes: {sorted(df['position_category'].dropna().unique().tolist())}")
    return df


def preparar_dados(df: pd.DataFrame) -> pd.DataFrame:
    print(f"\n{'='*60}\nETAPA 2 — PREPARANDO DADOS\n{'='*60}")
    n0 = len(df)
    df = df[df["total_minutes_played"] >= MIN_MINUTOS].copy()
    print(f"  Descartados (< {MIN_MINUTOS} min) : {n0 - len(df)}")
    df = df.sort_values("total_minutes_played", ascending=False)
    df = df.drop_duplicates(subset="player_id", keep="first")
    print(f"  Jogadores apos filtro            : {len(df)}")

    todas = list({f for feats in FEATURES.values() for f in feats})
    n_clip = 0
    for col in [c for c in todas if c in df.columns]:
        p99 = df[col].quantile(0.99)
        over = (df[col] > p99).sum()
        if over > 0:
            df[col] = df[col].clip(upper=p99)
            n_clip += over
    print(f"  Celulas clipadas no p99          : {n_clip}")
    return df.reset_index(drop=True)


def separar_modulos(df: pd.DataFrame) -> dict:
    print(f"\n{'='*60}\nETAPA 3 — SEPARANDO MODULOS\n{'='*60}")
    buckets = {m: [] for m in ['atk', 'mid', 'def', 'gk']}
    for _, row in df.iterrows():
        pos = str(row.get('position_category', '')).lower().strip()
        if pos in POSICOES_GK:
            buckets['gk'].append(row)
        elif pos in POSICOES_ATK:
            buckets['atk'].append(row)
        elif pos in POSICOES_MID:
            buckets['mid'].append(row)
        elif pos in POSICOES_DEF:
            buckets['def'].append(row)
        else:
            if any(s in pos for s in ['goal', 'gk']):
                buckets['gk'].append(row)
            elif any(s in pos for s in ['forward', 'attack', 'wing', 'strik']):
                buckets['atk'].append(row)
            elif any(s in pos for s in ['mid', 'play']):
                buckets['mid'].append(row)
            else:
                buckets['def'].append(row)

    modulos = {}
    for nome, rows in buckets.items():
        modulos[nome] = pd.DataFrame(rows).reset_index(drop=True) if rows else pd.DataFrame()
        print(f"  {nome.upper():<4} : {len(modulos[nome])} jogadores")
    return modulos


def tratar_nulos(df: pd.DataFrame, features: list) -> pd.DataFrame:
    df = df.copy()
    for col in features:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    return df


def nomear_clusters(df_stats: pd.DataFrame, perfis: dict) -> dict:
    """Atribui nomes semanticos por z-score dos centroides."""
    cols = [c for c in df_stats.columns if c not in ['cluster_id', 'cluster_nome']]
    media = df_stats[cols].mean()
    std   = df_stats[cols].std().replace(0, 1)
    z     = (df_stats[cols] - media) / std

    cids    = df_stats['cluster_id'].tolist()
    nomes_p = list(perfis.keys())
    scores  = np.zeros((len(cids), len(nomes_p)))

    for j, nome in enumerate(nomes_p):
        fp  = [f for f in perfis[nome].get('features_chave', []) if f in z.columns]
        fn  = [f for f in perfis[nome].get('features_negativas', []) if f in z.columns]
        for i in range(len(cids)):
            s  = z.iloc[i][fp].sum() if fp else 0.0
            s -= z.iloc[i][fn].sum() if fn else 0.0
            scores[i, j] = s

    nomes_clusters, atribuidos = {}, set()
    for _ in range(len(cids)):
        best_s, best_ci, best_pi = -np.inf, -1, -1
        for i, cid in enumerate(cids):
            if cid in nomes_clusters:
                continue
            for j, np_ in enumerate(nomes_p):
                if np_ in atribuidos:
                    continue
                if scores[i, j] > best_s:
                    best_s, best_ci, best_pi = scores[i, j], i, j
        if best_ci == -1:
            break
        cid  = cids[best_ci]
        nome = nomes_p[best_pi]
        nomes_clusters[cid] = nome
        atribuidos.add(nome)
        print(f"  Cluster {cid} -> {nome}  (z={best_s:.2f})")

    for cid in cids:
        if cid not in nomes_clusters:
            nomes_clusters[cid] = f"Misto_{cid}"
            print(f"  Cluster {cid} -> Misto_{cid}")
    return nomes_clusters


def avaliar_k(X_pca: np.ndarray, k_fixo: int, titulo: str, mod: str) -> None:
    """Gera graficos de cotovelo e silhouette."""
    os.makedirs("outputs/plots", exist_ok=True)

    k_range = range(1, min(11, len(X_pca)))
    wcss = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(X_pca)
        wcss.append(km.inertia_)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(k_range), wcss, marker="o", lw=2, color="#2196F3", ms=7)
    ax.fill_between(list(k_range), wcss, alpha=0.1, color="#2196F3")
    ax.set_title(f"Cotovelo — {titulo}", fontsize=13, fontweight="bold")
    ax.set_xlabel("k"); ax.set_ylabel("WCSS"); ax.grid(True, ls="--", alpha=0.5)
    ax.set_xticks(list(k_range))
    plt.tight_layout(); plt.savefig(f"outputs/plots/elbow_{mod}.png", dpi=150); plt.close()

    k_sil = range(2, min(11, len(X_pca)))
    sil_scores = {}
    for k in k_sil:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        sil_scores[k] = silhouette_score(X_pca, km.fit_predict(X_pca))
    melhor = max(sil_scores, key=sil_scores.get)
    ks   = list(sil_scores.keys())
    vals = list(sil_scores.values())
    cors = ["#E63946" if k == melhor else "#90CAF9" for k in ks]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(ks, vals, color=cors, edgecolor="white")
    ax.set_title(f"Silhouette — {titulo}", fontsize=13, fontweight="bold")
    ax.set_xlabel("k"); ax.set_ylabel("Silhouette medio"); ax.set_xticks(ks)
    ax.set_ylim(0, max(vals) * 1.25)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.005,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    plt.tight_layout(); plt.savefig(f"outputs/plots/silhouette_{mod}.png", dpi=150); plt.close()
    print(f"  Graficos salvos: elbow_{mod}.png  silhouette_{mod}.png")
    print(f"  Silhouette melhor k={melhor} ({sil_scores[melhor]:.4f})  |  k fixo={k_fixo}")
    if melhor != k_fixo:
        print(f"  [INFO] Para usar k sugerido, altere K_VALUES['{mod}']={melhor}")


def visualizar_pca(X_z: np.ndarray, labels: np.ndarray, nomes: dict,
                   titulo: str, mod: str) -> None:
    pca2 = PCA(n_components=2, random_state=RANDOM_STATE)
    X_2d = pca2.fit_transform(X_z)
    v1, v2 = pca2.explained_variance_ratio_ * 100
    print(f"  PCA 2D: PC1={v1:.1f}%  PC2={v2:.1f}%  Total={v1+v2:.1f}%")
    fig, ax = plt.subplots(figsize=(10, 7))
    for i, cid in enumerate(sorted(nomes.keys())):
        mask = labels == cid
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=PALETA_CORES[i % len(PALETA_CORES)],
                   label=f"{nomes[cid]} (n={mask.sum()})",
                   alpha=0.75, edgecolors="white", lw=0.4, s=60, zorder=3)
    ax.set_xlabel(f"PC1 ({v1:.1f}%)"); ax.set_ylabel(f"PC2 ({v2:.1f}%)")
    ax.set_title(f"Clusters — {titulo} (PCA 2D)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.grid(True, ls="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"outputs/plots/pca_{mod}.png", dpi=150); plt.close()
    print(f"  PCA salvo: pca_{mod}.png")


# ===========================================================================
# PIPELINE POR MODULO  (3 camadas em sequencia)
# ===========================================================================

def run_module(mod: str, df_mod: pd.DataFrame) -> tuple:
    """
    Executa o pipeline completo de 3 camadas para um modulo.
    Retorna (df_resultado, stats_df).
    """
    TITULO = {'atk': 'Atacantes', 'mid': 'Meias', 'def': 'Defensivos', 'gk': 'Goleiros'}
    titulo  = TITULO[mod]
    k_fixo  = K_VALUES[mod]
    feats   = [f for f in FEATURES[mod] if f in df_mod.columns]
    pesos   = {f: WEIGHTS[mod].get(f, 1.0) for f in feats}
    perfis  = PERFIS[mod]
    inv     = INVERTED_FEATURES[mod]

    print(f"\n{'#'*60}\n  MODULO {mod.upper()} — {titulo.upper()}\n{'#'*60}")
    if len(df_mod) < k_fixo + 1:
        print(f"  [AVISO] Apenas {len(df_mod)} jogadores — pulando.")
        return df_mod, pd.DataFrame()

    print(f"\n  Features ({len(feats)}): {feats}")

    # ---------- Camada 0: pre-processamento ----------
    df_mod = tratar_nulos(df_mod, feats)

    # ---------- Camada 1: PositionNormalizer ----------
    print("\n--- Camada 1: Normalizacao por posicao ---")
    normalizer = PositionNormalizer(feats, inverted=inv)
    df_z = normalizer.fit_transform(df_mod, position_col='position_category')

    # Verifica que z-scores estao centrados por posicao
    for pos, grp in df_z.groupby('position_category'):
        mean_max = grp[feats].mean().abs().max()
        print(f"  pos={pos:<15}  max(|mean_z|)={mean_max:.4f}  (alvo < 0.05)")

    # ---------- Aplica pesos ----------
    w_vec = np.array([pesos.get(f, 1.0) for f in feats])
    X_w   = df_z[feats].values * w_vec

    # ---------- Camada 2: ClusteringEngine ----------
    print(f"\n--- Camada 2: Clustering (k_fixo={k_fixo}, janela+-{K_WINDOW}) ---")
    engine = ClusteringEngine(k_fixo=k_fixo)
    engine.fit(X_w)
    labels = engine.labels_
    k_usado = engine.best_k_

    print(f"  k usado: {k_usado}  |  silhouette: {engine.sil_score_:.4f}", end="")
    if engine.sil_score_ < 0.35:
        print("  <- [AVISO] clusters sobrepostos")
    elif engine.sil_score_ > 0.65:
        print("  <- [AVISO] separacao suspeita")
    else:
        print("  <- OK")

    for cid, n in pd.Series(labels).value_counts().sort_index().items():
        print(f"  Cluster {cid}: {n} jogadores")

    # Avalia graficos (elbow + silhouette)
    avaliar_k(engine.X_pca_, k_fixo, titulo, mod)

    # Centroides para nomeacao
    cent_df = engine.centroids(X_w, feats)
    cent_df.index.name = 'cluster_id'
    cent_df = cent_df.reset_index()
    cent_df['cluster_nome'] = 'temp'
    nomes_prov = {i: f"Cluster_{i}" for i in range(k_usado)}

    # Nomeacao automatica por z-score dos centroides
    stats_temp = pd.DataFrame({
        'cluster_id': cent_df['cluster_id'],
        'cluster_nome': [nomes_prov[i] for i in cent_df['cluster_id']],
        **{f: cent_df[f] for f in feats if f in cent_df.columns}
    })
    print("\n--- Nomeando clusters ---")
    nomes = nomear_clusters(stats_temp, perfis)

    # ---------- Camada 3: TalentDetector ----------
    print("\n--- Camada 3: TalentDetector ---")
    detector = TalentDetector(nomes_clusters=nomes)
    detector.fit(df_z[feats], labels)
    talent_scores = detector.score(df_z[feats], labels)

    # Resumo do talent_score por cluster
    summ = detector.summary(df_z[feats], labels)
    print("\n  Cluster                         n   ts_medio  acima%  destaque%  raro%")
    print("  " + "-" * 70)
    for cidx, row in summ.iterrows():
        print(f"  {row['cluster_nome']:<32} {row['n']:>3}  {row['ts_medio']:>8.3f}  "
              f"{row['pct_acima_media']:>6.0%}  {row['pct_destaque']:>9.0%}  {row['pct_talento_raro']:>5.0%}")

    # Monta stats para CSV
    df_feats_orig = df_mod[feats].copy()
    df_feats_orig['cluster_id']   = labels
    df_feats_orig['cluster_nome'] = [nomes.get(l, f"Cluster_{l}") for l in labels]
    stats = df_feats_orig.groupby(['cluster_id', 'cluster_nome'])[feats].mean().round(4).reset_index()

    # Visualizacao
    visualizar_pca(X_w, labels, nomes, titulo, mod)

    # Monta DataFrame de resultado
    df_res = df_mod.copy()
    df_res['cluster_id']   = labels
    df_res['cluster_nome'] = [nomes.get(l, f"Cluster_{l}") for l in labels]
    df_res['modulo']       = mod
    df_res['talent_score'] = talent_scores.values

    # Classifica talent_score
    def classificar(ts):
        if ts > 1.5:  return 'talento_raro'
        if ts > 1.0:  return 'destaque_claro'
        if ts > 0.5:  return 'acima_media'
        if ts > -0.5: return 'medio'
        return 'abaixo_media'

    df_res['talent_tier'] = df_res['talent_score'].apply(classificar)

    print(f"\n  Distribuicao de talent_tier:")
    for tier, n in df_res['talent_tier'].value_counts().items():
        print(f"    {tier:<18} {n:>3} jogadores  ({100*n/len(df_res):.1f}%)")

    return df_res, stats


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    print("\n" + "="*60)
    print("  PIPELINE DE CLUSTERING TATICO — LA LIGA  (v4.0)")
    print("  Camadas: PositionNormalizer | ClusteringEngine | TalentDetector")
    print("="*60)

    os.makedirs("outputs/plots", exist_ok=True)

    df = carregar_dados(CAMINHO_INPUT)
    df = preparar_dados(df)
    modulos = separar_modulos(df)

    resultados    = {}
    stats_modulos = {}
    for mod in ['atk', 'mid', 'def', 'gk']:
        if mod not in modulos or modulos[mod].empty:
            print(f"\n[AVISO] Modulo {mod.upper()} vazio — pulando.")
            continue
        df_res, stats = run_module(mod, modulos[mod])
        resultados[mod]    = df_res
        stats_modulos[mod] = stats

    # Salvar
    print(f"\n{'='*60}\nETAPA FINAL — SALVANDO RESULTADOS\n{'='*60}")
    frames = [r for r in resultados.values() if not r.empty]
    if frames:
        df_final = pd.concat(frames, ignore_index=True)
        sort_cols = [c for c in ['cluster_nome', 'talent_score', 'player'] if c in df_final.columns]
        df_final = df_final.sort_values(sort_cols, ascending=[True, False, True]).reset_index(drop=True)
        df_final.to_csv(CAMINHO_OUTPUT, index=False)
        print(f"\n  {CAMINHO_OUTPUT}  ({len(df_final)} jogadores)")

        if 'talent_tier' in df_final.columns:
            print("\n  Talent tiers (todos os modulos):")
            for tier, n in df_final['talent_tier'].value_counts().items():
                print(f"    {tier:<18} {n:>3} ({100*n/len(df_final):.1f}%)")

    for mod, stats in stats_modulos.items():
        if not stats.empty:
            path = f"outputs/cluster_stats_{mod}.csv"
            stats.to_csv(path, index=False)
            print(f"  {path}")

    # Stats combinadas outfield para score_proximity.py
    out_frames = [stats_modulos[m] for m in ['atk', 'mid', 'def']
                  if m in stats_modulos and not stats_modulos[m].empty]
    if out_frames:
        pd.concat(out_frames, ignore_index=True).to_csv(
            "outputs/cluster_stats_outfield.csv", index=False)
        print("  outputs/cluster_stats_outfield.csv  (combinado ATK+MID+DEF)")

    print(f"\n{'='*60}\n  PIPELINE CONCLUIDO\n{'='*60}")


if __name__ == "__main__":
    main()
