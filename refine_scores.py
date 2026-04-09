"""
refine_scores.py
----------------
Refina o sistema de pontuação de talentos subvalorizados incorporando:

  1. cluster_percentile
     Percentil do overall_score dentro do cluster comportamental do jogador.
     Compara cada jogador apenas com quem joga do mesmo jeito.

  2. versatility_bonus
     Recompensa jogadores que executam bem funções FORA do padrão esperado
     para sua posição cadastrada.

     Exemplo: Umtiti (defender) está no cluster Criador porque seu xt_per90
     e through_balls/90 são excepcionais PARA UM ZAGUEIRO. O bônus é calculado
     como o Z-score das features do cluster "inesperado" comparado aos colegas
     de mesma position_category.

     Quanto mais um jogador excede a norma da sua posição em métricas de outro
     perfil, maior o bônus de versatilidade.

  3. refined_undervalued_score
     = cluster_percentile × exposure_bonus × club_factor × (1 + versatility_bonus)

     Combina:
       - desempenho relativo ao perfil comportamental (não só à posição)
       - bônus de versatilidade para jogadores que transcendem sua posição,
         ponderado por um fator de confiança da amostra:
         confidence = min(1.0, minutos / CONFIDENCE_MINUTES)
         → jogadores com < CONFIDENCE_MINUTES min têm bônus reduzido
       - penalizações de exposição e clube já existentes

  Filtro mínimo: MIN_MINUTOS = 600 (≈ 7 jogos completos), reduzindo
  ruído de amostras muito pequenas no ranking final.

Uso:
    python refine_scores.py

Entrada:
    players_clusters.csv    (saída de cluster_players.py)
    laliga_undervalued_talents.csv (contém exposure_bonus e club_factor)

Saída:
    players_refined_scores.csv   — ranking refinado com todos os scores
    refined_top_talents.csv      — top talentos filtrados (não-elite)
"""

import math
import sys
import io
import pandas as pd
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ---------------------------------------------------------------------------
# CONFIGURAÇÕES
# ---------------------------------------------------------------------------

# Peso do bônus de versatilidade no score final
# avg_z = 1.0 → +20% no score  |  avg_z = 2.0 → +40%  |  max cap = +60%
VERSATILITY_WEIGHT = 0.20

# Z-score máximo considerado (evita inflação por outliers extremos)
VERSATILITY_Z_CAP = 3.0

# Mínimo de minutos para entrar no ranking refinado
MIN_MINUTOS = 600

# Idade máxima para o ranking de jovens talentos
MAX_AGE = 23

# Minutos de referência para o fator de confiança da amostra.
# Jogadores com menos minutos que este valor têm o versatility_bonus
# reduzido proporcionalmente: confidence = min(1.0, minutos / CONFIDENCE_MINUTES)
# Exemplo: 600 min → confidence=0.67; 900 min → confidence=1.0 (pleno)
CONFIDENCE_MINUTES = 900

# Mapeamento: position_category → cluster "canônico" esperado
# (o perfil comportamental típico de cada posição cadastrada)
CANONICAL_CLUSTER = {
    'forward':      'Finalizador',
    'attacking_mid': 'Controlador',
    'midfielder':   'Defensivo',
    'defender':     'Zagueiro',
    'goalkeeper':   'GK_Defensor',
}

# Features-chave por cluster (mesmas do cluster_players.py)
CLUSTER_FEATURES = {
    'Finalizador':  ['goals_per90', 'xg_per90', 'shots_per90', 'goal_conversion_rate'],
    'Criador':      ['key_passes_per90', 'assists_per90', 'through_balls_per90', 'xt_per90'],
    'Controlador':  ['passes_per90', 'pass_completion_pct', 'pass_avg_length'],
    'Defensivo':    ['pressures_per90', 'interceptions_per90', 'defensive_actions_per90'],
    'Zagueiro':     ['clearances_per90', 'duels_won_pct', 'defensive_actions_per90'],
}


# ---------------------------------------------------------------------------
# FUNÇÕES AUXILIARES
# ---------------------------------------------------------------------------

def percentile_rank(value: float, sorted_values: list) -> float:
    """Retorna percentil do valor na lista ordenada (0–1)."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    rank = sum(1 for v in sorted_values if v <= value)
    return rank / n


def calcular_versatility_bonus(
    row: pd.Series,
    df: pd.DataFrame,
    canonical_cluster: str,
    cluster_atual: str,
) -> tuple:
    """
    Calcula o bônus de versatilidade para um jogador cujo cluster comportamental
    difere do cluster canônico esperado para sua posição.

    Lógica:
      - Pega os colegas de mesma position_category do jogador
      - Calcula o Z-score das features do cluster ATUAL do jogador
        em relação a esses colegas (a norma da posição)
      - Z alto = jogador excede muito o padrão da posição naquelas métricas
      - bonus = min(avg_z, Z_CAP) × VERSATILITY_WEIGHT

    Args:
        row: Linha do DataFrame do jogador.
        df: DataFrame completo (para calcular médias/desvios por posição).
        canonical_cluster: Cluster esperado para a position_category.
        cluster_atual: Cluster comportamental atribuído ao jogador.

    Returns:
        (versatility_bonus, avg_z_score, detalhes_dict)
    """
    if cluster_atual not in CLUSTER_FEATURES:
        return 0.0, 0.0, {}

    pos_cat = row['position_category']
    pares = df[df['position_category'] == pos_cat]

    feats = CLUSTER_FEATURES[cluster_atual]
    feats_ok = [f for f in feats if f in df.columns]

    z_scores = {}
    for feat in feats_ok:
        mean = pares[feat].mean()
        std  = pares[feat].std()
        if std > 0:
            z = (row[feat] - mean) / std
            z_scores[feat] = round(z, 3)

    if not z_scores:
        return 0.0, 0.0, {}

    avg_z = np.mean(list(z_scores.values()))
    avg_z_capped = min(max(avg_z, 0.0), VERSATILITY_Z_CAP)  # apenas positivo, cap em Z_CAP
    # Fator de confiança: penaliza amostras pequenas
    # Jogadores com poucos minutos podem ter Z-scores extremos por sorte/azar
    confidence = min(1.0, row['total_minutes_played'] / CONFIDENCE_MINUTES)
    bonus = round(avg_z_capped * VERSATILITY_WEIGHT * confidence, 4)

    return bonus, round(avg_z, 3), z_scores


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("  REFINAMENTO DO SCORE DE TALENTOS SUBVALORIZADOS")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Carrega dados
    # ------------------------------------------------------------------
    print("\n[1] Carregando dados...")

    df_clusters = pd.read_csv('outputs/players_clusters.csv')
    df_talents  = pd.read_csv('outputs/laliga_undervalued_talents.csv')

    # Dados de idade
    df_ages = pd.read_csv('data/processed/player_birth_years.csv')
    df_ages['player_id'] = df_ages['player_id'].apply(lambda x: int(float(x)))
    df_ages = df_ages[['player_id', 'birth_year', 'age_at_last_season']].drop_duplicates('player_id')

    # Adiciona colunas de subvalorização originais
    df = df_clusters.merge(
        df_talents[['player_id', 'performance_percentile', 'exposure_bonus',
                    'club_factor', 'undervalued_score', 'is_elite_club']],
        on='player_id', how='left'
    )

    # Adiciona dados de idade
    df = df.merge(df_ages, on='player_id', how='left')

    print(f"  Jogadores carregados: {len(df)}")
    print(f"  Clusters presentes  : {sorted(df['cluster_nome'].unique())}")
    n_young = (df['age_at_last_season'] <= MAX_AGE).sum()
    print(f"  Jogadores com <= {MAX_AGE} anos: {n_young}")

    # ------------------------------------------------------------------
    # 2. Cluster percentile
    #    Percentil do overall_score DENTRO do cluster comportamental
    # ------------------------------------------------------------------
    print("\n[2] Calculando cluster_percentile...")

    cluster_sorted_scores = {}
    for cluster in df['cluster_nome'].unique():
        scores = sorted(df[df['cluster_nome'] == cluster]['overall_score'].tolist())
        cluster_sorted_scores[cluster] = scores

    df['cluster_percentile'] = df.apply(
        lambda row: percentile_rank(
            row['overall_score'],
            cluster_sorted_scores[row['cluster_nome']]
        ),
        axis=1
    ).round(4)

    print(f"  cluster_percentile calculado para {len(df)} jogadores")

    # ------------------------------------------------------------------
    # 3. Versatility bonus
    #    Recompensa jogadores cujo cluster difere do esperado para a posição
    # ------------------------------------------------------------------
    print("\n[3] Calculando versatility_bonus...")

    versatility_data = []
    n_versateis = 0

    for _, row in df.iterrows():
        pos_cat      = row.get('position_category', '')
        cluster_atual = row.get('cluster_nome', '')
        canonical    = CANONICAL_CLUSTER.get(pos_cat, '')

        # Verifica se o cluster é "inesperado" para a posição
        # Goleiros sempre têm cluster GK_*, ignorar bônus
        if not canonical or 'GK' in cluster_atual:
            versatility_data.append({
                'versatility_bonus': 0.0,
                'versatility_z': 0.0,
                'versatility_cluster': '',
                'is_versatile': False,
            })
            continue

        if cluster_atual == canonical:
            # Jogador no cluster esperado para a posição
            versatility_data.append({
                'versatility_bonus': 0.0,
                'versatility_z': 0.0,
                'versatility_cluster': '',
                'is_versatile': False,
            })
        else:
            # Jogador em cluster diferente do esperado
            bonus, avg_z, _ = calcular_versatility_bonus(
                row, df, canonical, cluster_atual
            )
            n_versateis += 1
            versatility_data.append({
                'versatility_bonus': bonus,
                'versatility_z': avg_z,
                'versatility_cluster': cluster_atual,  # o cluster "extra"
                'is_versatile': True,
            })

    df_v = pd.DataFrame(versatility_data)
    df = pd.concat([df.reset_index(drop=True), df_v.reset_index(drop=True)], axis=1)

    print(f"  Jogadores versáteis (cluster != canônico para posição): {n_versateis}")
    print(f"  Versatility bonus médio entre versáteis: "
          f"{df[df['is_versatile']]['versatility_bonus'].mean():.4f}")

    # ------------------------------------------------------------------
    # 4. Refined undervalued score
    # ------------------------------------------------------------------
    print("\n[4] Calculando refined_undervalued_score...")

    df['refined_undervalued_score'] = (
        df['cluster_percentile']
        * df['exposure_bonus']
        * df['club_factor']
        * (1 + df['versatility_bonus'])
    ).round(4)

    # ------------------------------------------------------------------
    # 5. Análise comparativa
    # ------------------------------------------------------------------
    print("\n[5] Comparando scores originais vs refinados...")

    # Casos onde o refined score mais subiu (versáteis beneficiados)
    df['score_delta'] = (df['refined_undervalued_score'] - df['undervalued_score']).round(4)

    versateis_ranking = (
        df[df['is_versatile']]
        .sort_values('score_delta', ascending=False)
    )

    print(f"\n  Top 15 jogadores mais beneficiados pelo refinamento:")
    print(f"  {'Jogador':<35} {'Posicao':<14} {'Cluster':<14} {'Orig':>6} {'Refin':>6} {'Delta':>6} {'Z':>5}")
    print("  " + "-" * 90)
    for _, row in versateis_ranking.head(15).iterrows():
        nome    = str(row['player'])[:34]
        pos     = str(row['position_category'])[:13]
        cluster = str(row['cluster_nome'])[:13]
        orig    = row['undervalued_score']
        refin   = row['refined_undervalued_score']
        delta   = row['score_delta']
        z       = row['versatility_z']
        print(f"  {nome:<35} {pos:<14} {cluster:<14} {orig:>6.4f} {refin:>6.4f} {delta:>+6.4f} {z:>5.2f}")

    # ------------------------------------------------------------------
    # 6. Ranking refinado de talentos (não-elite)
    # ------------------------------------------------------------------
    print(f"\n[6] Gerando ranking refinado de talentos...")

    perfis_linha = ['Finalizador', 'Criador', 'Controlador', 'Defensivo', 'Zagueiro']
    nao_elite = df[
        (df['is_elite_club'] == False) &
        df['cluster_nome'].isin(perfis_linha) &
        (df['total_minutes_played'] >= MIN_MINUTOS) &
        (df['age_at_last_season'] <= MAX_AGE)
    ]
    print(f"  Jogadores elegíveis (nao-elite, >={MIN_MINUTOS} min, <={MAX_AGE} anos): {len(nao_elite)}")
    nao_elite = nao_elite.sort_values('refined_undervalued_score', ascending=False)

    print(f"\n  Top 20 talentos subvalorizados (score refinado, nao-elite, <={MAX_AGE} anos):")
    print(f"  {'#':<3} {'Jogador':<35} {'Posicao':<14} {'Cluster':<14} {'min':>5} {'refin':>6} {'+bonus':>7}")
    print("  " + "-" * 90)
    for i, (_, row) in enumerate(nao_elite.head(20).iterrows(), 1):
        nome    = str(row['player'])[:34]
        pos     = str(row['position_category'])[:13]
        cluster = str(row['cluster_nome'])[:13]
        mins    = int(row['total_minutes_played'])
        refin   = row['refined_undervalued_score']
        bonus_str = f"+{row['versatility_bonus']:.3f}" if row['is_versatile'] else "  ---  "
        print(f"  {i:<3} {nome:<35} {pos:<14} {cluster:<14} {mins:>5} {refin:>6.4f} {bonus_str:>7}")

    # Breakdown por perfil
    print(f"\n  Top 5 por perfil (score refinado, nao-elite):")
    for perfil in perfis_linha:
        sub = nao_elite[nao_elite['cluster_nome'] == perfil].head(5)
        print(f"\n  -- {perfil.upper()} --")
        for _, row in sub.iterrows():
            v_str = f"[versátil z={row['versatility_z']:+.2f}]" if row['is_versatile'] else ""
            print(f"    {str(row['player'])[:40]:<41} {str(row['team'])[:22]:<23} "
                  f"score={row['refined_undervalued_score']:.4f}  {v_str}")

    # ------------------------------------------------------------------
    # 7. Salva resultados
    # ------------------------------------------------------------------
    print(f"\n[7] Salvando arquivos...")

    # Dataset completo com scores refinados
    cols_output = [
        'player_id', 'player', 'team', 'positions', 'position_category',
        'birth_year', 'age_at_last_season',
        'total_minutes_played', 'matches_played',
        'cluster_id', 'cluster_nome',
        'overall_score',
        'performance_percentile',   # original (por position_category)
        'cluster_percentile',       # novo (por cluster)
        'exposure_bonus',
        'club_factor',
        'is_elite_club',
        'is_versatile',
        'versatility_cluster',
        'versatility_z',
        'versatility_bonus',
        'undervalued_score',        # score original
        'refined_undervalued_score',# score refinado
        'score_delta',              # diferença
        # métricas-chave para referência
        'goals_per90', 'xg_per90', 'key_passes_per90', 'assists_per90',
        'through_balls_per90', 'xt_per90', 'dribbles_per90', 'carries_per90',
        'passes_per90', 'pass_completion_pct',
        'clearances_per90', 'duels_won_pct', 'defensive_actions_per90',
        'pressures_per90', 'interceptions_per90',
        'attacking_index', 'defensive_index', 'possession_index',
    ]
    cols_output = [c for c in cols_output if c in df.columns]

    df[cols_output].sort_values('refined_undervalued_score', ascending=False).to_csv(
        'outputs/players_refined_scores.csv', index=False
    )
    print(f"  players_refined_scores.csv  ({len(df)} jogadores)")

    # Top talentos não-elite
    top_cols = [c for c in cols_output if c in nao_elite.columns]
    nao_elite[top_cols].head(100).to_csv('outputs/refined_top_talents.csv', index=False)
    print(f"  refined_top_talents.csv     (top 100 não-elite)")

    # ------------------------------------------------------------------
    # 8. Resumo estatístico
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("  RESUMO DO REFINAMENTO")
    print(f"{'='*70}")
    print(f"\n  Jogadores versáteis (beneficiados): {n_versateis} "
          f"({100*n_versateis/len(df):.1f}% do total)")
    print(f"  Versatility bonus médio (versáteis): "
          f"{df[df['is_versatile']]['versatility_bonus'].mean():.4f}")
    print(f"  Versatility bonus máximo           : "
          f"{df['versatility_bonus'].max():.4f}")

    print(f"\n  Distribuição de jogadores versáteis por posição:")
    dist = df[df['is_versatile']].groupby(['position_category', 'cluster_nome']).size()
    for (pos, cluster), n in dist.sort_values(ascending=False).items():
        canonical = CANONICAL_CLUSTER.get(pos, '?')
        print(f"    {pos:<15} -> {cluster:<14}  ({n} jogadores)  [esperado: {canonical}]")

    print(f"\n  Correlação score original vs refinado: "
          f"{df['undervalued_score'].corr(df['refined_undervalued_score']):.4f}")
    print(f"  Score médio original : {df['undervalued_score'].mean():.4f}")
    print(f"  Score médio refinado : {df['refined_undervalued_score'].mean():.4f}")

    print(f"\n{'='*70}")
    print("  CONCLUIDO")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
