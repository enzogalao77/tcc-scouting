"""
refine_scores.py  (v4.0)
------------------------
Refina o ranking de talentos subvalorizados incorporando:

  1. talent_score (Camada 3 do pipeline v4.0)
     Z-score intra-cluster nas KEY_FEATURES do arquetipo.
     Substitui o cluster_percentile baseado em overall_score.

  2. versatility_bonus
     Recompensa jogadores cujo cluster comportamental difere do
     cluster canonico esperado para sua posicao cadastrada.
     bonus = min(avg_z, Z_CAP) * VERSATILITY_WEIGHT * confidence
     onde avg_z e o z-score das features do cluster atual
     em relacao aos colegas de mesma position_category.

  3. refined_undervalued_score
     = max(0, talent_score) * club_factor * (1 + versatility_bonus)

     - talent_score:       desempenho intra-cluster (Camada 3)
     - club_factor:        penaliza jogadores de elite clubs
     - versatility_bonus:  bonus para jogadores que transcendem
                           o perfil esperado de sua posicao

  Filtro minimo: MIN_MINUTOS = 600 (~7 jogos completos).

Uso:
    python refine_scores.py

Entrada:
    outputs/players_clusters.csv         (saida de cluster_players.py)
    outputs/laliga_undervalued_talents.csv (contem club_factor, is_elite_club)

Saida:
    outputs/players_refined_scores.csv   — ranking refinado completo
    outputs/refined_top_talents.csv      — top talentos nao-elite
"""

import sys
import io
import pandas as pd
import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ---------------------------------------------------------------------------
# CONFIGURACOES
# ---------------------------------------------------------------------------

VERSATILITY_WEIGHT   = 0.20   # avg_z=1.0 -> +20% | avg_z=2.0 -> +40% | max +60%
VERSATILITY_Z_CAP    = 3.0
MIN_MINUTOS          = 600
MAX_AGE              = 23
CONFIDENCE_MINUTES   = 900    # < 900 min: bônus reduzido por factor de confiança

CANONICAL_CLUSTER = {
    'forward':       'A1_Finalizador_Puro',
    'attacking_mid': 'A3_Ala_Finalizadora',
    'midfielder':    'B3_Box_to_Box',
    'defender':      'C5_Lateral_Defensivo',
    'goalkeeper':    'GK_Defensor',
}

CLUSTER_FEATURES = {
    'A1_Finalizador_Puro':     ['goals_per90', 'xg_per90', 'shots_per90', 'goal_conversion_rate'],
    'A2_9_Associativo':        ['assists_per90', 'key_passes_per90', 'pressures_per90'],
    'A3_Ala_Finalizadora':     ['xt_per90', 'dribbles_per90', 'carries_per90'],
    'A4_Ala_Profundidade':     ['crosses_per90', 'xt_per90', 'dribbles_per90'],
    'A5_Atacante_Transicao':   ['pressures_per90', 'xt_per90'],
    'A6_10_Classico':          ['assists_per90', 'key_passes_per90', 'through_balls_per90'],
    'B1_Meia_Ruptura':         ['carries_per90', 'xt_per90', 'progressive_actions_per90'],
    'B2_Organizador_Classico': ['progressive_actions_per90', 'passes_per90', 'xt_per90'],
    'B3_Box_to_Box':           ['pressures_per90', 'defensive_actions_per90', 'interceptions_per90'],
    'B4_Meia_Shadow':          ['assists_per90', 'key_passes_per90', 'through_balls_per90'],
    'B5_Volante_Ancora':       ['defensive_actions_per90', 'interceptions_per90'],
    'B6_Pivo_Tecnico':         ['pass_completion_pct', 'passes_per90'],
    'C1_Zagueiro_Saida':       ['progressive_actions_per90', 'pass_avg_length', 'passes_per90'],
    'C2_Zagueiro_Marcacao':    ['duels_won_pct', 'interceptions_per90', 'clearances_per90'],
    'C3_Libero_Moderno':       ['carries_per90', 'pass_avg_length', 'xt_per90'],
    'C4_Lateral_Ofensivo':     ['xt_per90', 'crosses_per90', 'carries_per90'],
    'C5_Lateral_Defensivo':    ['duels_won_pct', 'defensive_actions_per90'],
    'C6_Zagueiro_Cobertura':   ['interceptions_per90', 'clearances_per90'],
}


# ---------------------------------------------------------------------------
# FUNCOES AUXILIARES
# ---------------------------------------------------------------------------

def calcular_versatility_bonus(row, df, cluster_atual):
    if cluster_atual not in CLUSTER_FEATURES:
        return 0.0, 0.0, {}

    pos_cat  = row['position_category']
    pares    = df[df['position_category'] == pos_cat]
    feats_ok = [f for f in CLUSTER_FEATURES[cluster_atual] if f in df.columns]

    z_scores = {}
    for feat in feats_ok:
        mean = pares[feat].mean()
        std  = pares[feat].std()
        if std > 0:
            z_scores[feat] = round((row[feat] - mean) / std, 3)

    if not z_scores:
        return 0.0, 0.0, {}

    avg_z        = float(np.mean(list(z_scores.values())))
    avg_z_capped = min(max(avg_z, 0.0), VERSATILITY_Z_CAP)
    confidence   = min(1.0, row['total_minutes_played'] / CONFIDENCE_MINUTES)
    bonus        = round(avg_z_capped * VERSATILITY_WEIGHT * confidence, 4)
    return bonus, round(avg_z, 3), z_scores


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("  REFINAMENTO DO SCORE DE TALENTOS SUBVALORIZADOS  (v4.0)")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Carrega dados
    # ------------------------------------------------------------------
    print("\n[1] Carregando dados...")

    df_clusters = pd.read_csv('outputs/players_clusters.csv')
    df_talents  = pd.read_csv('outputs/laliga_undervalued_talents.csv')

    df_ages = pd.read_csv('data/processed/player_birth_years.csv')
    df_ages['player_id'] = df_ages['player_id'].apply(lambda x: int(float(x)))
    df_ages = df_ages[['player_id', 'birth_year', 'age_at_last_season']].drop_duplicates('player_id')

    # Usa talent_score e talent_tier do pipeline v4.0
    df = df_clusters.merge(
        df_talents[['player_id', 'club_factor', 'undervalued_score', 'is_elite_club']],
        on='player_id', how='left'
    )
    df = df.merge(df_ages, on='player_id', how='left')

    print(f"  Jogadores carregados: {len(df)}")
    print(f"  Clusters presentes  : {sorted(df['cluster_nome'].unique())}")
    n_young = (df['age_at_last_season'] <= MAX_AGE).sum()
    print(f"  Jogadores com <= {MAX_AGE} anos: {n_young}")

    ts_stats = df['talent_score'].describe()
    print(f"  talent_score — mean={ts_stats['mean']:.3f}  std={ts_stats['std']:.3f}"
          f"  min={ts_stats['min']:.3f}  max={ts_stats['max']:.3f}")

    # ------------------------------------------------------------------
    # 2. Versatility bonus
    # ------------------------------------------------------------------
    print("\n[2] Calculando versatility_bonus...")

    versatility_data = []
    n_versateis = 0

    for _, row in df.iterrows():
        pos_cat       = row.get('position_category', '')
        cluster_atual = row.get('cluster_nome', '')
        canonical     = CANONICAL_CLUSTER.get(pos_cat, '')

        if not canonical or 'GK' in str(cluster_atual) or 'Misto' in str(cluster_atual):
            versatility_data.append({
                'versatility_bonus': 0.0, 'versatility_z': 0.0,
                'versatility_cluster': '', 'is_versatile': False,
            })
            continue

        if cluster_atual == canonical:
            versatility_data.append({
                'versatility_bonus': 0.0, 'versatility_z': 0.0,
                'versatility_cluster': '', 'is_versatile': False,
            })
        else:
            bonus, avg_z, _ = calcular_versatility_bonus(row, df, cluster_atual)
            n_versateis += 1
            versatility_data.append({
                'versatility_bonus': bonus, 'versatility_z': avg_z,
                'versatility_cluster': cluster_atual, 'is_versatile': True,
            })

    df_v = pd.DataFrame(versatility_data)
    df   = pd.concat([df.reset_index(drop=True), df_v.reset_index(drop=True)], axis=1)

    print(f"  Jogadores versateis (cluster != canonico para posicao): {n_versateis}")
    if n_versateis > 0:
        print(f"  Versatility bonus medio entre versateis: "
              f"{df[df['is_versatile']]['versatility_bonus'].mean():.4f}")

    # ------------------------------------------------------------------
    # 3. Refined undervalued score
    #    = max(0, talent_score) * club_factor * (1 + versatility_bonus)
    # ------------------------------------------------------------------
    print("\n[3] Calculando refined_undervalued_score...")

    df['refined_undervalued_score'] = (
        df['talent_score'].clip(lower=0)
        * df['club_factor'].fillna(1.0)
        * (1 + df['versatility_bonus'])
    ).round(4)

    df['score_delta'] = (df['refined_undervalued_score'] - df['undervalued_score']).round(4)

    # ------------------------------------------------------------------
    # 4. Analise comparativa — versateis mais beneficiados
    # ------------------------------------------------------------------
    print("\n[4] Comparando scores originais vs refinados...")

    versateis_ranking = df[df['is_versatile']].sort_values('score_delta', ascending=False)
    print(f"\n  Top 15 jogadores mais beneficiados pelo refinamento:")
    print(f"  {'Jogador':<35} {'Posicao':<14} {'Cluster':<14} {'Orig':>7} {'Refin':>7} {'Delta':>7} {'Z':>5}")
    print("  " + "-" * 95)
    for _, row in versateis_ranking.head(15).iterrows():
        print(f"  {str(row['player'])[:34]:<35} {str(row['position_category'])[:13]:<14} "
              f"{str(row['cluster_nome'])[:13]:<14} {row['undervalued_score']:>7.4f} "
              f"{row['refined_undervalued_score']:>7.4f} {row['score_delta']:>+7.4f} "
              f"{row['versatility_z']:>5.2f}")

    # ------------------------------------------------------------------
    # 5. Ranking refinado nao-elite
    # ------------------------------------------------------------------
    print(f"\n[5] Gerando ranking refinado de talentos...")

    perfis_linha = list(CLUSTER_FEATURES.keys())
    nao_elite = df[
        (df['is_elite_club'] == False) &
        df['cluster_nome'].isin(perfis_linha) &
        (df['total_minutes_played'] >= MIN_MINUTOS) &
        (df['age_at_last_season'] <= MAX_AGE)
    ].sort_values('refined_undervalued_score', ascending=False)

    print(f"  Elegíveis (nao-elite, >={MIN_MINUTOS} min, <={MAX_AGE} anos): {len(nao_elite)}")

    print(f"\n  Top 20 talentos subvalorizados (score refinado, nao-elite, <={MAX_AGE} anos):")
    print(f"  {'#':<3} {'Jogador':<35} {'Posicao':<14} {'Cluster':<14} {'min':>5} "
          f"{'talent':>7} {'refin':>7} {'+bonus':>7}")
    print("  " + "-" * 100)
    for i, (_, row) in enumerate(nao_elite.head(20).iterrows(), 1):
        bonus_str = f"+{row['versatility_bonus']:.3f}" if row['is_versatile'] else "  --- "
        print(f"  {i:<3} {str(row['player'])[:34]:<35} {str(row['position_category'])[:13]:<14} "
              f"{str(row['cluster_nome'])[:13]:<14} {int(row['total_minutes_played']):>5} "
              f"{row['talent_score']:>7.3f} {row['refined_undervalued_score']:>7.4f} {bonus_str:>7}")

    # Top 5 por perfil
    print(f"\n  Top 5 por perfil (score refinado, nao-elite):")
    for perfil in sorted(perfis_linha):
        sub = nao_elite[nao_elite['cluster_nome'] == perfil].head(5)
        if sub.empty:
            continue
        print(f"\n  -- {perfil.upper()} --")
        for _, row in sub.iterrows():
            v_str = f"[versatil z={row['versatility_z']:+.2f}]" if row['is_versatile'] else ""
            print(f"    {str(row['player'])[:40]:<41} {str(row['team'])[:22]:<23} "
                  f"talent={row['talent_score']:.3f}  refin={row['refined_undervalued_score']:.4f}  {v_str}")

    # ------------------------------------------------------------------
    # 6. Salva resultados
    # ------------------------------------------------------------------
    print(f"\n[6] Salvando arquivos...")

    cols_output = [
        'player_id', 'player', 'team', 'positions', 'position_category',
        'birth_year', 'age_at_last_season',
        'total_minutes_played', 'matches_played',
        'cluster_id', 'cluster_nome', 'modulo',
        'talent_score', 'talent_tier',
        'club_factor', 'is_elite_club',
        'is_versatile', 'versatility_cluster', 'versatility_z', 'versatility_bonus',
        'undervalued_score', 'refined_undervalued_score', 'score_delta',
        'goals_per90', 'xg_per90', 'key_passes_per90', 'assists_per90',
        'through_balls_per90', 'xt_per90', 'dribbles_per90', 'carries_per90',
        'passes_per90', 'pass_completion_pct',
        'clearances_per90', 'duels_won_pct', 'defensive_actions_per90',
        'pressures_per90', 'interceptions_per90',
    ]
    cols_output = [c for c in cols_output if c in df.columns]

    df[cols_output].sort_values('refined_undervalued_score', ascending=False).to_csv(
        'outputs/players_refined_scores.csv', index=False
    )
    print(f"  players_refined_scores.csv  ({len(df)} jogadores)")

    top_cols = [c for c in cols_output if c in nao_elite.columns]
    nao_elite[top_cols].head(100).to_csv('outputs/refined_top_talents.csv', index=False)
    print(f"  refined_top_talents.csv     (top 100 nao-elite)")

    # ------------------------------------------------------------------
    # 7. Resumo
    # ------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("  RESUMO DO REFINAMENTO")
    print(f"{'='*70}")
    print(f"\n  Jogadores versateis (beneficiados): {n_versateis} "
          f"({100*n_versateis/len(df):.1f}% do total)")
    if n_versateis > 0:
        print(f"  Versatility bonus medio (versateis): "
              f"{df[df['is_versatile']]['versatility_bonus'].mean():.4f}")
        print(f"  Versatility bonus maximo           : "
              f"{df['versatility_bonus'].max():.4f}")

        print(f"\n  Distribuicao de versateis por posicao:")
        dist = df[df['is_versatile']].groupby(['position_category', 'cluster_nome']).size()
        for (pos, cluster), n in dist.sort_values(ascending=False).items():
            canonical = CANONICAL_CLUSTER.get(pos, '?')
            print(f"    {pos:<15} -> {cluster:<25}  ({n} jogadores)  [esperado: {canonical}]")

    print(f"\n  Correlacao undervalued_score vs refined: "
          f"{df['undervalued_score'].corr(df['refined_undervalued_score']):.4f}")

    ts_pos = (df['talent_score'] > 0).sum()
    print(f"  Jogadores com talent_score > 0: {ts_pos} ({100*ts_pos/len(df):.1f}%)")
    print(f"  Talent tiers no ranking refinado (nao-elite):")
    for tier, n in nao_elite['talent_tier'].value_counts().items():
        print(f"    {tier:<18} {n:>3}")

    print(f"\n{'='*70}")
    print("  CONCLUIDO")
    print(f"{'='*70}\n")


if __name__ == '__main__':
    main()
