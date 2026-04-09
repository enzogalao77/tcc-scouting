"""
generate_advanced_metrics.py
Gera laliga_player_advanced_metrics.csv a partir de laliga_player_stats.csv.

Contém métricas avançadas e índices compostos normalizados por posição,
voltados para a detecção de talentos subvalorizados.
"""
import csv
from collections import defaultdict

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_float(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default

def safe_int(v, default=0):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return default

def pct(num, den):
    return round(num / den * 100, 2) if den else 0.0

def per90(value, minutes):
    return round(value / minutes * 90, 3) if minutes > 0 else 0.0

def minmax_normalize(values):
    """Min-max normalization → [0, 1]"""
    valid = [v for v in values if v is not None]
    if not valid:
        return [0.0] * len(values)
    mn, mx = min(valid), max(valid)
    if mx == mn:
        return [0.5 if v is not None else 0.0 for v in values]
    return [round((v - mn) / (mx - mn), 4) if v is not None else 0.0 for v in values]

# Mapeamento de posição para categoria
POSITION_CATEGORY = {
    'Goalkeeper': 'goalkeeper',
    'Right Back': 'defender',
    'Left Back': 'defender',
    'Center Back': 'defender',
    'Right Center Back': 'defender',
    'Left Center Back': 'defender',
    'Right Defensive Midfield': 'midfielder',
    'Left Defensive Midfield': 'midfielder',
    'Center Defensive Midfield': 'midfielder',
    'Right Center Midfield': 'midfielder',
    'Left Center Midfield': 'midfielder',
    'Center Midfield': 'midfielder',
    'Right Midfield': 'midfielder',
    'Left Midfield': 'midfielder',
    'Right Attacking Midfield': 'attacking_mid',
    'Left Attacking Midfield': 'attacking_mid',
    'Center Attacking Midfield': 'attacking_mid',
    'Right Wing': 'attacking_mid',
    'Left Wing': 'attacking_mid',
    'Right Wing Back': 'attacking_mid',
    'Left Wing Back': 'attacking_mid',
    'Center Forward': 'forward',
    'Right Center Forward': 'forward',
    'Left Center Forward': 'forward',
    'Secondary Striker': 'forward',
}

# Pesos dos índices compostos por categoria de posição
# (attacking_index, defensive_index, possession_index, xt_index)
# xT é índice separado, normalizado dentro da categoria — soma = 1.0
POSITION_WEIGHTS = {
    'goalkeeper':    (0.00, 0.50, 0.40, 0.10),
    'defender':      (0.10, 0.55, 0.25, 0.10),
    'midfielder':    (0.15, 0.35, 0.35, 0.15),
    'attacking_mid': (0.35, 0.15, 0.30, 0.20),
    'forward':       (0.50, 0.05, 0.25, 0.20),
}

def get_position_category(positions_str):
    if not positions_str:
        return 'midfielder'
    for pos in positions_str.split(' / '):
        cat = POSITION_CATEGORY.get(pos.strip())
        if cat:
            return cat
    return 'midfielder'

# ---------------------------------------------------------------------------
# Load player stats
# ---------------------------------------------------------------------------
print("Lendo laliga_player_stats.csv...")
with open('data/processed/laliga_player_stats.csv', encoding='utf-8') as f:
    source_rows = list(csv.DictReader(f))

print(f"  {len(source_rows)} jogadores carregados.")

# Carrega xT por jogador se disponível (gerado por generate_xt_vaep.py)
xt_lookup = {}  # pid -> (xt_total, xt_per90)
try:
    with open('data/processed/laliga_player_xt_vaep.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            try:
                pid = int(float(r['player_id']))
                xt_lookup[pid] = (
                    safe_float(r.get('xt_total', 0)),
                    safe_float(r.get('xt_per90', 0)),
                )
            except (ValueError, KeyError):
                pass
    print(f"  xT carregado para {len(xt_lookup)} jogadores.")
except FileNotFoundError:
    print("  laliga_player_xt_vaep.csv não encontrado — xt_index será 0 para todos.")

# ---------------------------------------------------------------------------
# Compute raw advanced metrics per player
# ---------------------------------------------------------------------------
records = []

for row in source_rows:
    mins = safe_float(row['total_minutes_played'])
    low_minutes = row['low_minutes'] == 'True'

    goals = safe_int(row['goals'])
    xg = safe_float(row['xg'])
    shots = safe_int(row['shots'])
    shots_on = safe_int(row['shots_on_target'])
    passes = safe_int(row['passes'])
    passes_complete = safe_int(row['passes_complete'])
    key_passes = safe_int(row['pass_key_passes'])
    assists = safe_int(row['pass_goal_assists'])
    crosses = safe_int(row['pass_crosses'])
    through_balls = safe_int(row['pass_through_balls'])
    dribbles = safe_int(row['dribbles'])
    dribbles_complete = safe_int(row['dribbles_complete'])
    carries = safe_int(row['carries'])
    pressures = safe_int(row['pressures'])
    counterpresses = safe_int(row['counterpresses'])
    interceptions = safe_int(row['interceptions'])
    interceptions_won = safe_int(row['interceptions_won'])
    clearances = safe_int(row['clearances'])
    clearances_aerial = safe_int(row['clearances_aerial'])
    blocks = safe_int(row['blocks'])
    ball_recoveries = safe_int(row['ball_recoveries'])
    duels = safe_int(row['duels'])
    duels_won = safe_int(row['duels_won'])
    fouls_committed = safe_int(row['fouls_committed'])
    fouls_won = safe_int(row['fouls_won'])
    miscontrols = safe_int(row['miscontrols'])
    dispossessed = safe_int(row['dispossessed'])
    pass_avg_length = safe_float(row['pass_avg_length'])
    gk_shots_faced = safe_int(row['gk_shots_faced'])
    gk_saves = safe_int(row['gk_saves'])
    gk_goals_conceded = safe_int(row['gk_goals_conceded'])

    # --- Ofensivas ---
    goals_p90 = per90(goals, mins)
    xg_p90 = per90(xg, mins)
    xg_overperformance = round(goals - xg, 3)
    shots_p90 = per90(shots, mins)
    shots_on_target_pct = pct(shots_on, shots)
    goal_conversion_rate = pct(goals, shots)
    xg_per_shot = round(xg / shots, 3) if shots else 0.0
    xg_overperformance_norm = round(xg_overperformance / shots, 3) if shots else 0.0

    # --- Criação de chances ---
    key_passes_p90 = per90(key_passes, mins)
    assists_p90 = per90(assists, mins)
    crosses_p90 = per90(crosses, mins)
    through_balls_p90 = per90(through_balls, mins)
    goal_contributions_p90 = per90(goals + assists, mins)

    # --- Drible e progressão ---
    dribbles_p90 = per90(dribbles, mins)
    dribble_success_pct = pct(dribbles_complete, dribbles)
    carries_p90 = per90(carries, mins)
    progressive_actions_p90 = per90(carries + dribbles_complete, mins)

    # --- Posse e passe ---
    passes_p90 = per90(passes, mins)
    pass_completion_pct = pct(passes_complete, passes)
    touches = passes + carries + dribbles
    touch_error_rate = pct(miscontrols + dispossessed, touches)

    # --- Defensivas ---
    pressures_p90 = per90(pressures, mins)
    pressure_regain_rate = pct(counterpresses, pressures)
    interceptions_p90 = per90(interceptions, mins)
    interception_success_pct = pct(interceptions_won, interceptions)
    clearances_p90 = per90(clearances, mins)
    aerial_clearance_pct = pct(clearances_aerial, clearances)
    blocks_p90 = per90(blocks, mins)
    ball_recoveries_p90 = per90(ball_recoveries, mins)
    duels_won_pct = pct(duels_won, duels)
    defensive_actions = pressures + interceptions + blocks + clearances + ball_recoveries
    defensive_actions_p90 = per90(defensive_actions, mins)

    # --- Goleiro ---
    gk_save_pct = pct(gk_saves, gk_shots_faced)
    gk_goals_conceded_p90 = per90(gk_goals_conceded, mins)
    gk_shots_faced_p90 = per90(gk_shots_faced, mins)

    records.append({
        'player_id': row['player_id'],
        'player': row['player'],
        'team': row['team'],
        'positions': row['positions'],
        'matches_played': row['matches_played'],
        'total_minutes_played': mins,
        'low_minutes': low_minutes,
        'position_category': get_position_category(row['positions']),
        # Ofensivas
        'goals_per90': goals_p90,
        'xg_per90': xg_p90,
        'xg_overperformance': xg_overperformance,
        'xg_overperformance_norm': xg_overperformance_norm,
        'shots_per90': shots_p90,
        'shots_on_target_pct': shots_on_target_pct,
        'goal_conversion_rate': goal_conversion_rate,
        'xg_per_shot': xg_per_shot,
        # Criação
        'key_passes_per90': key_passes_p90,
        'assists_per90': assists_p90,
        'crosses_per90': crosses_p90,
        'through_balls_per90': through_balls_p90,
        'goal_contributions_per90': goal_contributions_p90,
        # Drible / progressão
        'dribbles_per90': dribbles_p90,
        'dribble_success_pct': dribble_success_pct,
        'carries_per90': carries_p90,
        'progressive_actions_per90': progressive_actions_p90,
        # Posse / passe
        'passes_per90': passes_p90,
        'pass_completion_pct': pass_completion_pct,
        'pass_avg_length': pass_avg_length,
        'touch_error_rate': touch_error_rate,
        # Defensivas
        'pressures_per90': pressures_p90,
        'pressure_regain_rate': pressure_regain_rate,
        'interceptions_per90': interceptions_p90,
        'interception_success_pct': interception_success_pct,
        'clearances_per90': clearances_p90,
        'aerial_clearance_pct': aerial_clearance_pct,
        'blocks_per90': blocks_p90,
        'ball_recoveries_per90': ball_recoveries_p90,
        'duels_won_pct': duels_won_pct,
        'defensive_actions_per90': defensive_actions_p90,
        # Goleiro
        'gk_save_pct': gk_save_pct,
        'gk_goals_conceded_per90': gk_goals_conceded_p90,
        'gk_shots_faced_per90': gk_shots_faced_p90,
        # xT (carregado do xt_vaep CSV)
        'xt_total': xt_lookup.get(safe_int(row['player_id']), (0.0, 0.0))[0],
        'xt_per90': xt_lookup.get(safe_int(row['player_id']), (0.0, 0.0))[1],
        # Índices (preenchidos depois)
        'attacking_index': 0.0,
        'defensive_index': 0.0,
        'possession_index': 0.0,
        'xt_index': 0.0,
        'overall_score': 0.0,
    })

# ---------------------------------------------------------------------------
# Compute composite indices (normalized per position category)
# ---------------------------------------------------------------------------
print("Calculando índices compostos por categoria de posição...")

categories = set(r['position_category'] for r in records)

for cat in categories:
    cat_records = [r for r in records if r['position_category'] == cat]
    if not cat_records:
        continue

    def col(field):
        return [r[field] for r in cat_records]

    # Attacking index components (média simples — xT é índice separado)
    att_components = [
        minmax_normalize(col('goals_per90')),
        minmax_normalize(col('xg_per90')),
        minmax_normalize(col('key_passes_per90')),
        minmax_normalize(col('goal_conversion_rate')),
        minmax_normalize(col('shots_on_target_pct')),
        minmax_normalize(col('goal_contributions_per90')),
    ]

    # xT index: normalizado dentro da categoria — compara jogador com seus pares
    xt_norm = minmax_normalize(col('xt_per90'))

    # Defensive index components
    def_components = [
        minmax_normalize(col('defensive_actions_per90')),
        minmax_normalize(col('duels_won_pct')),
        minmax_normalize(col('interception_success_pct')),
        minmax_normalize(col('pressure_regain_rate')),
        minmax_normalize(col('ball_recoveries_per90')),
    ]

    # Possession index components
    pos_components = [
        minmax_normalize(col('pass_completion_pct')),
        minmax_normalize(col('dribble_success_pct')),
        minmax_normalize(col('progressive_actions_per90')),
        minmax_normalize(col('passes_per90')),
        # touch_error_rate: inverted (lower is better)
        [round(1 - v, 4) for v in minmax_normalize(col('touch_error_rate'))],
    ]

    wa, wd, wp, wxt = POSITION_WEIGHTS.get(cat, (0.20, 0.30, 0.30, 0.20))

    for i, r in enumerate(cat_records):
        att_idx = round(sum(comp[i] for comp in att_components) / len(att_components), 4)
        def_idx = round(sum(comp[i] for comp in def_components) / len(def_components), 4)
        pos_idx = round(sum(comp[i] for comp in pos_components) / len(pos_components), 4)
        xt_idx  = round(xt_norm[i], 4)
        overall = round(wa * att_idx + wd * def_idx + wp * pos_idx + wxt * xt_idx, 4)

        r['attacking_index'] = att_idx
        r['defensive_index'] = def_idx
        r['possession_index'] = pos_idx
        r['xt_index'] = xt_idx
        r['overall_score'] = overall

# ---------------------------------------------------------------------------
# Write output
# ---------------------------------------------------------------------------
fieldnames = [
    'player_id', 'player', 'team', 'positions', 'position_category',
    'matches_played', 'total_minutes_played', 'low_minutes',
    # Ofensivas
    'goals_per90', 'xg_per90', 'xg_overperformance', 'xg_overperformance_norm',
    'shots_per90', 'shots_on_target_pct', 'goal_conversion_rate', 'xg_per_shot',
    # Criação
    'key_passes_per90', 'assists_per90', 'crosses_per90', 'through_balls_per90',
    'goal_contributions_per90',
    # Drible / progressão
    'dribbles_per90', 'dribble_success_pct', 'carries_per90', 'progressive_actions_per90',
    # Posse / passe
    'passes_per90', 'pass_completion_pct', 'pass_avg_length', 'touch_error_rate',
    # Defensivas
    'pressures_per90', 'pressure_regain_rate', 'interceptions_per90',
    'interception_success_pct', 'clearances_per90', 'aerial_clearance_pct',
    'blocks_per90', 'ball_recoveries_per90', 'duels_won_pct', 'defensive_actions_per90',
    # Goleiro
    'gk_save_pct', 'gk_goals_conceded_per90', 'gk_shots_faced_per90',
    # xT
    'xt_total', 'xt_per90',
    # Índices compostos
    'attacking_index', 'defensive_index', 'possession_index', 'xt_index', 'overall_score',
]

print("Escrevendo laliga_player_advanced_metrics.csv...")
with open('data/processed/laliga_player_advanced_metrics.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader()
    for r in sorted(records, key=lambda x: x['player']):
        writer.writerow(r)

print(f"Concluído! {len(records)} jogadores gravados.")
