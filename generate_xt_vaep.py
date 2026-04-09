"""
generate_xt_vaep.py
Calcula a métrica xT (Expected Threat) para todos os jogadores da La Liga
usando a biblioteca socceraction.

Pipeline:
  1. Carrega laliga_events.csv + laliga_matches.csv
  2. Prepara eventos no formato esperado pelo socceraction (renomeia colunas e
     reconstrói coluna 'extra' com dados específicos de cada tipo de evento)
  3. Converte eventos para formato SPADL por partida
  4. Treina e aplica modelo xT
  5. Agrega xT por jogador (total + per90)
  6. Salva laliga_player_xt_vaep.csv
  7. Mescla colunas novas em laliga_player_advanced_metrics.csv
"""

import sys
import ast
import gc
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding='utf-8', errors='replace')

DATA_RAW  = 'data/raw/'
DATA_PROC = 'data/processed/'
OUTPUTS   = 'outputs/'

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LOCATION_COLS = [
    'location', 'pass_end_location', 'carry_end_location',
    'shot_end_location', 'goalkeeper_end_location',
]

def parse_loc(val):
    """Converte string '[x, y]' de volta para lista [x, y]."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, str):
        try:
            return ast.literal_eval(val)
        except Exception:
            return None
    return val

def to_name_dict(val):
    """Transforma 'Right Foot' → {'name': 'Right Foot'}, NaN → {}."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return {}
    return {'name': str(val)}

def to_bool(val):
    if val is True or val == 'True':
        return True
    return False

def reconstruct_extra(row):
    """
    Reconstrói a coluna 'extra' que socceraction espera, a partir das
    colunas planas do nosso CSV.
    """
    t = row['type_name']
    extra = {}

    if t == 'Pass':
        p = {}
        end = row.get('pass_end_location')
        if end is not None:
            p['end_location'] = end
        ptype = row.get('pass_type')
        if pd.notna(ptype):
            p['type'] = {'name': str(ptype)}
        height = row.get('pass_height')
        if pd.notna(height):
            p['height'] = {'name': str(height)}
        cross = row.get('pass_cross')
        if pd.notna(cross):
            p['cross'] = to_bool(cross)
        switch = row.get('pass_switch')
        if pd.notna(switch):
            p['switch'] = to_bool(switch)
        tb = row.get('pass_through_ball')
        if pd.notna(tb):
            p['through_ball'] = to_bool(tb)
        outcome = row.get('pass_outcome')
        if pd.notna(outcome):
            p['outcome'] = {'name': str(outcome)}
        bp = row.get('pass_body_part')
        if pd.notna(bp):
            p['body_part'] = {'name': str(bp)}
        extra['pass'] = p

    elif t == 'Shot':
        s = {}
        end = row.get('shot_end_location')
        if end is not None:
            s['end_location'] = end
        outcome = row.get('shot_outcome')
        if pd.notna(outcome):
            s['outcome'] = {'name': str(outcome)}
        bp = row.get('shot_body_part')
        if pd.notna(bp):
            s['body_part'] = {'name': str(bp)}
        stype = row.get('shot_type')
        if pd.notna(stype):
            s['type'] = {'name': str(stype)}
        extra['shot'] = s

    elif t == 'Carry':
        c = {}
        end = row.get('carry_end_location')
        if end is not None:
            c['end_location'] = end
        extra['carry'] = c

    elif t == 'Dribble':
        d = {}
        outcome = row.get('dribble_outcome')
        if pd.notna(outcome):
            d['outcome'] = {'name': str(outcome)}
        extra['dribble'] = d

    elif t == 'Duel':
        d = {}
        outcome = row.get('duel_outcome')
        if pd.notna(outcome):
            d['outcome'] = {'name': str(outcome)}
        dtype = row.get('duel_type')
        if pd.notna(dtype):
            d['type'] = {'name': str(dtype)}
        extra['duel'] = d

    elif t == 'Foul Committed':
        fc = {}
        card = row.get('foul_committed_card')
        if pd.notna(card):
            fc['card'] = {'name': str(card)}
        ftype = row.get('foul_committed_type')
        if pd.notna(ftype):
            fc['type'] = {'name': str(ftype)}
        extra['foul_committed'] = fc

    elif t == 'Interception':
        outcome = row.get('interception_outcome')
        extra['interception'] = {'outcome': to_name_dict(outcome)}

    elif t == 'Goal Keeper':
        gk = {}
        end = row.get('goalkeeper_end_location')
        if end is not None:
            gk['end_location'] = end
        gktype = row.get('goalkeeper_type')
        if pd.notna(gktype):
            gk['type'] = {'name': str(gktype)}
        outcome = row.get('goalkeeper_outcome')
        if pd.notna(outcome):
            gk['outcome'] = {'name': str(outcome)}
        bp = row.get('goalkeeper_body_part')
        if pd.notna(bp):
            gk['body_part'] = {'name': str(bp)}
        extra['goalkeeper'] = gk

    elif t == 'Clearance':
        c = {}
        bp = row.get('clearance_body_part')
        if pd.notna(bp):
            c['body_part'] = {'name': str(bp)}
        head = row.get('clearance_head')
        if pd.notna(head):
            c['head'] = to_bool(head)
        extra['clearance'] = c

    return extra

def per90(val, mins):
    return round(float(val) / float(mins) * 90, 4) if float(mins) > 0 else 0.0

# ---------------------------------------------------------------------------
# 1. Carregar dados
# ---------------------------------------------------------------------------
print("Lendo laliga_matches.csv...", flush=True)
matches = pd.read_csv(DATA_RAW + 'laliga_matches.csv')

# Filtro de temporadas: mantém apenas 2009/2010 em diante
MIN_SEASON = '2009/2010'
matches = matches[matches['season'] >= MIN_SEASON].reset_index(drop=True)
print(f"  Temporadas >= {MIN_SEASON}: {len(matches)} partidas válidas.", flush=True)

print("Lendo laliga_events.csv (pode demorar alguns minutos)...", flush=True)
valid_match_ids = set(matches['match_id'].astype(int))
chunks = []
for chunk in pd.read_csv(DATA_RAW + 'laliga_events.csv', chunksize=200_000):
    filtered = chunk[chunk['match_id'].isin(valid_match_ids)]
    if not filtered.empty:
        chunks.append(filtered)
events = pd.concat(chunks, ignore_index=True)
print(f"  {len(events):,} eventos carregados (temporadas >= {MIN_SEASON}).", flush=True)

# Parsear colunas de localização
print("Parseando colunas de localização...", flush=True)
for col in LOCATION_COLS:
    if col in events.columns:
        events[col] = events[col].apply(parse_loc)

# ---------------------------------------------------------------------------
# 2. Transformar para o formato esperado pelo socceraction
# ---------------------------------------------------------------------------
print("Adaptando colunas para formato socceraction...", flush=True)

events = events.rename(columns={
    'type':     'type_name',
    'id':       'event_id',
    'period':   'period_id',
    'match_id': 'game_id',
})

events['player_id'] = pd.to_numeric(events['player_id'], errors='coerce').fillna(0).astype(int)
events['team_id']   = pd.to_numeric(events['team_id'],   errors='coerce').fillna(0).astype(int)
events['game_id']   = events['game_id'].astype(int)

from socceraction.spadl.statsbomb import convert_to_actions

print("Reconstruindo coluna 'extra'...", flush=True)
events['extra'] = events.apply(reconstruct_extra, axis=1)
print("  Coluna 'extra' reconstruída.", flush=True)

# ---------------------------------------------------------------------------
# 3. Construir metadados por partida
# ---------------------------------------------------------------------------
print("Construindo metadados por partida...", flush=True)

events_by_match = {gid: grp for gid, grp in events.groupby('game_id')}

match_meta = {}
skipped = 0
for _, m in matches.iterrows():
    mid = int(m['match_id'])
    grp = events_by_match.get(mid)
    if grp is None or grp.empty:
        skipped += 1
        continue

    home_rows = grp[grp['team'] == m['home_team']]
    away_rows = grp[grp['team'] == m['away_team']]
    if home_rows.empty or away_rows.empty:
        skipped += 1
        continue

    match_meta[mid] = {
        'game_id':      mid,
        'home_team_id': int(home_rows['team_id'].iloc[0]),
        'away_team_id': int(away_rows['team_id'].iloc[0]),
    }

print(f"  {len(match_meta)} partidas com metadados, {skipped} ignoradas.", flush=True)

# ---------------------------------------------------------------------------
# 4. Converter eventos para SPADL por partida
# ---------------------------------------------------------------------------
print("Convertendo eventos para formato SPADL...", flush=True)
all_spadl = []
errors = 0

for i, (mid, meta) in enumerate(match_meta.items()):
    grp = events_by_match[mid].copy()
    try:
        actions = convert_to_actions(grp, meta['home_team_id'])
        actions['game_id'] = mid
        all_spadl.append(actions)
    except Exception as e:
        errors += 1
        if errors <= 5:
            print(f"  Partida {mid}: erro SPADL — {e}", flush=True)

    if (i + 1) % 100 == 0:
        print(f"  {i+1}/{len(match_meta)} partidas convertidas...", flush=True)

if not all_spadl:
    print("ERRO: Nenhuma partida convertida para SPADL!", flush=True)
    sys.exit(1)

all_actions = pd.concat(all_spadl, ignore_index=True)
all_actions['player_id'] = all_actions['player_id'].fillna(0).astype(int)
print(f"Total de ações SPADL: {len(all_actions):,}  ({errors} partidas com erro)", flush=True)

# Liberar memória
del events, events_by_match, all_spadl
gc.collect()
print("Memória liberada.", flush=True)

# ---------------------------------------------------------------------------
# 5. xT — Expected Threat
# ---------------------------------------------------------------------------
from socceraction.xthreat import ExpectedThreat

print("\nTreinando modelo xT...", flush=True)
xt_model = ExpectedThreat(l=16, w=12)
xt_model.fit(all_actions)

print("Calculando xT por ação...", flush=True)
xt_vals = xt_model.rate(all_actions)
all_actions['xt_value'] = xt_vals

applicable = int(np.sum(~np.isnan(xt_vals)))
print(f"  Ações com xT calculado: {applicable:,} de {len(all_actions):,}", flush=True)

# Agregar por jogador
xt_player = (
    all_actions[all_actions['xt_value'].notna() & (all_actions['player_id'] != 0)]
    .groupby('player_id')['xt_value']
    .sum()
    .reset_index()
    .rename(columns={'xt_value': 'xt_total'})
)
print(f"  xT agregado para {len(xt_player)} jogadores.", flush=True)

# ---------------------------------------------------------------------------
# 6. Normalizar por 90 minutos e salvar laliga_player_xt_vaep.csv
# ---------------------------------------------------------------------------
print("\nNormalizando por 90 minutos...", flush=True)

minutes = pd.read_csv(
    DATA_PROC + 'laliga_player_stats.csv',
    usecols=['player_id', 'player', 'total_minutes_played'],
)
minutes['player_id'] = minutes['player_id'].astype(int)

result = (
    minutes
    .merge(xt_player[['player_id', 'xt_total']], on='player_id', how='left')
    .fillna(0)
)
result['xt_total'] = result['xt_total'].round(4)
result['xt_per90'] = result.apply(lambda r: per90(r['xt_total'], r['total_minutes_played']), axis=1)

out_cols = ['player_id', 'player', 'total_minutes_played', 'xt_total', 'xt_per90']
result[out_cols].to_csv(DATA_PROC + 'laliga_player_xt_vaep.csv', index=False)
print(f"laliga_player_xt_vaep.csv salvo — {len(result)} jogadores.", flush=True)

# ---------------------------------------------------------------------------
# 7. Mesclar métricas em laliga_player_advanced_metrics.csv
# ---------------------------------------------------------------------------
print("\nAtualizando laliga_player_advanced_metrics.csv...", flush=True)

adv = pd.read_csv(DATA_PROC + 'laliga_player_advanced_metrics.csv')
adv['player_id'] = adv['player_id'].astype(int)

for c in ['xt_total', 'xt_per90']:
    if c in adv.columns:
        adv.drop(columns=[c], inplace=True)

adv = adv.merge(result[['player_id', 'xt_total', 'xt_per90']], on='player_id', how='left')
adv['xt_total']  = adv['xt_total'].fillna(0)
adv['xt_per90']  = adv['xt_per90'].fillna(0)

adv.to_csv(DATA_PROC + 'laliga_player_advanced_metrics.csv', index=False)
print("laliga_player_advanced_metrics.csv atualizado com colunas xT!", flush=True)

# ---------------------------------------------------------------------------
# 8. Relatório final
# ---------------------------------------------------------------------------
print("\n=== Top 10 jogadores por xT/90 (mín. 300 min) ===", flush=True)
min300 = result[result['total_minutes_played'] >= 300]
top_xt = min300.nlargest(10, 'xt_per90')[['player', 'xt_per90', 'xt_total', 'total_minutes_played']]
print(top_xt.to_string(index=False))
print("\nConcluído!", flush=True)
