import csv
from collections import defaultdict

# ---------------------------------------------------------------------------
# Filtro de temporadas: mantém apenas 2009/2010 em diante
# ---------------------------------------------------------------------------
MIN_SEASON = '2009/2010'

valid_match_ids = set()
with open('data/raw/laliga_matches.csv', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        if row['season'] >= MIN_SEASON:
            valid_match_ids.add(row['match_id'].strip())

print(f"Temporadas >= {MIN_SEASON}: {len(valid_match_ids)} partidas válidas.")

# ---------------------------------------------------------------------------
# Pass 1: Compute minutes played per (player_id, match_id)
# ---------------------------------------------------------------------------
# Data structures
match_end_minute = {}          # match_id -> total minutes (sum of both halves)
half_end_minutes = defaultdict(list)  # match_id -> list of (period, minute+second/60)

# Per-match player tracking
# player_match[(pid, mid)] = {'start': float, 'end': float or None}
player_match = defaultdict(lambda: {'start': None, 'end': None})

# Starting XI: parse tactics JSON to extract lineup player IDs
import re

def parse_lineup_ids(tactics_str):
    if not tactics_str:
        return []
    return [int(x) for x in re.findall(r"'id': (\d+)", tactics_str)]

print("Pass 1: calculating minutes played...")

with open('data/raw/laliga_events.csv', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        t = row.get('type', '').strip()
        mid = row.get('match_id', '').strip()
        if mid not in valid_match_ids:
            continue
        minute = row.get('minute', '').strip()
        second = row.get('second', '').strip()
        period = row.get('period', '').strip()

        try:
            minute_f = float(minute) + float(second or 0) / 60.0
        except (ValueError, TypeError):
            minute_f = 0.0

        # Track Half End to determine match end minute
        if t == 'Half End':
            try:
                half_end_minutes[mid].append((int(period or 1), minute_f))
            except Exception:
                pass

        # Starting XI — both teams appear as two Starting XI rows per match
        if t == 'Starting XI':
            tactics = row.get('tactics', '').strip()
            lineup_ids = parse_lineup_ids(tactics)
            for pid in lineup_ids:
                key = (str(pid) + '.0', mid)
                pm = player_match[key]
                if pm['start'] is None:
                    pm['start'] = 0.0

        # Player On (substitution coming on)
        if t == 'Player On':
            pid = row.get('player_id', '').strip()
            if pid:
                key = (pid, mid)
                pm = player_match[key]
                if pm['start'] is None:
                    pm['start'] = minute_f

        # Substitution — the 'player' going OFF
        if t == 'Substitution':
            pid = row.get('player_id', '').strip()
            if pid:
                key = (pid, mid)
                pm = player_match[key]
                if pm['end'] is None:
                    pm['end'] = minute_f

            # The replacement coming ON
            rep_id = row.get('substitution_replacement_id', '').strip()
            if rep_id:
                try:
                    rep_id_norm = str(float(rep_id))
                except Exception:
                    rep_id_norm = rep_id
                key2 = (rep_id_norm, mid)
                pm2 = player_match[key2]
                if pm2['start'] is None:
                    pm2['start'] = minute_f

# Build match_end_minute from half_end data.
# StatsBomb emite 2 eventos Half End por período (um por equipe), então
# simplesmente pegamos o máximo minuto — esse é o minuto real de fim da partida.
for mid, halves in half_end_minutes.items():
    if halves:
        match_end_minute[mid] = max(m for _, m in halves)
    else:
        match_end_minute[mid] = 90.0

# For matches where no Half End was found, assume 90 min
# Assign end minutes to players with no end recorded
# Also fallback start to 0 if never found in Starting XI/Player On
total_minutes_per_player = defaultdict(float)

for (pid, mid), pm in player_match.items():
    start = pm['start'] if pm['start'] is not None else 0.0
    end = pm['end'] if pm['end'] is not None else match_end_minute.get(mid, 90.0)
    minutes = max(0.0, end - start)
    total_minutes_per_player[pid] += minutes

print(f"  Jogadores com minutos calculados: {len(total_minutes_per_player)}")

# ---------------------------------------------------------------------------
# Pass 2: Aggregate event stats per player (same logic as before)
# ---------------------------------------------------------------------------
print("Pass 2: aggregating stats...")

stats = defaultdict(lambda: {
    'player': '', 'player_id': '', 'team': set(), 'position': set(), 'matches': set(),
    # Passes
    'passes': 0, 'passes_complete': 0, 'passes_incomplete': 0,
    'pass_key_passes': 0, 'pass_goal_assists': 0, 'pass_crosses': 0,
    'pass_through_balls': 0, 'pass_switches': 0, 'pass_length_total': 0.0,
    # Shots
    'shots': 0, 'goals': 0, 'shots_on_target': 0, 'shots_off_target': 0,
    'shots_blocked': 0, 'xg': 0.0,
    # Dribbles
    'dribbles': 0, 'dribbles_complete': 0, 'dribbles_incomplete': 0,
    # Duels
    'duels': 0, 'duels_won': 0, 'duels_lost': 0,
    # Fouls
    'fouls_committed': 0, 'fouls_won': 0,
    'yellow_cards': 0, 'red_cards': 0,
    # Goalkeeper
    'gk_shots_faced': 0, 'gk_saves': 0, 'gk_goals_conceded': 0,
    # Actions
    'carries': 0, 'pressures': 0, 'counterpresses': 0,
    'ball_recoveries': 0, 'clearances': 0, 'clearances_aerial': 0,
    'blocks': 0, 'interceptions': 0, 'interceptions_won': 0,
    'miscontrols': 0, 'dispossessed': 0,
    'under_pressure_events': 0,
})

with open('data/raw/laliga_events.csv', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for row in reader:
        if row.get('match_id', '').strip() not in valid_match_ids:
            continue
        pid = row.get('player_id', '').strip()
        pname = row.get('player', '').strip()
        if not pid or not pname:
            continue

        s = stats[pid]
        s['player'] = pname
        s['player_id'] = pid
        s['team'].add(row.get('team', '').strip())
        pos = row.get('position', '').strip()
        if pos:
            s['position'].add(pos)
        mid = row.get('match_id', '').strip()
        if mid:
            s['matches'].add(mid)

        t = row.get('type', '').strip()
        if row.get('under_pressure', '').strip() == 'True':
            s['under_pressure_events'] += 1
        if row.get('counterpress', '').strip() == 'True':
            s['counterpresses'] += 1

        if t == 'Pass':
            s['passes'] += 1
            outcome = row.get('pass_outcome', '').strip()
            if not outcome:
                s['passes_complete'] += 1
            else:
                s['passes_incomplete'] += 1
            if row.get('pass_shot_assist', '').strip() == 'True':
                s['pass_key_passes'] += 1
            if row.get('pass_goal_assist', '').strip() == 'True':
                s['pass_goal_assists'] += 1
            if row.get('pass_cross', '').strip() == 'True':
                s['pass_crosses'] += 1
            if row.get('pass_through_ball', '').strip() == 'True':
                s['pass_through_balls'] += 1
            if row.get('pass_switch', '').strip() == 'True':
                s['pass_switches'] += 1
            try:
                s['pass_length_total'] += float(row.get('pass_length', '0') or 0)
            except Exception:
                pass

        elif t == 'Shot':
            s['shots'] += 1
            outcome = row.get('shot_outcome', '').strip()
            if outcome == 'Goal':
                s['goals'] += 1
                s['shots_on_target'] += 1
            elif outcome == 'Saved':
                s['shots_on_target'] += 1
            elif outcome in ('Off T', 'Wayward'):
                s['shots_off_target'] += 1
            elif outcome == 'Blocked':
                s['shots_blocked'] += 1
            try:
                s['xg'] += float(row.get('shot_statsbomb_xg', '0') or 0)
            except Exception:
                pass

        elif t == 'Dribble':
            s['dribbles'] += 1
            if row.get('dribble_outcome', '').strip() == 'Complete':
                s['dribbles_complete'] += 1
            else:
                s['dribbles_incomplete'] += 1

        elif t == 'Duel':
            s['duels'] += 1
            outcome = row.get('duel_outcome', '').strip()
            if 'Won' in outcome or 'Success' in outcome:
                s['duels_won'] += 1
            elif 'Lost' in outcome:
                s['duels_lost'] += 1

        elif t == 'Foul Committed':
            s['fouls_committed'] += 1
            card = row.get('foul_committed_card', '').strip()
            if 'Yellow' in card:
                s['yellow_cards'] += 1
            elif 'Red' in card:
                s['red_cards'] += 1

        elif t == 'Foul Won':
            s['fouls_won'] += 1

        elif t == 'Bad Behaviour':
            card = row.get('bad_behaviour_card', '').strip()
            if 'Yellow' in card:
                s['yellow_cards'] += 1
            elif 'Red' in card:
                s['red_cards'] += 1

        elif t == 'Goal Keeper':
            gk_type = row.get('goalkeeper_type', '').strip()
            if gk_type == 'Shot Faced':
                s['gk_shots_faced'] += 1
            outcome = row.get('goalkeeper_outcome', '').strip()
            if 'Saved' in outcome or 'Touched Out' in outcome:
                s['gk_saves'] += 1
            elif outcome == 'Goal Conceded':
                s['gk_goals_conceded'] += 1

        elif t == 'Carry':
            s['carries'] += 1

        elif t == 'Pressure':
            s['pressures'] += 1

        elif t == 'Ball Recovery':
            s['ball_recoveries'] += 1

        elif t == 'Clearance':
            s['clearances'] += 1
            if row.get('clearance_aerial_won', '').strip() == 'True':
                s['clearances_aerial'] += 1

        elif t == 'Block':
            s['blocks'] += 1

        elif t == 'Interception':
            s['interceptions'] += 1
            outcome = row.get('interception_outcome', '').strip()
            if 'Won' in outcome or 'Success' in outcome:
                s['interceptions_won'] += 1

        elif t == 'Miscontrol':
            s['miscontrols'] += 1

        elif t == 'Dispossessed':
            s['dispossessed'] += 1

# ---------------------------------------------------------------------------
# Write output
# ---------------------------------------------------------------------------

def per90(value, minutes):
    if minutes and minutes > 0:
        return round(value / minutes * 90, 3)
    return 0.0

fieldnames = [
    'player_id', 'player', 'team', 'positions', 'matches_played',
    'total_minutes_played', 'low_minutes',
    # Absolutos
    'passes', 'passes_complete', 'passes_incomplete', 'pass_completion_pct',
    'pass_key_passes', 'pass_goal_assists', 'pass_crosses', 'pass_through_balls',
    'pass_switches', 'pass_avg_length',
    'shots', 'goals', 'shots_on_target', 'shots_off_target', 'shots_blocked',
    'xg', 'xg_per_shot',
    'dribbles', 'dribbles_complete', 'dribbles_incomplete', 'dribble_success_pct',
    'duels', 'duels_won', 'duels_lost',
    'fouls_committed', 'fouls_won', 'yellow_cards', 'red_cards',
    'gk_shots_faced', 'gk_saves', 'gk_goals_conceded', 'gk_save_pct',
    'carries', 'pressures', 'counterpresses', 'ball_recoveries',
    'clearances', 'clearances_aerial', 'blocks', 'interceptions', 'interceptions_won',
    'miscontrols', 'dispossessed', 'under_pressure_events',
    # Per 90
    'goals_per90', 'xg_per90', 'shots_per90', 'shots_on_target_per90',
    'passes_per90', 'pass_key_passes_per90', 'assists_per90',
    'pass_crosses_per90', 'pass_through_balls_per90',
    'dribbles_per90', 'carries_per90',
    'pressures_per90', 'counterpresses_per90',
    'ball_recoveries_per90', 'clearances_per90', 'blocks_per90',
    'interceptions_per90', 'duels_per90',
    'fouls_committed_per90', 'fouls_won_per90',
    'miscontrols_per90', 'dispossessed_per90',
    'under_pressure_events_per90',
    'gk_shots_faced_per90', 'gk_goals_conceded_per90',
]

print("Writing laliga_player_stats.csv...")
with open('data/processed/laliga_player_stats.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for pid, s in sorted(stats.items(), key=lambda x: x[1]['player']):
        matches = len(s['matches'])
        passes = s['passes']
        pass_pct = round(s['passes_complete'] / passes * 100, 1) if passes else 0
        avg_len = round(s['pass_length_total'] / passes, 1) if passes else 0
        shots = s['shots']
        xg_per = round(s['xg'] / shots, 3) if shots else 0
        dribbles = s['dribbles']
        drib_pct = round(s['dribbles_complete'] / dribbles * 100, 1) if dribbles else 0
        gk_faced = s['gk_shots_faced']
        gk_save_pct = round(s['gk_saves'] / gk_faced * 100, 1) if gk_faced else 0
        mins = round(total_minutes_per_player.get(pid, 0.0), 1)
        low_minutes = mins < 90

        writer.writerow({
            'player_id': s['player_id'],
            'player': s['player'],
            'team': ' / '.join(sorted(s['team'])),
            'positions': ' / '.join(sorted(s['position'])),
            'matches_played': matches,
            'total_minutes_played': mins,
            'low_minutes': low_minutes,
            # Absolutos
            'passes': passes,
            'passes_complete': s['passes_complete'],
            'passes_incomplete': s['passes_incomplete'],
            'pass_completion_pct': pass_pct,
            'pass_key_passes': s['pass_key_passes'],
            'pass_goal_assists': s['pass_goal_assists'],
            'pass_crosses': s['pass_crosses'],
            'pass_through_balls': s['pass_through_balls'],
            'pass_switches': s['pass_switches'],
            'pass_avg_length': avg_len,
            'shots': shots,
            'goals': s['goals'],
            'shots_on_target': s['shots_on_target'],
            'shots_off_target': s['shots_off_target'],
            'shots_blocked': s['shots_blocked'],
            'xg': round(s['xg'], 3),
            'xg_per_shot': xg_per,
            'dribbles': dribbles,
            'dribbles_complete': s['dribbles_complete'],
            'dribbles_incomplete': s['dribbles_incomplete'],
            'dribble_success_pct': drib_pct,
            'duels': s['duels'],
            'duels_won': s['duels_won'],
            'duels_lost': s['duels_lost'],
            'fouls_committed': s['fouls_committed'],
            'fouls_won': s['fouls_won'],
            'yellow_cards': s['yellow_cards'],
            'red_cards': s['red_cards'],
            'gk_shots_faced': gk_faced,
            'gk_saves': s['gk_saves'],
            'gk_goals_conceded': s['gk_goals_conceded'],
            'gk_save_pct': gk_save_pct,
            'carries': s['carries'],
            'pressures': s['pressures'],
            'counterpresses': s['counterpresses'],
            'ball_recoveries': s['ball_recoveries'],
            'clearances': s['clearances'],
            'clearances_aerial': s['clearances_aerial'],
            'blocks': s['blocks'],
            'interceptions': s['interceptions'],
            'interceptions_won': s['interceptions_won'],
            'miscontrols': s['miscontrols'],
            'dispossessed': s['dispossessed'],
            'under_pressure_events': s['under_pressure_events'],
            # Per 90
            'goals_per90': per90(s['goals'], mins),
            'xg_per90': per90(s['xg'], mins),
            'shots_per90': per90(shots, mins),
            'shots_on_target_per90': per90(s['shots_on_target'], mins),
            'passes_per90': per90(passes, mins),
            'pass_key_passes_per90': per90(s['pass_key_passes'], mins),
            'assists_per90': per90(s['pass_goal_assists'], mins),
            'pass_crosses_per90': per90(s['pass_crosses'], mins),
            'pass_through_balls_per90': per90(s['pass_through_balls'], mins),
            'dribbles_per90': per90(dribbles, mins),
            'carries_per90': per90(s['carries'], mins),
            'pressures_per90': per90(s['pressures'], mins),
            'counterpresses_per90': per90(s['counterpresses'], mins),
            'ball_recoveries_per90': per90(s['ball_recoveries'], mins),
            'clearances_per90': per90(s['clearances'], mins),
            'blocks_per90': per90(s['blocks'], mins),
            'interceptions_per90': per90(s['interceptions'], mins),
            'duels_per90': per90(s['duels'], mins),
            'fouls_committed_per90': per90(s['fouls_committed'], mins),
            'fouls_won_per90': per90(s['fouls_won'], mins),
            'miscontrols_per90': per90(s['miscontrols'], mins),
            'dispossessed_per90': per90(s['dispossessed'], mins),
            'under_pressure_events_per90': per90(s['under_pressure_events'], mins),
            'gk_shots_faced_per90': per90(gk_faced, mins),
            'gk_goals_conceded_per90': per90(s['gk_goals_conceded'], mins),
        })

print(f"Concluido! Total de jogadores: {len(stats)}")
