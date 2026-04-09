"""
find_undervalued_talents.py

Identifica talentos subvalorizados na La Liga usando métricas avançadas.

Lógica de subvalorização:
  Um jogador é considerado subvalorizado quando apresenta alto desempenho
  relativo à sua exposição (minutos jogados) e ao prestígio do clube.
  Jogadores em grandes clubes (Barcelona, Real Madrid, Atlético Madrid)
  são considerados "valorizados" por padrão e recebem um fator
  de penalização no score de subvalorização.

Score de subvalorização = performance_percentile × club_factor
  - performance_percentile: onde o jogador está dentro da sua posição (0–1)
  - club_factor: premia quem performa bem em clubes menores
  Nota: todas as métricas são per 90 minutos, logo minutos jogados não
  afeta o score — jogadores já estão normalizados por exposição.
"""
import csv
from collections import defaultdict

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MIN_MINUTES = 300          # mínimo de minutos para ser considerado
MAX_AGE = 23               # idade máxima para ranking de jovens talentos
ELITE_CLUBS = {
    'Barcelona', 'Real Madrid', 'Atlético Madrid',
}
ELITE_PENALTY = 0.65       # fator aplicado a jogadores de clubes elite

# ---------------------------------------------------------------------------
# Load age data
# ---------------------------------------------------------------------------
age_lookup = {}   # player_id (int) -> age_at_last_season (int)
birth_lookup = {} # player_id (int) -> birth_year (int)
with open('data/processed/player_birth_years.csv', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        try:
            pid = int(float(r['player_id']))
            age_lookup[pid]   = int(float(r['age_at_last_season'])) if r['age_at_last_season'] else None
            birth_lookup[pid] = int(float(r['birth_year']))         if r['birth_year']         else None
        except (ValueError, KeyError):
            pass

def get_age(r):
    try:
        return age_lookup.get(int(float(r['player_id'])))
    except (ValueError, TypeError):
        return None

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with open('data/processed/laliga_player_advanced_metrics.csv', encoding='utf-8') as f:
    all_rows = list(csv.DictReader(f))

# Filtra jogadores com minutos suficientes
rows = [r for r in all_rows if float(r['total_minutes_played']) >= MIN_MINUTES]
print(f"Jogadores com >= {MIN_MINUTES} min: {len(rows)}")

young_pids = {int(float(r['player_id'])) for r in rows
              if get_age(r) is not None and get_age(r) <= MAX_AGE}
print(f"Jogadores com <= {MAX_AGE} anos  : {len(young_pids)}")

# ---------------------------------------------------------------------------
# Compute performance percentile within position category
# ---------------------------------------------------------------------------
categories = set(r['position_category'] for r in rows)

# Para cada categoria, ranqueia por overall_score
cat_scores = defaultdict(list)
for r in rows:
    cat_scores[r['position_category']].append(float(r['overall_score']))

def percentile_rank(value, sorted_values):
    """Retorna percentil do valor na lista (0–1)."""
    n = len(sorted_values)
    rank = sum(1 for v in sorted_values if v <= value)
    return rank / n

cat_sorted = {cat: sorted(scores) for cat, scores in cat_scores.items()}

# ---------------------------------------------------------------------------
# Compute undervalued score
# ---------------------------------------------------------------------------
def is_elite_club(team_str):
    for club in team_str.split(' / '):
        if club.strip() in ELITE_CLUBS:
            return True
    return False

records = []
for r in rows:
    cat = r['position_category']
    overall = float(r['overall_score'])

    # 1. Percentil de performance dentro da categoria
    perf_pct = percentile_rank(overall, cat_sorted[cat])

    # 2. Exposure bonus removido: métricas já são per 90 min, todos igualados
    exposure_bonus = 1.0

    # 3. Club factor
    club_factor = ELITE_PENALTY if is_elite_club(r['team']) else 1.0

    # Score final de subvalorização
    undervalued_score = round(perf_pct * club_factor, 4)

    pid = int(float(r['player_id']))
    records.append({
        **r,
        'performance_percentile': round(perf_pct, 4),
        'exposure_bonus': exposure_bonus,
        'club_factor': club_factor,
        'undervalued_score': undervalued_score,
        'is_elite_club': is_elite_club(r['team']),
        'birth_year': birth_lookup.get(pid, ''),
        'age_at_last_season': age_lookup.get(pid, ''),
    })

# Ordena por undervalued_score decrescente
records.sort(key=lambda r: r['undervalued_score'], reverse=True)

# ---------------------------------------------------------------------------
# Write CSV
# ---------------------------------------------------------------------------
base_fields = list(all_rows[0].keys())
extra_fields = ['performance_percentile', 'exposure_bonus', 'club_factor',
                'undervalued_score', 'is_elite_club', 'birth_year', 'age_at_last_season']
fieldnames = base_fields + extra_fields

with open('outputs/laliga_undervalued_talents.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader()
    for r in records:
        writer.writerow(r)

print(f"Arquivo laliga_undervalued_talents.csv gerado com {len(records)} jogadores.")

# ---------------------------------------------------------------------------
# Print top results per category
# ---------------------------------------------------------------------------
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print("\n" + "="*70)
print(f"TOP TALENTOS SUBVALORIZADOS POR POSIÇÃO (idade <= {MAX_AGE})")
print("="*70)

non_elite_top = [r for r in records
                 if not r['is_elite_club']
                 and r['age_at_last_season'] not in ('', None)
                 and int(r['age_at_last_season']) <= MAX_AGE]

for cat in ['forward', 'attacking_mid', 'midfielder', 'defender', 'goalkeeper']:
    cat_top = [r for r in non_elite_top if r['position_category'] == cat][:5]
    if not cat_top:
        continue
    label = {
        'forward': 'ATACANTES',
        'attacking_mid': 'MEIAS OFENSIVOS / PONTAS',
        'midfielder': 'MEIO-CAMPISTAS',
        'defender': 'DEFENSORES',
        'goalkeeper': 'GOLEIROS',
    }[cat]
    print(f"\n--- {label} ---")
    print(f"  {'Jogador':<35} {'Clube':<25} {'Min':>6} {'Perf%':>6} {'Gols/90':>8} {'xG/90':>7} {'Und.Score':>10}")
    print(f"  {'-'*35} {'-'*25} {'-'*6} {'-'*6} {'-'*8} {'-'*7} {'-'*10}")
    for r in cat_top:
        name = r['player'][:34]
        team = r['team'][:24]
        mins = int(float(r['total_minutes_played']))
        perf = f"{float(r['performance_percentile'])*100:.1f}%"
        g90 = r['goals_per90']
        x90 = r['xg_per90']
        us = r['undervalued_score']
        print(f"  {name:<35} {team:<25} {mins:>6} {perf:>6} {g90:>8} {x90:>7} {us:>10}")

print("\n" + "="*70)
print(f"TOP 15 TALENTOS SUBVALORIZADOS GERAL (excluindo elite, idade <= {MAX_AGE})")
print("="*70)
print(f"\n  {'#':<3} {'Jogador':<35} {'Clube':<25} {'Posição':<20} {'Und.Score':>10} {'Perf%':>6}")
print(f"  {'-'*3} {'-'*35} {'-'*25} {'-'*20} {'-'*10} {'-'*6}")
for i, r in enumerate(non_elite_top[:15], 1):
    name = r['player'][:34]
    team = r['team'][:24]
    pos = r['positions'][:19]
    us = r['undervalued_score']
    perf = f"{float(r['performance_percentile'])*100:.1f}%"
    print(f"  {i:<3} {name:<35} {team:<25} {pos:<20} {us:>10} {perf:>6}")

print("\n" + "="*70)
print(f"TOP 10 FINALIZADORES EFICIENTES (xG Overperformance, idade <= {MAX_AGE})")
print("="*70)
efficient = sorted(
    [r for r in records
     if float(r['total_minutes_played']) >= 900
     and int(float(r.get('shots_per90', 0) or 0) * float(r['total_minutes_played']) / 90) >= 5
     and r['age_at_last_season'] not in ('', None)
     and int(r['age_at_last_season']) <= MAX_AGE],
    key=lambda r: float(r['xg_overperformance_norm']),
    reverse=True
)[:10]
print(f"\n  {'Jogador':<35} {'Clube':<25} {'Gols-xG':>8} {'Gols/90':>8} {'Conv%':>7}")
for r in efficient:
    name = r['player'][:34]
    team = r['team'][:24]
    over = r['xg_overperformance']
    g90 = r['goals_per90']
    conv = r['goal_conversion_rate']
    print(f"  {name:<35} {team:<25} {over:>8} {g90:>8} {conv:>7}%")
