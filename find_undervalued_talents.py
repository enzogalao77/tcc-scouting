"""
find_undervalued_talents.py  (v4.0)

Identifica talentos subvalorizados na La Liga usando o talent_score
da Camada 3 (TalentDetector) do pipeline de clustering.

Logica de subvalorizacao:
  undervalued_score = talent_score * club_factor

  talent_score: z-score intra-cluster nas KEY_FEATURES do arquetipo
    > +1.5 = talento raro   |  > +1.0 = destaque claro
    > +0.5 = acima da media |  0±0.5  = jogador medio

  club_factor: premia quem performa bem em clubes menores
    Jogadores em elite (Barcelona, Real Madrid, Atletico Madrid)
    recebem fator 0.65 — sao considerados "valorizados" por padrao.

  Todas as metricas sao per 90 min (exposicao ja normalizada).
"""
import sys
import csv
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MIN_MINUTES  = 300
MAX_AGE      = 23
ELITE_CLUBS  = {'Barcelona', 'Real Madrid', 'Atletico Madrid', 'Atlético Madrid'}
ELITE_PENALTY = 0.65

CLUSTER_ORDER = [
    'A1_Finalizador_Puro',
    'A2_9_Associativo',
    'A3_Ala_Finalizadora',
    'A4_Ala_Profundidade',
    'A5_Atacante_Transicao',
    'A6_10_Classico',
    'B1_Meia_Ruptura',
    'B2_Organizador_Classico',
    'B3_Box_to_Box',
    'B4_Meia_Shadow',
    'B5_Volante_Ancora',
    'B6_Pivo_Tecnico',
    'C1_Zagueiro_Saida',
    'C2_Zagueiro_Marcacao',
    'C3_Libero_Moderno',
    'C4_Lateral_Ofensivo',
    'C5_Lateral_Defensivo',
    'C6_Zagueiro_Cobertura',
    'GK_Defensor',
    'GK_Jogador',
    'GK_Baixa_Atividade',
]

# ---------------------------------------------------------------------------
# Carrega dados de idade
# ---------------------------------------------------------------------------
age_lookup   = {}
birth_lookup = {}
with open('data/processed/player_birth_years.csv', encoding='utf-8') as f:
    for r in csv.DictReader(f):
        try:
            pid = int(float(r['player_id']))
            age_lookup[pid]   = int(float(r['age_at_last_season'])) if r['age_at_last_season'] else None
            birth_lookup[pid] = int(float(r['birth_year']))         if r['birth_year']         else None
        except (ValueError, KeyError):
            pass

def get_age(pid):
    return age_lookup.get(pid)

# ---------------------------------------------------------------------------
# Carrega metricas avancadas
# ---------------------------------------------------------------------------
with open('data/processed/laliga_player_advanced_metrics.csv', encoding='utf-8') as f:
    all_rows = list(csv.DictReader(f))

metrics_by_pid = {}
for r in all_rows:
    try:
        pid = int(float(r['player_id']))
        metrics_by_pid[pid] = r
    except (ValueError, KeyError):
        pass

# ---------------------------------------------------------------------------
# Carrega clusters + talent_score (saida de cluster_players.py v4.0)
# ---------------------------------------------------------------------------
cluster_by_pid      = {}   # player_id -> cluster_nome
modulo_by_pid       = {}   # player_id -> modulo
talent_score_by_pid = {}   # player_id -> talent_score
talent_tier_by_pid  = {}   # player_id -> talent_tier

try:
    with open('outputs/players_clusters.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            try:
                pid = int(float(r['player_id']))
                cluster_by_pid[pid]      = r.get('cluster_nome', '')
                modulo_by_pid[pid]       = r.get('modulo', '')
                talent_score_by_pid[pid] = float(r['talent_score']) if r.get('talent_score') else 0.0
                talent_tier_by_pid[pid]  = r.get('talent_tier', '')
            except (ValueError, KeyError):
                pass
    print(f"Clusters carregados: {len(cluster_by_pid)} jogadores")
except FileNotFoundError:
    print("[AVISO] outputs/players_clusters.csv nao encontrado.")
    print("        Execute cluster_players.py primeiro.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Filtra jogadores com minutos suficientes e cluster atribuido
# ---------------------------------------------------------------------------
rows = [
    r for r in all_rows
    if float(r['total_minutes_played']) >= MIN_MINUTES
    and int(float(r['player_id'])) in cluster_by_pid
]
print(f"Jogadores com >= {MIN_MINUTES} min e cluster: {len(rows)}")

for r in rows:
    pid = int(float(r['player_id']))
    r['cluster_nome']  = cluster_by_pid.get(pid, '')
    r['modulo']        = modulo_by_pid.get(pid, '')
    r['talent_score']  = talent_score_by_pid.get(pid, 0.0)
    r['talent_tier']   = talent_tier_by_pid.get(pid, '')
    r['age']           = get_age(pid)
    r['birth_year']    = birth_lookup.get(pid, '')

young_count = sum(1 for r in rows if r['age'] is not None and r['age'] <= MAX_AGE)
print(f"Jogadores com <= {MAX_AGE} anos: {young_count}")

# ---------------------------------------------------------------------------
# Club factor
# ---------------------------------------------------------------------------
def is_elite_club(team_str):
    for club in str(team_str).split(' / '):
        if club.strip() in ELITE_CLUBS:
            return True
    return False

# ---------------------------------------------------------------------------
# Calcula undervalued_score = talent_score * club_factor
# ---------------------------------------------------------------------------
records = []
for r in rows:
    ts          = float(r['talent_score'])
    club_factor = ELITE_PENALTY if is_elite_club(r['team']) else 1.0
    undervalued_score = round(ts * club_factor, 4)

    pid = int(float(r['player_id']))
    records.append({
        **r,
        'club_factor':       club_factor,
        'undervalued_score': undervalued_score,
        'is_elite_club':     is_elite_club(r['team']),
        'birth_year':        birth_lookup.get(pid, ''),
        'age_at_last_season': age_lookup.get(pid, ''),
    })

records.sort(key=lambda r: r['undervalued_score'], reverse=True)

# ---------------------------------------------------------------------------
# Salva CSV completo
# ---------------------------------------------------------------------------
base_fields  = list(all_rows[0].keys())
extra_fields = [
    'cluster_nome', 'modulo', 'talent_score', 'talent_tier',
    'club_factor', 'undervalued_score', 'is_elite_club',
    'birth_year', 'age_at_last_season',
]
fieldnames = base_fields + extra_fields

with open('outputs/laliga_undervalued_talents.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
    writer.writeheader()
    for r in records:
        writer.writerow(r)

print(f"Arquivo laliga_undervalued_talents.csv gerado com {len(records)} jogadores.")

# ---------------------------------------------------------------------------
# Helper de impressao
# ---------------------------------------------------------------------------
def print_table_header():
    print(f"  {'Jogador':<35} {'Clube':<25} {'Min':>6} {'TalentScore':>12} {'Tier':<16} {'Und.Score':>10}")
    print(f"  {'-'*35} {'-'*25} {'-'*6} {'-'*12} {'-'*16} {'-'*10}")

def print_player_row(r):
    name  = str(r['player'])[:34]
    team  = str(r['team'])[:24]
    mins  = int(float(r['total_minutes_played']))
    ts    = float(r['talent_score'])
    tier  = str(r['talent_tier'])[:15]
    us    = r['undervalued_score']
    age   = r.get('age_at_last_season', '?')
    age_str = f"[{age}]" if age not in ('', None) else ''
    print(f"  {name:<35} {team:<25} {mins:>6} {ts:>12.4f} {tier:<16} {us:>10}  {age_str}")

# ---------------------------------------------------------------------------
# TOP POR CLUSTER (todos os jogadores, sem filtro de idade)
# ---------------------------------------------------------------------------
cluster_names_present = {r['cluster_nome'] for r in records}
clusters_presentes = [c for c in CLUSTER_ORDER if c in cluster_names_present]
for r in records:
    c = r['cluster_nome']
    if c not in CLUSTER_ORDER and c not in clusters_presentes:
        clusters_presentes.append(c)

nao_elite_todos = [r for r in records if not r['is_elite_club']]

print("\n" + "="*80)
print("RANKING POR CLUSTER — TODOS OS JOGADORES (excluindo elite)")
print("="*80)

for cluster in clusters_presentes:
    sub = [r for r in nao_elite_todos if r['cluster_nome'] == cluster][:5]
    if not sub:
        continue
    n_total = sum(1 for r in records if r['cluster_nome'] == cluster)
    print(f"\n--- {cluster} ({n_total} jogadores no cluster) ---")
    print_table_header()
    for r in sub:
        print_player_row(r)

# ---------------------------------------------------------------------------
# TOP POR CLUSTER — SO JOVENS
# ---------------------------------------------------------------------------
print("\n" + "="*80)
print(f"RANKING POR CLUSTER — JOVENS (idade <= {MAX_AGE}, excluindo elite)")
print("="*80)

nao_elite_jovens = [
    r for r in records
    if not r['is_elite_club']
    and r['age_at_last_season'] not in ('', None)
    and int(r['age_at_last_season']) <= MAX_AGE
]

algum = False
for cluster in clusters_presentes:
    sub = [r for r in nao_elite_jovens if r['cluster_nome'] == cluster][:5]
    if not sub:
        continue
    algum = True
    print(f"\n--- {cluster} ---")
    print_table_header()
    for r in sub:
        print_player_row(r)

if not algum:
    print("  (Nenhum jogador jovem encontrado nos clusters)")

# ---------------------------------------------------------------------------
# LISTA GERAL — TOP 20 (todos os jogadores)
# ---------------------------------------------------------------------------
print("\n" + "="*80)
print("TOP 20 GERAL — TODOS OS JOGADORES (excluindo elite)")
print("="*80)
print(f"\n  {'#':<3} {'Jogador':<35} {'Clube':<25} {'Cluster':<25} {'TalentScore':>12} {'Und.Score':>10}")
print(f"  {'-'*3} {'-'*35} {'-'*25} {'-'*25} {'-'*12} {'-'*10}")
for i, r in enumerate(nao_elite_todos[:20], 1):
    name    = str(r['player'])[:34]
    team    = str(r['team'])[:24]
    cluster = str(r['cluster_nome'])[:24]
    ts      = float(r['talent_score'])
    us      = r['undervalued_score']
    print(f"  {i:<3} {name:<35} {team:<25} {cluster:<25} {ts:>12.4f} {us:>10}")

# ---------------------------------------------------------------------------
# LISTA GERAL — TOP 20 JOVENS
# ---------------------------------------------------------------------------
print("\n" + "="*80)
print(f"TOP 20 GERAL — JOVENS (idade <= {MAX_AGE}, excluindo elite)")
print("="*80)
print(f"\n  {'#':<3} {'Jogador':<35} {'Clube':<25} {'Cluster':<25} {'Idade':>5} {'TalentScore':>12} {'Und.Score':>10}")
print(f"  {'-'*3} {'-'*35} {'-'*25} {'-'*25} {'-'*5} {'-'*12} {'-'*10}")
for i, r in enumerate(nao_elite_jovens[:20], 1):
    name    = str(r['player'])[:34]
    team    = str(r['team'])[:24]
    cluster = str(r['cluster_nome'])[:24]
    age     = r['age_at_last_season']
    ts      = float(r['talent_score'])
    us      = r['undervalued_score']
    print(f"  {i:<3} {name:<35} {team:<25} {cluster:<25} {age:>5} {ts:>12.4f} {us:>10}")

# ---------------------------------------------------------------------------
# TOP FINALIZADORES EFICIENTES (jovens, xG overperformance)
# ---------------------------------------------------------------------------
print("\n" + "="*80)
print(f"TOP 10 FINALIZADORES EFICIENTES — xG Overperformance (idade <= {MAX_AGE})")
print("="*80)

jovens_com_chutes = [
    r for r in records
    if float(r['total_minutes_played']) >= 900
    and r['age_at_last_season'] not in ('', None)
    and int(r['age_at_last_season']) <= MAX_AGE
    and int(float(r.get('shots_per90', 0) or 0) * float(r['total_minutes_played']) / 90) >= 5
]
jovens_com_chutes.sort(key=lambda r: float(r.get('xg_overperformance_norm', 0) or 0), reverse=True)

print(f"\n  {'Jogador':<35} {'Clube':<25} {'Cluster':<25} {'Gols-xG':>8} {'Gols/90':>8} {'Conv%':>7}")
print(f"  {'-'*35} {'-'*25} {'-'*25} {'-'*8} {'-'*8} {'-'*7}")
for r in jovens_com_chutes[:10]:
    name    = str(r['player'])[:34]
    team    = str(r['team'])[:24]
    cluster = str(r['cluster_nome'])[:24]
    over    = r['xg_overperformance']
    g90     = r['goals_per90']
    conv    = r['goal_conversion_rate']
    print(f"  {name:<35} {team:<25} {cluster:<25} {over:>8} {g90:>8} {conv:>7}%")
