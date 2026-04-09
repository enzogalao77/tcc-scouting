"""
fetch_birth_years.py

Busca anos de nascimento via Wikidata para jogadores do laliga_undervalued_talents.csv.
Estratégia multicamada:
  1. SPARQL com label em en/es/pt + skos:altLabel (nomes alternativos)
  2. wbsearchentities API (busca textual multilíngue) → verifica P106 + P569
  3. Cache persistido em player_birth_years.csv para re-execuções
"""
import csv, time, json, sys
import urllib.request, urllib.parse
from collections import defaultdict

DATA_RAW  = 'data/raw/'
DATA_PROC = 'data/processed/'
OUTPUTS   = 'outputs/'
SPARQL_URL = 'https://query.wikidata.org/sparql'
WD_API = 'https://www.wikidata.org/w/api.php'
HEADERS = {
    'User-Agent': 'TCC-talent-scout/1.0 (educational research)',
    'Accept': 'application/json',
}
SLEEP = 0.8  # segundos entre requests

def p(*args, **kwargs):
    kwargs.setdefault('flush', True)
    print(*args, **kwargs)

def http_get(url, timeout=15):
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None

# ---------------------------------------------------------------------------
# Estratégia 1 — SPARQL multilíngue com altLabel
# ---------------------------------------------------------------------------
def sparql_birth_year(name):
    """SPARQL: busca por label exato em en/es/pt/fr e altLabel."""
    escaped = name.replace('\\', '\\\\').replace('"', '\\"')
    query = f"""
SELECT ?birth WHERE {{
  ?p wdt:P106 wd:Q937857 .
  ?p wdt:P569 ?birth .
  {{
    {{ ?p rdfs:label "{escaped}"@en }}    UNION
    {{ ?p rdfs:label "{escaped}"@es }}    UNION
    {{ ?p rdfs:label "{escaped}"@pt }}    UNION
    {{ ?p rdfs:label "{escaped}"@fr }}    UNION
    {{ ?p rdfs:label "{escaped}"@ca }}    UNION
    {{ ?p skos:altLabel "{escaped}"@en }} UNION
    {{ ?p skos:altLabel "{escaped}"@es }} UNION
    {{ ?p skos:altLabel "{escaped}"@pt }}
  }}
}} LIMIT 1"""
    params = urllib.parse.urlencode({'query': query, 'format': 'json'})
    data = http_get(SPARQL_URL + '?' + params)
    if data:
        results = data.get('results', {}).get('bindings', [])
        if results:
            return int(results[0]['birth']['value'][:4])
    return None

# ---------------------------------------------------------------------------
# Estratégia 2 — wbsearchentities + verificar P106/P569
# ---------------------------------------------------------------------------
def wikidata_search_birth_year(name, lang='es'):
    """Busca textual no Wikidata, verifica se é jogador de futebol e retorna birth_year."""
    params = urllib.parse.urlencode({
        'action': 'wbsearchentities',
        'search': name,
        'language': lang,
        'type': 'item',
        'limit': 5,
        'format': 'json',
    })
    data = http_get(WD_API + '?' + params)
    if not data:
        return None
    for result in data.get('search', []):
        qid = result.get('id', '')
        if not qid:
            continue
        # Buscar claims do item
        params2 = urllib.parse.urlencode({
            'action': 'wbgetentities',
            'ids': qid,
            'props': 'claims',
            'format': 'json',
        })
        entity_data = http_get(WD_API + '?' + params2)
        time.sleep(0.3)
        if not entity_data:
            continue
        claims = entity_data.get('entities', {}).get(qid, {}).get('claims', {})
        # Verificar P106 (occupation) inclui Q937857 (association football player)
        occupations = [
            c.get('mainsnak', {}).get('datavalue', {}).get('value', {}).get('id', '')
            for c in claims.get('P106', [])
        ]
        if 'Q937857' not in occupations:
            continue
        # Pegar P569 (birth date)
        for c in claims.get('P569', []):
            raw = c.get('mainsnak', {}).get('datavalue', {}).get('value', {}).get('time', '')
            if raw:
                try:
                    return int(raw[1:5])
                except Exception:
                    pass
    return None

def short_name(full_name):
    parts = full_name.split()
    return (parts[0] + ' ' + parts[-1]) if len(parts) >= 2 else full_name

def mid_name(full_name):
    """Tenta primeiro nome + penúltimo sobrenome."""
    parts = full_name.split()
    if len(parts) >= 3:
        return parts[0] + ' ' + parts[-2]
    return None

# ---------------------------------------------------------------------------
# Carrega alvos
# ---------------------------------------------------------------------------
p("Carregando laliga_undervalued_talents.csv...")
with open(OUTPUTS + 'laliga_undervalued_talents.csv', encoding='utf-8') as f:
    talents = list(csv.DictReader(f))

target_pids = {r['player_id'] for r in talents}
pid_to_name = {r['player_id']: r['player'] for r in talents}
p(f"  {len(target_pids)} jogadores alvo.")

# ---------------------------------------------------------------------------
# Passo 1 — Mapear último ano de cada jogador
# ---------------------------------------------------------------------------
p("Mapeando último ano de La Liga por jogador...")
match_season_year = {}
with open(DATA_RAW + 'laliga_matches.csv', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        season = row['season'].strip()
        try:
            end_year = int(season.split('/')[1])
        except Exception:
            end_year = int(season[:4]) + 1
        match_season_year[row['match_id']] = end_year

player_last_year = {}
with open(DATA_RAW + 'laliga_events.csv', encoding='utf-8') as f:
    for row in csv.DictReader(f):
        pid = row.get('player_id', '').strip()
        if pid not in target_pids:
            continue
        mid = row.get('match_id', '').strip()
        if mid not in match_season_year:
            continue
        yr = match_season_year[mid]
        if pid not in player_last_year or yr > player_last_year[pid]:
            player_last_year[pid] = yr

p(f"  {len(player_last_year)} jogadores mapeados.")

# ---------------------------------------------------------------------------
# Carrega cache existente
# ---------------------------------------------------------------------------
cache = {}
try:
    with open(DATA_PROC + 'player_birth_years.csv', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            by = row.get('birth_year', '').strip()
            cache[row['player_id']] = int(by) if by else None
    already_found = sum(1 for v in cache.values() if v)
    p(f"  Cache: {len(cache)} entradas, {already_found} com birth_year.")
except FileNotFoundError:
    p("  Nenhum cache encontrado.")

# Apenas os que ainda estão como None
to_retry = [(pid, pid_to_name[pid]) for pid in target_pids if cache.get(pid) is None]
p(f"  {len(to_retry)} jogadores para retry (birth_year=None).")

# ---------------------------------------------------------------------------
# Busca multilíngue para os não encontrados
# ---------------------------------------------------------------------------
p(f"\nBuscando birth years (estratégias múltiplas)...")
found_new = 0

for i, (pid, name) in enumerate(to_retry):
    year = None

    # --- Estratégia 1: SPARQL multilíngue (nome completo) ---
    year = sparql_birth_year(name)
    time.sleep(SLEEP)

    # --- Estratégia 1b: SPARQL com nome curto ---
    if year is None:
        short = short_name(name)
        if short != name:
            year = sparql_birth_year(short)
            time.sleep(SLEEP)

    # --- Estratégia 1c: SPARQL com nome intermediário ---
    if year is None:
        mid = mid_name(name)
        if mid and mid != short_name(name):
            year = sparql_birth_year(mid)
            time.sleep(SLEEP)

    # --- Estratégia 2: wbsearchentities em espanhol ---
    if year is None:
        year = wikidata_search_birth_year(name, lang='es')
        time.sleep(SLEEP)

    # --- Estratégia 2b: wbsearchentities em português ---
    if year is None:
        year = wikidata_search_birth_year(name, lang='pt')
        time.sleep(SLEEP)

    # --- Estratégia 2c: wbsearchentities com nome curto em espanhol ---
    if year is None:
        year = wikidata_search_birth_year(short_name(name), lang='es')
        time.sleep(SLEEP)

    if year:
        found_new += 1

    cache[pid] = year

    if (i + 1) % 25 == 0 or (i + 1) == len(to_retry):
        total_found = sum(1 for v in cache.values() if v)
        p(f"  [{i+1}/{len(to_retry)}] novos: +{found_new} | total com birth_year: {total_found}/{len(target_pids)}")

p(f"\nBusca concluída: {found_new} novos birth years encontrados.")

# ---------------------------------------------------------------------------
# Salvar cache atualizado
# ---------------------------------------------------------------------------
p("Salvando player_birth_years.csv...")
with open(DATA_PROC + 'player_birth_years.csv', 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['player_id','player_name','birth_year','last_season_year','age_at_last_season'])
    writer.writeheader()
    for pid in sorted(target_pids, key=lambda x: pid_to_name.get(x, '')):
        by = cache.get(pid)
        last = player_last_year.get(pid)
        age = (last - by) if by and last else None
        writer.writerow({
            'player_id': pid,
            'player_name': pid_to_name.get(pid, ''),
            'birth_year': by if by else '',
            'last_season_year': last if last else '',
            'age_at_last_season': age if age is not None else '',
        })
