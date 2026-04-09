"""
fetch_market_values.py
----------------------
Coleta valores de mercado históricos da La Liga via Transfermarkt (.com.br).

Cobre as temporadas 2015/16 a 2020/21 (onde o StatsBomb tem dados densos).
Para cada temporada: scraping de todos os clubes → elenco + valor de mercado.
Resultado: valor de mercado por jogador × temporada, com match fuzzy para
os player_ids do nosso dataset.

Saída:
    data/processed/player_market_values.csv
        player_id, player_name, tm_name, season, market_value_eur,
        team_tm, match_score

Uso:
    python fetch_market_values.py
"""

import re
import sys
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from rapidfuzz import fuzz
from rapidfuzz import process as fz_process

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

BASE_URL   = "https://www.transfermarkt.com.br"
SEASONS    = [2008, 2009, 2010, 2011, 2012, 2013, 2014,
              2015, 2016, 2017, 2018, 2019, 2020]   # ano inicial de cada temporada
DELAY_S    = 1.5
MATCH_THRESHOLD = 72     # score mínimo fuzzy (0–100)

OUTPUT_PATH = Path("data/processed/player_market_values.csv")

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) "
        "Gecko/20100101 Firefox/121.0"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Referer": "https://www.transfermarkt.com.br/",
})


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

def normalize(name: str) -> str:
    nfkd = unicodedata.normalize("NFD", str(name))
    return "".join(c for c in nfkd if unicodedata.category(c) != "Mn").lower().strip()


def parse_mv(text: str) -> float | None:
    """
    Converte string de valor do Transfermarkt .com.br para float em euros.
    Formatos encontrados: '€ 60.00 mi.'  '€ 750 mil'  '€ 1.50 mi.'
    O site usa ponto como separador decimal (estilo inglês), sem separador de milhar.
    """
    if not text:
        return None
    text = text.replace("\xa0", " ").strip()
    # Extrai número + sufixo (mi. = milhão, mil = milhares)
    m = re.search(r"([\d]+(?:\.\d+)?)\s*(mil\b|mi\.?|m\b|Th\.?|k\b)", text, re.I)
    if not m:
        return None
    valor  = float(m.group(1))   # ponto já é decimal — float() lê corretamente
    sufixo = m.group(2).lower().rstrip(".")
    if sufixo in ("mi", "m"):
        return valor * 1_000_000
    if sufixo in ("mil", "k", "th"):
        return valor * 1_000
    return None


def get_soup(url: str) -> BeautifulSoup | None:
    try:
        time.sleep(DELAY_S)
        r = SESSION.get(url, timeout=20)
        r.raise_for_status()
        return BeautifulSoup(r.content, "html.parser")
    except Exception as e:
        print(f"    [WARN] {e}")
        return None


# ---------------------------------------------------------------------------
# Scraping
# ---------------------------------------------------------------------------

def get_teams(season: int) -> list[dict]:
    """Retorna lista de clubes da La Liga numa temporada."""
    url  = f"{BASE_URL}/laliga/startseite/wettbewerb/ES1/saison_id/{season}"
    soup = get_soup(url)
    if soup is None:
        return []

    teams = []
    table = soup.find("table", class_="items")
    if not table:
        return []

    for row in table.find_all("tr", class_=["odd", "even"]):
        # Procura link para página de elenco (/kader/verein/) diretamente
        squad_link = None
        team_name  = None
        for a in row.find_all("a", href=True):
            href = a.get("href", "")
            if "/kader/verein/" in href:
                squad_link = href
            elif "/startseite/verein/" in href and a.get_text(strip=True):
                team_name = a.get_text(strip=True)
                # Converte startseite → kader com saison_id correto
                squad_link = re.sub(
                    r"/startseite/verein/(\d+).*",
                    rf"/kader/verein/\1/saison_id/{season}",
                    href,
                )

        if squad_link and team_name:
            # Garante saison_id correto na URL
            if "saison_id" not in squad_link:
                squad_link += f"/saison_id/{season}"
            teams.append({"name": team_name,
                          "squad_url": BASE_URL + squad_link})
    return teams


def get_squad(team_name: str, squad_url: str, season: int) -> list[dict]:
    """Extrai nome + valor de mercado dos jogadores do elenco."""
    soup = get_soup(squad_url)
    if soup is None:
        return []

    players = []
    table   = soup.find("table", class_="items")
    if not table:
        return []

    for row in table.find_all("tr", class_=["odd", "even"]):
        # Nome principal (primeira célula .hauptlink com <a>)
        name = None
        for nc in row.find_all("td", class_="hauptlink"):
            a = nc.find("a")
            if a and a.get_text(strip=True):
                name = a.get_text(strip=True)
                break
        if not name:
            continue

        # Valor de mercado (.rechts.hauptlink)
        mvc = row.find("td", class_="rechts hauptlink")
        mv  = parse_mv(mvc.get_text(strip=True) if mvc else "")

        players.append({
            "tm_name":          name,
            "team_tm":          team_name,
            "season":           f"{season}/{str(season+1)[-2:]}",
            "market_value_eur": mv,
        })
    return players


# ---------------------------------------------------------------------------
# Matching com o nosso dataset
# ---------------------------------------------------------------------------

def match_players(tm_records: list[dict], our_df: pd.DataFrame) -> pd.DataFrame:
    our = our_df.copy()
    our["norm"] = our["player"].apply(normalize)
    norm_to_id   = dict(zip(our["norm"], our["player_id"]))
    norm_to_name = dict(zip(our["norm"], our["player"]))
    choices = list(norm_to_id.keys())

    rows = []
    for rec in tm_records:
        q = normalize(rec["tm_name"])
        res = fz_process.extractOne(
            q, choices, scorer=fuzz.token_sort_ratio, score_cutoff=MATCH_THRESHOLD
        )
        if res is None:
            continue
        matched, score, _ = res
        rows.append({
            "player_id":        norm_to_id[matched],
            "player_name":      norm_to_name[matched],
            "tm_name":          rec["tm_name"],
            "team_tm":          rec["team_tm"],
            "season":           rec["season"],
            "market_value_eur": rec["market_value_eur"],
            "match_score":      score,
        })

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # Por player_id × season: mantém o match de maior confiança
    df = (df.sort_values("match_score", ascending=False)
            .drop_duplicates(subset=["player_id", "season"]))
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("  FETCH MARKET VALUES — Transfermarkt La Liga 2015-2021")
    print("=" * 65)

    our_df = pd.read_csv("data/processed/laliga_player_advanced_metrics.csv")
    our_df = our_df[["player_id", "player"]].drop_duplicates()
    print(f"\nNosso dataset: {len(our_df)} jogadores únicos.\n")

    all_records: list[dict] = []

    for season in SEASONS:
        label = f"{season}/{str(season+1)[-2:]}"
        print(f"── Temporada {label} ──────────────────────────────")

        teams = get_teams(season)
        if not teams:
            print(f"  [SKIP] sem times para {label}")
            continue
        print(f"  {len(teams)} clubes encontrados")

        for i, team in enumerate(teams, 1):
            players = get_squad(team["name"], team["squad_url"], season)
            all_records.extend(players)
            # progresso em linha para não poluir output
            print(f"  [{i:02d}/{len(teams)}] {team['name']:<35} {len(players)} jog.", end="\r")

        n_season = sum(1 for r in all_records if r["season"] == label)
        print(f"\n  Total acumulado até {label}: {len(all_records)} registros")

    print(f"\nTotal bruto coletado: {len(all_records)} registros")

    if not all_records:
        print("[ERRO] Nenhum dado coletado. Verifique conexão.")
        sys.exit(1)

    # Matching
    print("\nExecutando fuzzy matching com nosso dataset...")
    matched = match_players(all_records, our_df)
    print(f"  Registros matcheados: {len(matched)}")

    if matched.empty:
        print("[ERRO] Nenhum match encontrado.")
        sys.exit(1)

    # Estatísticas
    with_mv  = matched["market_value_eur"].notna().sum()
    n_unique = matched["player_id"].nunique()
    print(f"  Jogadores únicos matcheados: {n_unique}")
    print(f"  Registros com valor de mercado: {with_mv} ({100*with_mv/len(matched):.1f}%)")
    print(f"  Score médio de match: {matched['match_score'].mean():.1f}")

    # Salva
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    matched.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSalvo em: {OUTPUT_PATH}")

    # Preview top valores por temporada mais recente
    recente = matched[matched["season"] == "2020/21"]
    if recente.empty:
        recente = matched[matched["season"] == matched["season"].max()]
    top = (recente[recente["market_value_eur"].notna()]
           .sort_values("market_value_eur", ascending=False)
           .head(12))

    print(f"\nTop 12 valores ({recente['season'].iloc[0] if not recente.empty else 'última temporada'}):")
    for _, r in top.iterrows():
        mv_m = r["market_value_eur"] / 1_000_000
        print(f"  {r['player_name']:<32} {r['team_tm']:<26} €{mv_m:.1f}M")


if __name__ == "__main__":
    main()
