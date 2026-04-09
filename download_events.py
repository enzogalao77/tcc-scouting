from statsbombpy import sb
import pandas as pd
import time

# carregar partidas
matches = pd.read_csv("data/raw/laliga_matches.csv")

all_events = []

for i, match_id in enumerate(matches["match_id"]):

    print(f"Baixando partida {i+1} / {len(matches)} | ID {match_id}")

    try:
        events = sb.events(match_id=match_id)
        all_events.append(events)

        # pausa pequena para não sobrecarregar
        time.sleep(1)

    except:
        print("Erro nessa partida, pulando...")

# juntar todos eventos
events_df = pd.concat(all_events)

# salvar
events_df.to_csv("data/raw/laliga_events.csv", index=False)

print("Download finalizado!")
print("Total de eventos:", len(events_df))

print(events_df["type"].value_counts())