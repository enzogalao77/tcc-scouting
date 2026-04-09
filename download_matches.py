


from statsbombpy import sb
import pandas as pd

# pegar temporadas da La Liga
seasons = sb.competitions()

laliga = seasons[seasons['competition_id'] == 11]

print(laliga[['competition_id','season_id','season_name']])

all_matches = []

for season in laliga['season_id']:

    print("Baixando temporada:", season)

    matches = sb.matches(competition_id=11, season_id=season)

    all_matches.append(matches)

matches_df = pd.concat(all_matches)

print("Total de partidas:", len(matches_df))

matches_df.to_csv("data/raw/laliga_matches.csv", index=False)

print("Arquivo salvo!")