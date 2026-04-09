"""
plot_xt_vs_score.py

Scatter: xT per90 vs overall_score
  - Tamanho do ponto: minutos jogados
  - Cor: categoria de posição
  - Labels: top jogadores jovens subvalorizados
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from adjustText import adjust_text

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MIN_MINUTES  = 300
MAX_AGE      = 23
ELITE_CLUBS  = {'Barcelona', 'Real Madrid', 'Atlético Madrid'}

COLORS = {
    'forward':       '#e63946',
    'attacking_mid': '#f4a261',
    'midfielder':    '#2a9d8f',
    'defender':      '#457b9d',
    'goalkeeper':    '#6d6875',
}

LABELS_PT = {
    'forward':       'Atacante',
    'attacking_mid': 'Meia Ofensivo / Ponta',
    'midfielder':    'Meio-Campista',
    'defender':      'Defensor',
    'goalkeeper':    'Goleiro',
}

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
adv = pd.read_csv('data/processed/laliga_player_advanced_metrics.csv')
uv  = pd.read_csv('outputs/laliga_undervalued_talents.csv')

# Merge birth year / age do CSV de talentos
age_cols = ['player_id', 'age_at_last_season', 'undervalued_score',
            'performance_percentile']
uv_slim = uv[age_cols].drop_duplicates('player_id')

df = adv.merge(uv_slim, on='player_id', how='left')
df = df[df['total_minutes_played'] >= MIN_MINUTES].copy()
df['xt_per90'] = pd.to_numeric(df['xt_per90'], errors='coerce').fillna(0).clip(lower=0)
df['overall_score'] = pd.to_numeric(df['overall_score'], errors='coerce')
df['age_at_last_season'] = pd.to_numeric(df['age_at_last_season'], errors='coerce')

def is_elite(team_str):
    if not isinstance(team_str, str):
        return False
    return any(c.strip() in ELITE_CLUBS for c in team_str.split(' / '))

df['is_elite'] = df['team'].apply(is_elite)
df['is_young'] = df['age_at_last_season'] <= MAX_AGE

# Normaliza minutos para tamanho do ponto (20–200)
min_m, max_m = df['total_minutes_played'].min(), df['total_minutes_played'].max()
df['dot_size'] = 20 + 180 * (df['total_minutes_played'] - min_m) / (max_m - min_m)

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 8))
fig.patch.set_facecolor('#0f1117')
ax.set_facecolor('#0f1117')

# Grid
ax.grid(color='#2a2a3a', linewidth=0.5, zorder=0)
ax.set_axisbelow(True)

# Quadrantes — linhas de referência (calculadas depois dos dados)
med_xt  = df['xt_per90'].median()
med_ovr = df['overall_score'].median()
ax.axvline(med_xt,  color='#444466', linewidth=0.8, linestyle='--', zorder=1)
ax.axhline(med_ovr, color='#444466', linewidth=0.8, linestyle='--', zorder=1)

# Plota todos os jogadores por posição
for cat, color in COLORS.items():
    sub = df[df['position_category'] == cat]
    ax.scatter(
        sub['xt_per90'], sub['overall_score'],
        s=sub['dot_size'], c=color, alpha=0.35,
        edgecolors='none', zorder=2, label=LABELS_PT[cat]
    )

# Destaque: jovens não-elite com undervalued_score alto
highlight = df[
    df['is_young'] &
    ~df['is_elite'] &
    df['undervalued_score'].notna() &
    (df['undervalued_score'] >= 0.50)
].copy()

for cat, color in COLORS.items():
    sub = highlight[highlight['position_category'] == cat]
    ax.scatter(
        sub['xt_per90'], sub['overall_score'],
        s=sub['dot_size'] * 1.3, c=color, alpha=0.95,
        edgecolors='white', linewidths=0.7, zorder=4
    )

# Labels nos destaques
texts = []
for _, row in highlight.iterrows():
    first_name = row['player'].split()[0] if isinstance(row['player'], str) else ''
    last_name  = row['player'].split()[-1] if isinstance(row['player'], str) else ''
    label = f"{first_name[0]}. {last_name}" if first_name != last_name else first_name
    t = ax.text(
        row['xt_per90'], row['overall_score'], label,
        fontsize=7.5, color='white', fontweight='bold', zorder=5
    )
    texts.append(t)

adjust_text(
    texts, ax=ax,
    arrowprops=dict(arrowstyle='-', color='#aaaaaa', lw=0.5),
    expand_points=(1.4, 1.6),
)

# ---------------------------------------------------------------------------
# Legenda de posições
# ---------------------------------------------------------------------------
pos_patches = [
    mpatches.Patch(color=c, label=LABELS_PT[k])
    for k, c in COLORS.items()
]
size_legend = [
    plt.scatter([], [], s=20,  color='gray', alpha=0.6, label='300 min'),
    plt.scatter([], [], s=110, color='gray', alpha=0.6, label='~1800 min'),
    plt.scatter([], [], s=200, color='gray', alpha=0.6, label='3600+ min'),
]

leg1 = ax.legend(
    handles=pos_patches, loc='upper left',
    fontsize=8, framealpha=0.15, labelcolor='white',
    title='Posição', title_fontsize=8,
    facecolor='#1a1a2e', edgecolor='#333355'
)
leg2 = ax.legend(
    handles=size_legend, loc='lower right',
    fontsize=8, framealpha=0.15, labelcolor='white',
    title='Minutos jogados', title_fontsize=8,
    facecolor='#1a1a2e', edgecolor='#333355'
)
ax.add_artist(leg1)

# Rótulos dos quadrantes
xt_max  = df['xt_per90'].max()
ovr_max = df['overall_score'].max()
ovr_min = df['overall_score'].min()

ax.text(med_xt + 0.002, ovr_max * 0.97,
        'mediana xT', color='#666688', fontsize=7, va='top')
ax.text(xt_max * 0.98, med_ovr + 0.01,
        'mediana score', color='#666688', fontsize=7, ha='right')

ax.text(xt_max * 0.75, ovr_max * 0.95,
        'Alto xT\nAlto Score', color='#88ff88', fontsize=8,
        ha='center', style='italic', alpha=0.75)
ax.text(xt_max * 0.75, ovr_min + 0.02,
        'Alto xT\nBaixo Score', color='#ffaa44', fontsize=8,
        ha='center', style='italic', alpha=0.60)

# ---------------------------------------------------------------------------
# Títulos e eixos
# ---------------------------------------------------------------------------
ax.set_xlabel('xT por 90 minutos  (Expected Threat)', color='#cccccc', fontsize=11)
ax.set_ylabel('Overall Score', color='#cccccc', fontsize=11)
ax.set_title(
    'Talentos Subvalorizados — xT vs Performance Global\n'
    r'$\bf{Destaque}$: jogadores ≤ 23 anos, fora de clubes elite, score ≥ 0.50',
    color='white', fontsize=13, pad=14
)

ax.tick_params(colors='#999999')
for spine in ax.spines.values():
    spine.set_edgecolor('#333355')

plt.tight_layout()
plt.savefig('outputs/plot_xt_vs_score.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print("Salvo em outputs/plot_xt_vs_score.png")
plt.show()
