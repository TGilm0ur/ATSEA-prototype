"""Page style (CSS), the banner SVG and the Plotly theme.

Aim: an old oceanographic chart / scientific plate - flat, quiet, serif. No gradients, shadows, emoji or icons.
"""
import math

import numpy as np
import plotly.graph_objects as go
import streamlit as st

BG = '#DCEBF5'        # page: light sea blue
PANEL = '#EEF5FA'     # inputs, banner band
NAVY = '#1F4E79'
TEAL = '#3E7C8C'
RULE = '#9DB8CC'
GRID = '#D5E2EC'
TEXT = '#1B2A38'
FONT = '"Atkinson Hyperlegible", Verdana, sans-serif'


# --------------------------------------------------------------------------------------------------- banner
def _smooth(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _wave_path(y0, amp, lam, phase, width, height):
    pts = [(x, y0 + amp * math.sin(2 * math.pi * x / lam + phase)) for x in range(-50, width + 51, 8)]
    return 'M' + ' L'.join(f'{x},{y:.1f}' for x, y in pts) + f' L{width + 50},{height} L-50,{height} Z'


def mini_banner_html(title="ATSEA-60", width=1500, height=120):
    """Banner for the inner pages: the same still sea waves and a smaller title; no spectrum line, no subtitle."""
    layers = [('#CFE2EF', 84, 5, 360, 0.4), ('#B3D0E3', 94, 6, 300, 2.0),
              ('#93BBD6', 104, 6, 240, 4.1), ('#1F4E79', 114, 4, 180, 1.0)]
    water = ''.join(f'<path d="{_wave_path(*l[1:], width, height)}" fill="{l[0]}"/>' for l in layers)
    return f'''<div class="hero hero-mini"><svg viewBox="0 0 {width} {height}" preserveAspectRatio="xMinYMax slice"
 role="img" aria-label="{title}" xmlns="http://www.w3.org/2000/svg">
{water}
<text x="70" y="70" font-size="48" fill="{NAVY}" style="font-family:'Original Surfer',cursive">{title}</text></svg></div>'''


def hero_html(title="ATSEA-60", subtitle="Approximate and Temperature-variable Scaled-Empirical Anharmonic Model", tag="Model version 0.1", width=1500, height=215):
    """Start-page banner: still layered sea waves, the title, and ONE green line that starts as a wave on the left and
    smooths out into a PR branch that climbs to the title's height just to the right of it. Everything (title included)
    lives in one SVG so it scales together."""
    layers = [('#CFE2EF', 150, 8, 360, 0.4), ('#B3D0E3', 168, 9, 300, 2.0),
              ('#93BBD6', 184, 10, 240, 4.1), ('#1F4E79', 208, 5, 180, 1.0)]
    water = ''.join(f'<path d="{_wave_path(*l[1:], width, height)}" fill="{l[0]}"/>' for l in layers)

    GREEN = '#2F8F5B'
    base, top = 192.0, 66.0            # sea level of the line; peaks rise to the title's height
    c0, spacing = 1020.0, 60.0         # centre of the P/R gap; spacing of the rotational lines

    def window(x):                     # 1 inside the spectrum, 0 on open water (smooth both sides)
        return _smooth((x - 640) / 150) * (1 - _smooth((x - 1160) / 150))

    sigma = 17.0                       # each line is a Gaussian bump; neighbours overlap so the dips are round
    p_x = [c0 - spacing * k for k in range(1, 5)]                 # P lines (wide branch, lower)
    r_x = [c0 + spacing / 2 + spacing * i for i in range(3)]      # R lines (narrow branch, slightly taller), gap 1.5 spacings
    env_p = [(c0 - x) / 90.0 for x in p_x]
    env_r = [(x - c0) / 60.0 for x in r_x]
    h_p = [u * math.exp(1.0 - u) for u in env_p]
    h_r = [u * math.exp(1.0 - u) for u in env_r]

    def bumps(x, xs, hs):
        return sum(h * math.exp(-((x - xc) / sigma) ** 2 / 2) for xc, h in zip(xs, hs))

    # scale each branch so its tallest line reaches the target height (R: the title's height, P: a bit lower)
    k_p = 128.0 / max(bumps(x, p_x, h_p) for x in range(int(min(p_x)) - 5, int(max(p_x)) + 6))
    k_r = 152.0 / max(bumps(x, r_x, h_r) for x in range(int(min(r_x)) - 5, int(max(r_x)) + 6))

    def line_y(x):
        wave = 8 * math.sin(2 * math.pi * x / 170) * (1 - window(x))
        return base + wave - k_p * bumps(x, p_x, h_p) - k_r * bumps(x, r_x, h_r)

    def peak_top(k):
        x = c0 + k * spacing
        return x, line_y(x)

    d = 'M' + ' L'.join(f'{x},{line_y(x):.1f}' for x in range(-50, width + 51, 1))
    dots = ''.join(f'<circle cx="{x:.0f}" cy="{line_y(x):.1f}" r="6.5" fill="#FFFFFF" stroke="{GREEN}" stroke-width="3.5"/>'
                   for x in ([c0 - j * spacing for j in range(1, 10)] + [c0 + spacing / 2 + i * spacing for i in range(0, 8)]))

    return f'''<div class="hero"><svg viewBox="0 0 {width} {height}" preserveAspectRatio="xMinYMax slice" role="img"
 aria-label="{title}, {subtitle}" xmlns="http://www.w3.org/2000/svg">
{water}
<text x="70" y="96" font-size="78" fill="{NAVY}" style="font-family:'Original Surfer',cursive">{title}</text>
<text x="516" y="96" font-size="17" fill="#2F4558" style="font-family:'Atkinson Hyperlegible',sans-serif">{tag}</text>
<text x="74" y="128" font-size="17" fill="#2F4558" style="font-family:'Atkinson Hyperlegible',sans-serif">{subtitle}</text>
<defs><linearGradient id="fg" gradientUnits="userSpaceOnUse" x1="120" y1="0" x2="440" y2="0">
<stop offset="0" stop-color="#000"/><stop offset="1" stop-color="#fff"/></linearGradient>
<mask id="fade" maskUnits="userSpaceOnUse" x="-50" y="0" width="{width + 100}" height="{height}">
<rect x="-50" y="0" width="{width + 100}" height="{height}" fill="url(#fg)"/></mask></defs>
<g mask="url(#fade)"><path d="{d}" fill="none" stroke="{GREEN}" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
{dots}</g></svg></div>'''


CSS = f'''
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Original+Surfer&display=swap');
html {{ font-size: 18px; }}
html, body, [class*="css"], .stApp, .stMarkdown, p, label, li, input, textarea, button {{
    font-family: "Atkinson Hyperlegible", Verdana, sans-serif;
    color: {TEXT};
}}
h1, h2, h3, h4 {{ font-family: "Atkinson Hyperlegible", Verdana, sans-serif !important; font-weight: 700; letter-spacing: normal;
    color: {TEXT}; }}
.stApp {{ background: {BG}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"], [data-testid="stDecoration"], footer {{ display: none; }}
.block-container {{ padding-top: 1.2rem; padding-bottom: 3rem; max-width: 820px; }}
.hero {{ position: relative; background: {PANEL}; height: max(205px, 14.333vw); overflow: hidden; border-bottom: 1px solid {RULE};
    width: 100vw; margin: -1rem 0 1.2rem calc(50% - 50vw); }}
.hero.hero-mini {{ height: max(115px, 8vw); }}
.hero svg {{ position: absolute; inset: 0; width: 100%; height: 100%; display: block; }}
.prototype-badge {{ position: absolute; top: 0.8rem; right: 1.4rem; z-index: 10; color: #8B0000; font-weight: 700;
    font-size: 1.6rem; letter-spacing: 0.05em; pointer-events: none; }}
.stApp {{ overflow-x: hidden; }}
hr {{ border: 0; border-top: 1px solid {RULE}; margin: 1.6rem 0; }}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
    background: {NAVY}; color: #FFFFFF; border: 1px solid {NAVY}; border-radius: 3px; box-shadow: none;
    font-family: 'Atkinson Hyperlegible', sans-serif; padding: 0.35rem 1.1rem; }}
.stButton > button p, .stDownloadButton > button p, .stFormSubmitButton > button p {{ color: #FFFFFF; }}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {{
    background: #163A5C; border-color: #163A5C; color: #FFFFFF; }}
.stButton > button:disabled {{ background: #8FA9BD; border-color: #8FA9BD; color: #FFFFFF; }}
div[data-baseweb="input"], div[data-baseweb="select"] > div, div[data-baseweb="base-input"] {{
    border-radius: 3px !important; background: {PANEL}; }}
[data-testid="stNumberInput"] button {{ border-radius: 0; background: {PANEL}; border-color: {RULE}; }}
[data-testid="stNumberInput"] .stTooltipHoverTarget button {{ background: transparent; border: none; }}
.small {{ font-size: 0.88rem; color: #45586A; }}
.adjust {{ font-weight: 700; margin: 0.6rem 0 0.2rem 0; }}
.count-box {{ width: fit-content; margin: 0.4rem auto 0.6rem auto; background: #FFFFFF; border-radius: 0.4rem;
             padding: 0.45rem 1.1rem; font-size: 1.1rem; box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08); }}
.note {{ font-size: 0.9rem; color: #5A3E1B; }}
.footer {{ font-size: 0.85rem; color: #45586A; border-top: 1px solid {RULE}; margin-top: 2.2rem; padding-top: 0.7rem; }}
a, a:visited {{ color: {NAVY}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {RULE}; }}
</style>
'''


# [PROTOTYPE] label: drawn inside the banner of every page (start-page hero and inner-page banner), top-right,
# above the banner's artwork.
PROTOTYPE_BADGE = '<div class="prototype-badge">[PROTOTYPE]</div>'


def _with_badge(banner_html):
    """Put the [PROTOTYPE] label inside a banner's <div class="hero ..."> (straight after its opening tag)."""
    head, sep, rest = banner_html.partition('>')
    return head + sep + PROTOTYPE_BADGE + rest


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


_TOP = '<style>.block-container { padding-top: 0; }</style>'


def show_hero():
    """Start page: full banner (title, subtitle, waves and the P/R-branch line), flush with the top of the page."""
    st.markdown(_TOP + _with_badge(hero_html()).replace('\n', ' '), unsafe_allow_html=True)


def show_banner():
    """Inner pages: small banner with only the title and the waves, flush with the top of the page."""
    st.markdown(_TOP + _with_badge(mini_banner_html()).replace('\n', ' '), unsafe_allow_html=True)   # one line: markdown must not split the SVG


# --------------------------------------------------------------------------------------------------- plotly
_UM_TICKS = [1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 50, 100]
PLOT_CONFIG = {'displaylogo': False, 'displayModeBar': 'hover',
               'modeBarButtonsToRemove': ['select2d', 'lasso2d']}


def cross_section_figure(x, y, x_range, shade=None, height=420, title=None):
    """Navy line, no fill, white plot area; wavenumber (cm-1) bottom, wavelength (um) top; optional pale shading of a
    searched range given as (lo_cm, hi_cm)."""
    x = np.asarray(x); y = np.asarray(y)
    lo, hi = x_range
    m = (x >= lo) & (x <= hi)
    ymax = float(y[m].max()) if m.any() and y[m].max() > 0 else float(y.max() or 1.0)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode='lines', line=dict(color=NAVY, width=1.5), name='model_cK',
                             customdata=1e4 / x, showlegend=False,
                             hovertemplate=('wavenumber %{x:.0f} cm⁻¹<br>wavelength %{customdata:.3f} µm'
                                            '<br>cross section %{y:.3e} cm² molecule⁻¹<extra></extra>')))
    # invisible trace so that the secondary (top) axis is drawn
    fig.add_trace(go.Scatter(x=[x.min(), x.max()], y=[0, 0], xaxis='x2', mode='markers', marker=dict(opacity=0),
                             hoverinfo='skip', showlegend=False))
    tickvals = [1e4 / u for u in _UM_TICKS]
    ticktext = [f'{u:g}' for u in _UM_TICKS]
    if shade:
        fig.add_vrect(x0=shade[0], x1=shade[1], fillcolor=TEAL, opacity=0.12, line_width=0, layer='below')
    axis_common = dict(showline=True, linecolor=TEXT, linewidth=1, ticks='outside', tickcolor=TEXT)
    fig.update_layout(
        height=height, margin=dict(l=110, r=25, t=70 if not title else 80, b=55),
        paper_bgcolor=BG, plot_bgcolor='#FFFFFF', font=dict(family=FONT, color=TEXT, size=13),
        title=dict(text=title, x=0.01, font=dict(size=14)) if title else None,
        xaxis=dict(title='Wavenumber (cm⁻¹)', range=[lo, hi], gridcolor=GRID, zeroline=False, **axis_common),
        xaxis2=dict(title='Wavelength (µm)', overlaying='x', side='top', matches='x', tickmode='array',
                    tickvals=tickvals, ticktext=ticktext, showgrid=False, zeroline=False, **axis_common),
        yaxis=dict(title='Cross section (cm² molecule⁻¹)', range=[0, ymax * 1.08], gridcolor=GRID,
                   zeroline=False, exponentformat='power', showexponent='all', **axis_common),
        hovermode='x', hoverlabel=dict(font_family=FONT, bgcolor='#FFFFFF'))
    return fig
