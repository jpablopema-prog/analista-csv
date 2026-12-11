"""
Gráficos del Analista de datos CSV: la app los hace con pandas y Matplotlib, no Gemini.

Cada función devuelve dos cosas:
- la ruta de un PNG con el gráfico;
- el código de Python que hace el mismo gráfico, para copiarlo en Colab con
  df = pd.read_csv("archivo.csv") y repetir el análisis sin la app.
"""
import tempfile

import matplotlib
matplotlib.use("Agg")                 # dibuja sin pantalla (servidor)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from reglas import frecuencia, numero

# Paleta categórica validada para daltonismo, siempre en este orden (el color sigue al grupo, no al puesto)
COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PRINCIPAL = COLORES[0]
TEXTO, TEXTO_SUAVE, REJILLA = "#191919", "#666666", "#e5e5e5"
DIVERGENTE = LinearSegmentedColormap.from_list("div", ["#f47230", "#efefef", "#257de0"])   # −1 · 0 · +1
MAX_CATEGORIAS = 12
MAX_PUNTOS = 3000

INICIO_CODIGO = ('import pandas as pd\nimport matplotlib.pyplot as plt\n\n'
                 'df = pd.read_csv("mis_datos.csv")   # cambiar por el nombre del archivo\n')


def _lienzo(titulo, ancho=7.5, alto=4.2):
    """Figura con estilo sobrio: rejilla suave, sin bordes arriba ni a la derecha."""
    fig, ax = plt.subplots(figsize=(ancho, alto))
    ax.set_title(titulo, loc="left", fontsize=12, color=TEXTO, pad=10)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_color("#bbbbbb")
    ax.tick_params(colors=TEXTO_SUAVE, labelsize=9)
    ax.grid(color=REJILLA, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _guardar(fig):
    archivo = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    fig.savefig(archivo.name, dpi=150, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return archivo.name


def _fechas(serie):
    return pd.to_datetime(serie, errors="coerce", format="mixed")


def _principales(serie, n=MAX_CATEGORIAS):
    """Las n categorías más frecuentes (para no dibujar cientos de barras)."""
    return list(serie.value_counts().head(n).index)


# ---------- Un gráfico por tipo ----------

def histograma(tabla, x):
    s = tabla[x].dropna()
    fig, ax = _lienzo(f"Distribución de {x}")
    ax.hist(s, bins=30, color=PRINCIPAL, edgecolor="white", linewidth=1)
    ax.axvline(s.median(), color=TEXTO, linestyle="--", linewidth=1.5)
    ax.annotate(f"mediana {numero(s.median())}", (s.median(), ax.get_ylim()[1] * 0.95), xytext=(6, 0),
                textcoords="offset points", color=TEXTO, fontsize=9, va="top")
    ax.set_xlabel(x, color=TEXTO_SUAVE)
    ax.set_ylabel("Número de filas", color=TEXTO_SUAVE)
    codigo = (f'df["{x}"].plot.hist(bins=30, edgecolor="white")\n'
              f'plt.axvline(df["{x}"].median(), color="black", linestyle="--")   # mediana\n'
              f'plt.title("Distribución de {x}")\nplt.xlabel("{x}")\nplt.show()')
    return _guardar(fig), codigo


def caja(tabla, x, grupo=None):
    if grupo:
        nombres = _principales(tabla[grupo])
        datos = [tabla.loc[tabla[grupo] == k, x].dropna() for k in nombres]
        titulo = f"{x} por {grupo}"
    else:
        nombres, datos, titulo = [x], [tabla[x].dropna()], f"Distribución de {x}"
    fig, ax = _lienzo(titulo)
    ax.boxplot(datos, tick_labels=[str(k) for k in nombres], patch_artist=True, widths=0.5,
               boxprops={"facecolor": "#cce3fd", "edgecolor": PRINCIPAL},
               medianprops={"color": TEXTO, "linewidth": 2}, whiskerprops={"color": PRINCIPAL},
               capprops={"color": PRINCIPAL}, flierprops={"marker": "o", "markersize": 3, "alpha": 0.4})
    ax.set_ylabel(x, color=TEXTO_SUAVE)
    ax.tick_params(axis="x", rotation=20 if len(nombres) > 4 else 0)
    if grupo:
        codigo = (f'df.boxplot(column="{x}", by="{grupo}", grid=False)\n'
                  f'plt.suptitle("")\nplt.title("{x} por {grupo}")\nplt.show()')
    else:
        codigo = f'df.boxplot(column="{x}", grid=False)\nplt.title("Distribución de {x}")\nplt.show()'
    return _guardar(fig), codigo


def barras(tabla, x, y=None):
    if y:
        valores = tabla.groupby(x)[y].mean().sort_values().tail(MAX_CATEGORIAS)
        titulo, eje = f"Promedio de {y} por {x}", f"Promedio de {y}"
        codigo = (f'df.groupby("{x}")["{y}"].mean().sort_values().plot.barh()\n'
                  f'plt.title("Promedio de {y} por {x}")\nplt.show()')
    else:
        valores = tabla[x].value_counts().head(MAX_CATEGORIAS).sort_values()
        titulo, eje = f"Filas por {x}", "Número de filas"
        codigo = f'df["{x}"].value_counts().sort_values().plot.barh()\nplt.title("Filas por {x}")\nplt.show()'
    fig, ax = _lienzo(titulo, alto=max(2.6, 0.45 * len(valores) + 1.2))
    barras_ = ax.barh([str(k) for k in valores.index], valores.values, color=PRINCIPAL, height=0.6)
    ax.bar_label(barras_, labels=[numero(v) for v in valores.values],
                 padding=4, fontsize=9, color=TEXTO)
    ax.set_xlabel(eje, color=TEXTO_SUAVE)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.12)          # espacio para las cifras
    return _guardar(fig), codigo


def dispersion(tabla, x, y, grupo=None):
    datos = tabla[[c for c in (x, y, grupo) if c]].dropna()
    if len(datos) > MAX_PUNTOS:
        datos = datos.sample(MAX_PUNTOS, random_state=0)
    fig, ax = _lienzo(f"{y} según {x}")
    if grupo:
        for color, k in zip(COLORES, _principales(datos[grupo], len(COLORES))):
            parte = datos[datos[grupo] == k]
            ax.scatter(parte[x], parte[y], s=14, alpha=0.6, color=color, label=str(k), edgecolors="none")
        ax.legend(title=grupo, fontsize=8, title_fontsize=9, frameon=False, loc="best")
        codigo = (f'for nombre, parte in df.groupby("{grupo}"):\n'
                  f'    plt.scatter(parte["{x}"], parte["{y}"], s=10, alpha=0.6, label=nombre)\n'
                  f'plt.legend(title="{grupo}")\n')
    else:
        ax.scatter(datos[x], datos[y], s=14, alpha=0.5, color=PRINCIPAL, edgecolors="none")
        codigo = f'plt.scatter(df["{x}"], df["{y}"], s=10, alpha=0.5)\n'
    ax.set_xlabel(x, color=TEXTO_SUAVE)
    ax.set_ylabel(y, color=TEXTO_SUAVE)
    codigo += f'plt.xlabel("{x}")\nplt.ylabel("{y}")\nplt.title("{y} según {x}")\nplt.show()'
    return _guardar(fig), codigo


# ---------- Eje de fecha y hora (meses en español, se adapta al rango) ----------
_MESES = {"Jan": "ene", "Feb": "feb", "Mar": "mar", "Apr": "abr", "May": "may", "Jun": "jun",
          "Jul": "jul", "Aug": "ago", "Sep": "sep", "Oct": "oct", "Nov": "nov", "Dec": "dic"}


def _es(texto):
    for en, es in _MESES.items():
        texto = texto.replace(en, es)
    return texto


class _FechasES(mdates.ConciseDateFormatter):
    """Etiquetas cortas que cambian con el zoom (año → mes → día → hora), con meses en español."""

    def format_ticks(self, values):
        return [_es(t) for t in super().format_ticks(values)]

    def get_offset(self):
        return _es(super().get_offset())


def _eje_fechas(ax, inicio, fin):
    """Ticks automáticos, línea tenue en cada medianoche y el rango completo sin márgenes."""
    localizador = mdates.AutoDateLocator(minticks=5, maxticks=10)
    ax.xaxis.set_major_locator(localizador)
    ax.xaxis.set_major_formatter(_FechasES(
        localizador,
        formats=["%Y", "%b", "%d %b", "%H:%M", "%H:%M", "%S.%f"],
        zero_formats=["", "%Y", "%d %b", "%d %b", "%H:%M", "%H:%M"],
        offset_formats=["", "%Y", "%b %Y", "%d %b %Y", "%d %b %Y", "%d %b %Y %H:%M"]))
    if fin - inicio <= pd.Timedelta(days=62):
        ax.xaxis.set_minor_locator(mdates.DayLocator())
        ax.grid(axis="x", which="minor", color=REJILLA, linewidth=0.6)
    ax.set_xlim(inicio, fin)
    ax.set_xlabel("Fecha y hora", color=TEXTO_SUAVE)


def _duracion(td):
    s = td.total_seconds()
    if s < 60:
        return f"{s:.0f} s"
    if s < 3600:
        return f"{s / 60:.0f} min"
    if s < 2 * 86400:
        return f"{s / 3600:.0f} h"
    return f"{s / 86400:.0f} días"


def _miles(n):
    return f"{n:,}".replace(",", ".")


def linea(tabla, x, y, grupo=None, serie=None, factor_hueco=1.5):
    """Cada lectura tal cual (sin promediar), en el rango completo de fechas.

    - grupo: una línea (color) por categoría. serie (opcional): una línea por fuente dentro del grupo.
    - Si en un grupo hay varias lecturas con la misma fecha y hora, se dibujan como puntos sin unir.
    - Si entre dos lecturas pasa más de factor_hueco × el intervalo típico, la línea se corta.
    - Nota al pie: rango, frecuencia de lectura, filas usadas y descartadas, lecturas faltantes.
    """
    n_total = len(tabla)
    fechas = _fechas(tabla[x])
    valores = pd.to_numeric(tabla[y], errors="coerce")
    fecha_vacia, y_vacio = tabla[x].isna(), tabla[y].isna()
    fecha_invalida = fechas.isna() & ~fecha_vacia
    y_no_numerico = valores.isna() & ~y_vacio

    datos = pd.DataFrame({"_t": fechas, "_y": valores})
    datos["_g"] = tabla[grupo].fillna("Sin dato").astype(str) if grupo else "_todo"
    datos["_s"] = tabla[serie].fillna("Sin dato").astype(str) if serie else "_unica"
    datos = datos.dropna(subset=["_t", "_y"]).sort_values("_t")
    if datos.empty:
        raise ValueError(f"No hay filas con fecha válida en «{x}» y número en «{y}».")
    inicio, fin = datos["_t"].min(), datos["_t"].max()

    pasos = datos.groupby(["_g", "_s"])["_t"].diff().dropna()
    pasos = pasos[pasos > pd.Timedelta(0)]
    intervalo = pasos.median() if len(pasos) else None

    # Lecturas atípicas: muy lejos del resto (3 rangos intercuartílicos). Se dibujan, pero se marcan con ✕
    q1, q3 = datos["_y"].quantile([0.25, 0.75])
    ric = q3 - q1
    atipicas = datos[(datos["_y"] < q1 - 3 * ric) | (datos["_y"] > q3 + 3 * ric)] if ric > 0 else datos.iloc[0:0]

    fig, ax = _lienzo(f"{y}: todas las lecturas", ancho=9, alto=4.6)
    grupos = sorted(map(str, _principales(datos["_g"], len(COLORES)))) if grupo else ["_todo"]
    grosor = 1.4 if len(datos) <= 1500 else 0.8
    estilos = ["-", "--", ":", "-."]
    faltantes, con_puntos = 0, []
    for i, g in enumerate(grupos):
        color = COLORES[i % len(COLORES)] if grupo else PRINCIPAL
        parte_g = datos[datos["_g"] == g]
        if parte_g.duplicated(subset=["_s", "_t"], keep=False).any():
            ax.scatter(parte_g["_t"], parte_g["_y"], s=5, color=color, alpha=0.6, linewidths=0,
                       label=g if grupo else None)
            con_puntos.append(g)
            continue
        for j, (s, parte) in enumerate(parte_g.groupby("_s")):
            t, v = parte["_t"].to_numpy(), parte["_y"].to_numpy(dtype=float)
            if intervalo is not None and len(t) > 1:
                d = np.diff(t)
                paso = intervalo.to_timedelta64()
                cortes = np.where(d > factor_hueco * paso)[0]
                faltantes += int(sum(round(d[k] / paso) - 1 for k in cortes))
                t = np.insert(t, cortes + 1, t[cortes] + d[cortes] // 2)   # un NaN corta la línea
                v = np.insert(v, cortes + 1, np.nan)
            etiqueta = (f"{g} · {s}" if grupo else s) if serie else (g if j == 0 else None)
            ax.plot(t, v, color=color, linewidth=grosor, linestyle=estilos[j % len(estilos)],
                    label=etiqueta if (grupo or serie) else None)
    if len(atipicas):
        ax.scatter(atipicas["_t"], atipicas["_y"], marker="x", s=36, color=TEXTO, zorder=4,
                   label="lectura atípica" if (grupo or serie) else None)
    if grupo or serie:
        ax.legend(title=" · ".join(c for c in (grupo, serie) if c), fontsize=8, title_fontsize=9,
                  frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_ylabel(y, color=TEXTO_SUAVE)
    _eje_fechas(ax, inicio, fin)

    # Nota de calidad al pie
    descartes = [f"{_miles(int(c))} {txt}" for c, txt in [
        (fecha_vacia.sum(), f"sin {x}"), (fecha_invalida.sum(), f"{x} no es fecha"),
        (y_vacio.sum(), f"sin {y}"), (y_no_numerico.sum(), f"{y} no es número")] if c]
    lineas = [f"Rango: {inicio:%d/%m/%Y %H:%M} – {fin:%d/%m/%Y %H:%M} ({_duracion(fin - inicio)})"
              + (f" · una lectura cada {_duracion(intervalo)}" if intervalo is not None else ""),
              f"Lecturas dibujadas: {_miles(len(datos))} de {_miles(n_total)} filas "
              f"({len(datos) / n_total:.1%}), sin promediar"
              + (f". Descartadas: {', '.join(descartes)}." if descartes else ".")]
    detalle = []
    if faltantes:
        detalle.append(f"≈ {_miles(faltantes)} lecturas faltantes (línea cortada)")
    if len(atipicas):
        ejemplos = ", ".join(numero(v) for v in atipicas["_y"].drop_duplicates().head(3))
        detalle.append(f"✕ = {_miles(len(atipicas))} lecturas atípicas (p. ej. {ejemplos}): revisar si son errores")
    if con_puntos:
        quien = f"{', '.join(con_puntos)}: " if grupo else ""
        detalle.append(f"{quien}varias lecturas con la misma fecha y hora, se dibujan como puntos")
    if detalle:
        lineas.append(" · ".join(detalle))
    fig.text(0.01, -0.02, "\n".join(lineas), fontsize=7.5, color=TEXTO_SUAVE, ha="left", va="top",
             transform=fig.transFigure)

    # Código para repetir el gráfico
    claves = [c for c in (grupo, serie) if c]
    lista = ", ".join(f'"{c}"' for c in claves)
    codigo = (
        'import matplotlib.dates as mdates\n\n'
        '# 1. Tipos correctos (lo inválido queda NaT / NaN) y orden cronológico\n'
        f'df["{x}"] = pd.to_datetime(df["{x}"], format="mixed", errors="coerce")\n'
        f'df["{y}"] = pd.to_numeric(df["{y}"], errors="coerce")\n'
        f'print("Fechas inválidas o vacías:", df["{x}"].isna().sum())\n'
        f'print("Valores de {y} vacíos o no numéricos:", df["{y}"].isna().sum())\n'
        f'df = df.dropna(subset=["{x}", "{y}"]).sort_values("{x}")\n\n')
    if claves:
        codigo += (
            '# 2. Intervalo típico entre lecturas\n'
            f'paso = df.groupby([{lista}])["{x}"].diff().median()\n'
            'print("Una lectura cada:", paso)\n\n'
            '# 3. Cada lectura tal cual (sin promediar); la línea se corta donde faltan lecturas\n'
            'colores = plt.rcParams["axes.prop_cycle"].by_key()["color"]\n'
            f'for i, (clave, parte) in enumerate(df.groupby([{lista}])):\n'
            f'    tramo = (parte["{x}"].diff() > {factor_hueco} * paso).cumsum()   # nuevo tramo tras un hueco\n'
            '    for k, (_, t) in enumerate(parte.groupby(tramo)):\n'
            f'        plt.plot(t["{x}"], t["{y}"], color=colores[i % len(colores)], linewidth=0.9,\n'
            '                 label=" · ".join(map(str, clave)) if k == 0 else None)\n'
            f'plt.legend(title="{" · ".join(claves)}", bbox_to_anchor=(1.01, 1), loc="upper left")\n')
    else:
        codigo += (
            '# 2. Intervalo típico entre lecturas\n'
            f'paso = df["{x}"].diff().median()\n'
            'print("Una lectura cada:", paso)\n\n'
            '# 3. Cada lectura tal cual (sin promediar); la línea se corta donde faltan lecturas\n'
            f'tramo = (df["{x}"].diff() > {factor_hueco} * paso).cumsum()\n'
            'for _, t in df.groupby(tramo):\n'
            f'    plt.plot(t["{x}"], t["{y}"], color="C0", linewidth=0.9)\n')
    codigo += (
        '\n# 4. Eje de fecha y hora que se adapta al rango, sin márgenes\n'
        'ax = plt.gca()\n'
        'ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))\n'
        f'ax.set_xlim(df["{x}"].min(), df["{x}"].max())\n'
        'plt.xlabel("Fecha y hora")\n'
        f'plt.ylabel("{y}")\n'
        f'plt.title("{y}: todas las lecturas")\n'
        'plt.show()')
    return _guardar(fig), codigo


def correlacion(tabla, numericas):
    matriz = tabla[numericas].corr()
    n = len(numericas)
    fig, ax = _lienzo("Correlación entre columnas numéricas", ancho=max(4.5, 0.9 * n + 2.5), alto=max(3.6, 0.8 * n + 1.6))
    ax.grid(False)
    imagen = ax.imshow(matriz, cmap=DIVERGENTE, vmin=-1, vmax=1)
    ax.set_xticks(range(n), numericas, rotation=35, ha="right")
    ax.set_yticks(range(n), numericas)
    for i in range(n):
        for j in range(n):
            valor = matriz.iloc[i, j]
            if pd.notna(valor):
                ax.text(j, i, f"{valor:.2f}", ha="center", va="center", fontsize=9, color=TEXTO)
    fig.colorbar(imagen, ax=ax, shrink=0.8)
    columnas = ", ".join(f'"{c}"' for c in numericas)
    codigo = (f'matriz = df[[{columnas}]].corr()\nprint(matriz.round(2))\n'
              'plt.imshow(matriz, cmap="RdBu", vmin=-1, vmax=1)\n'
              'plt.xticks(range(len(matriz)), matriz.columns, rotation=35, ha="right")\n'
              'plt.yticks(range(len(matriz)), matriz.columns)\nplt.colorbar()\nplt.show()')
    return _guardar(fig), codigo


def graficar(tabla, g, numericas):
    """Hace el gráfico de un plan ya revisado. Devuelve (ruta del PNG, código de Python)."""
    t = g["tipo"]
    if t == "histograma":
        imagen, codigo = histograma(tabla, g["x"])
    elif t == "caja":
        imagen, codigo = caja(tabla, g["x"], g["grupo"])
    elif t == "barras":
        imagen, codigo = barras(tabla, g["x"], g["y"])
    elif t == "dispersion":
        imagen, codigo = dispersion(tabla, g["x"], g["y"], g["grupo"])
    elif t == "linea":
        imagen, codigo = linea(tabla, g["x"], g["y"], g["grupo"])
    else:
        imagen, codigo = correlacion(tabla, numericas)
    return imagen, INICIO_CODIGO + codigo


def grafico_calidad(revision):
    """Barra de las 6 revisiones de calidad: verde si se cumple, gris si no (con ✓ y ✗, no solo color)."""
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(revision) + 0.8))
    for i, r in enumerate(revision):
        ax.barh(i, 1, color="#0aac23" if r["cumple"] else "#dddddd", height=0.7)
        ax.text(0.02, i, ("✓  " if r["cumple"] else "✗  ") + r["revision"], va="center", fontsize=9,
                color="white" if r["cumple"] else TEXTO)
    ax.set_xlim(0, 1)
    ax.set_ylim(len(revision) - 0.5, -0.5)
    ax.axis("off")
    cumplidas = sum(r["cumple"] for r in revision)
    ax.set_title(f"Calidad de los datos: {cumplidas} de {len(revision)} revisiones", loc="left", fontsize=12, color=TEXTO)
    return _guardar(fig)
