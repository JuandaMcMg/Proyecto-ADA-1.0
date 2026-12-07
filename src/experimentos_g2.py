#!/usr/bin/env python3
"""Compara el crecimiento de algoritmos de reparto y cobertura en datos sintéticos."""

import argparse
import csv
import math
import random
import statistics
import time
from pathlib import Path
from typing import Callable

from solucion_variantes import (
    repartir_ronda_voraz,
    cobertura_maxima_exacta,
    cobertura_maxima_voraz,
)


def construir_instancia(cantidad_nodos: int, semilla: int) -> list[dict[str, object]]:
    """Genera una instancia reproducible con tamaño de cobertura acotado."""
    aleatorio = random.Random(semilla)
    universo = [f"e{index:05d}" for index in range(cantidad_nodos * 2)]
    nodos = []

    for index in range(cantidad_nodos):
        elementos = aleatorio.sample(universo, k=min(8, len(universo)))
        nodos.append(
            {
                "id": f"N{index:05d}",
                "costo_participacion": 1,
                "cubre": elementos,
            }
        )
    return nodos


def medir_tiempo_mediano(cantidad_nodos: int, repeticiones: int, semilla: int) -> float:
    """Devuelve la mediana del tiempo de ejecución, en segundos."""
    nodos = construir_instancia(cantidad_nodos, semilla)
    presupuesto = max(1, cantidad_nodos // 3)
    muestras = []

    for _ in range(repeticiones):
        start = time.perf_counter()
        cobertura_maxima_voraz(nodos, presupuesto)
        muestras.append(time.perf_counter() - start)
    return statistics.median(muestras)


def construir_instancia_reparto(
    cantidad_nodos: int, capacidad_por_nodo: int = 8
) -> tuple[list[dict[str, object]], dict[str, int], int]:
    """Genera tablas cóncavas para medir el reparto por montículo."""
    nodos = []
    asignaciones_previas = {}
    for index in range(cantidad_nodos):
        node_id = f"N{index:05d}"
        utility = [0]
        for amount in range(capacidad_por_nodo):
            marginal = 1000 - 20 * amount
            utility.append(utility[-1] + marginal)
        nodos.append(
            {
                "id": node_id,
                "presupuesto_total_nodo": capacidad_por_nodo,
                "utilidad": utility,
            }
        )
        asignaciones_previas[node_id] = 0
    presupuesto = cantidad_nodos * capacidad_por_nodo // 2
    return nodos, asignaciones_previas, presupuesto


def medir_tiempo_operacion_mediano(
    operacion: Callable[[], object], repeticiones: int
) -> float:
    """Mide una operación ya construida y devuelve la mediana en segundos."""
    muestras = []
    for _ in range(repeticiones):
        start = time.perf_counter()
        operacion()
        muestras.append(time.perf_counter() - start)
    return statistics.median(muestras)


def escalar_referencia(filas: list[dict[str, float]], clave_trabajo: str, clave_tiempo: str) -> None:
    """Escala una función teórica para que coincida con el primer tiempo medido."""
    primer_trabajo = filas[0][clave_trabajo]
    escala = filas[0][clave_tiempo] / primer_trabajo if primer_trabajo else 0
    for fila in filas:
        fila["predicted_ms"] = escala * fila[clave_trabajo]


def escribir_filas_csv(filas: list[dict[str, float]], destino: Path) -> None:
    with destino.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def escribir_comparacion_svg(
    rows: list[dict[str, float]],
    destination: Path,
    title: str,
    x_label: str,
    series: list[dict[str, str]],
    logarithmic: bool = False,
) -> None:
    """Dibuja tiempos medidos y referencias teóricas en un SVG autónomo."""
    width, height = 980, 560
    margin_left, margin_right, margin_top, margin_bottom = 90, 35, 55, 115
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom
    min_x = min(row["n"] for row in rows)
    max_x = max(row["n"] for row in rows)

    def adjusted(value: float) -> float:
        return math.log10(max(value, 1e-9)) if logarithmic else value

    values = [
        adjusted(row[key])
        for row in rows
        for item in series
        for key in (item["measured"], item["predicted"])
    ]
    minimum_y = min(values) if logarithmic else 0.0
    maximum_y = max(values)
    if maximum_y == minimum_y:
        maximum_y += 1
    padding = (maximum_y - minimum_y) * 0.06
    minimum_y -= padding
    maximum_y += padding

    def point(row: dict[str, float], key: str) -> tuple[float, float]:
        x = margin_left + (row["n"] - min_x) / (max_x - min_x) * chart_width
        y_value = adjusted(row[key])
        y = margin_top + chart_height - (
            (y_value - minimum_y) / (maximum_y - minimum_y) * chart_height
        )
        return x, y

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="17">{title}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + chart_height}" x2="{width-margin_right}" y2="{margin_top + chart_height}" stroke="black"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + chart_height}" stroke="black"/>',
    ]

    for item in series:
        observed_points = " ".join(
            f"{point(row, item['measured'])[0]:.1f},{point(row, item['measured'])[1]:.1f}"
            for row in rows
        )
        predicted_points = " ".join(
            f"{point(row, item['predicted'])[0]:.1f},{point(row, item['predicted'])[1]:.1f}"
            for row in rows
        )
        svg.append(
            f'<polyline points="{observed_points}" fill="none" stroke="{item["color"]}" stroke-width="3"/>'
        )
        svg.append(
            f'<polyline points="{predicted_points}" fill="none" stroke="{item["color"]}" stroke-width="2" stroke-dasharray="7 5"/>'
        )
        for row in rows:
            x, y = point(row, item["measured"])
            svg.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{item["color"]}"/>'
            )

    for row in rows:
        x = margin_left + (row["n"] - min_x) / (max_x - min_x) * chart_width
        svg.append(
            f'<text x="{x:.1f}" y="{margin_top + chart_height + 22}" text-anchor="middle" font-family="Arial" font-size="11">{int(row["n"])}</text>'
        )

    legend_y = margin_top + chart_height + 47
    legend_x = margin_left
    for index, item in enumerate(series):
        x = legend_x + (index % 2) * 430
        y = legend_y + (index // 2) * 20
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{x+32}" y2="{y}" stroke="{item["color"]}" stroke-width="3"/>'
        )
        svg.append(
            f'<text x="{x+40}" y="{y+4}" font-family="Arial" font-size="12">{item["label"]}</text>'
        )
    y_label = "log10(tiempo en ms)" if logarithmic else "Tiempo (ms)"
    svg.extend(
        [
            f'<text x="{width/2}" y="{height-12}" text-anchor="middle" font-family="Arial" font-size="14">{x_label}</text>',
            f'<text x="20" y="{height/2}" text-anchor="middle" transform="rotate(-90 20 {height/2})" font-family="Arial" font-size="14">{y_label}</text>',
            "</svg>",
        ]
    )
    destination.write_text("\n".join(svg), encoding="utf-8")


def escribir_svg(rows: list[dict[str, float]], destination: Path) -> None:
    """Dibuja tiempos observados y referencia cuadrática en un SVG autónomo."""
    width, height = 900, 520
    margin_left, margin_right, margin_top, margin_bottom = 85, 35, 40, 75
    chart_width = width - margin_left - margin_right
    chart_height = height - margin_top - margin_bottom
    max_n = max(row["n"] for row in rows)
    max_time = max(
        max(row["milliseconds"] for row in rows),
        max(row["predicted_ms"] for row in rows),
    )
    max_time = max(max_time, 0.001)

    def point(row: dict[str, float], key: str) -> tuple[float, float]:
        x = margin_left + row["n"] / max_n * chart_width
        y = margin_top + chart_height - row[key] / max_time * chart_height
        return x, y

    observed = " ".join(
        f"{point(row, 'milliseconds')[0]:.1f},{point(row, 'milliseconds')[1]:.1f}"
        for row in rows
    )
    predicted = " ".join(
        f"{point(row, 'predicted_ms')[0]:.1f},{point(row, 'predicted_ms')[1]:.1f}"
        for row in rows
    )

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="450" y="25" text-anchor="middle" font-family="Arial" font-size="18">Cobertura presupuestada voraz: tiempo vs. N</text>',
        f'<line x1="{margin_left}" y1="{margin_top + chart_height}" x2="{width-margin_right}" y2="{margin_top + chart_height}" stroke="black"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + chart_height}" stroke="black"/>',
        f'<polyline points="{predicted}" fill="none" stroke="#dc7c00" stroke-width="3" stroke-dasharray="8 5"/>',
        f'<polyline points="{observed}" fill="none" stroke="#1769aa" stroke-width="3"/>',
    ]

    for row in rows:
        x, y = point(row, "milliseconds")
        svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#1769aa"/>')
        svg.append(
            f'<text x="{x:.1f}" y="{margin_top + chart_height + 22}" text-anchor="middle" font-family="Arial" font-size="12">{int(row["n"])}</text>'
        )

    svg.extend(
        [
            f'<text x="{width/2}" y="{height-18}" text-anchor="middle" font-family="Arial" font-size="14">Número de nodos N</text>',
            f'<text x="20" y="{height/2}" text-anchor="middle" transform="rotate(-90 20 {height/2})" font-family="Arial" font-size="14">Tiempo (ms)</text>',
            '<line x1="570" y1="48" x2="610" y2="48" stroke="#1769aa" stroke-width="3"/>',
            '<text x="618" y="53" font-family="Arial" font-size="13">Medido (mediana)</text>',
            '<line x1="570" y1="70" x2="610" y2="70" stroke="#dc7c00" stroke-width="3" stroke-dasharray="8 5"/>',
            '<text x="618" y="75" font-family="Arial" font-size="13">Referencia O(N² + N L), escalada al primer punto</text>',
            "</svg>",
        ]
    )
    destination.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    project_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Genera una tabla CSV y una gráfica SVG del crecimiento observado."
    )
    parser.add_argument("--repeticiones", type=int, default=7)
    parser.add_argument(
        "--salida-dir",
        type=Path,
        default=project_dir / "resultados" / "experimentos",
    )
    arguments = parser.parse_args()
    if arguments.repeticiones < 1:
        parser.error("--repeticiones debe ser al menos 1.")

    arguments.salida_dir.mkdir(parents=True, exist_ok=True)
    sizes = [20, 40, 80, 160, 320, 640]
    runtimes = [
        medir_tiempo_mediano(size, arguments.repeticiones, semilla=2026 + size)
        for size in sizes
    ]
    rows = []

    for size, runtime in zip(sizes, runtimes):
        incidences = size * min(8, size * 2)
        rows.append(
            {
                "n": size,
                "incidences": incidences,
                "milliseconds": runtime * 1000,
                "theoretical_work": size * size + size * incidences,
            }
        )
    escalar_referencia(rows, "theoretical_work", "milliseconds")

    csv_path = arguments.salida_dir / "crecimiento_cobertura.csv"
    escribir_filas_csv(rows, csv_path)

    svg_path = arguments.salida_dir / "crecimiento_cobertura.svg"
    escribir_svg(rows, svg_path)
    print(f"Tabla: {csv_path}")
    print(f"Gráfica: {svg_path}")
    for row in rows:
        print(
            f"N={int(row['n']):4d} | mediana={row['milliseconds']:.4f} ms "
            f"| referencia O(N² + N L)={row['predicted_ms']:.4f} ms"
        )

    allocation_sizes = [10, 20, 40, 80, 160, 320]
    allocation_rows = []
    for node_count in allocation_sizes:
        nodes, prior, budget = construir_instancia_reparto(node_count)
        runtime = medir_tiempo_operacion_mediano(
            lambda: repartir_ronda_voraz(nodes, prior, budget),
            arguments.repeticiones,
        )
        work = node_count + budget * math.log2(node_count)
        allocation_rows.append(
            {
                "n": node_count,
                "budget": budget,
                "milliseconds": runtime * 1000,
                "theoretical_work": work,
            }
        )
    escalar_referencia(allocation_rows, "theoretical_work", "milliseconds")
    allocation_csv = arguments.salida_dir / "crecimiento_reparto_monticulo.csv"
    escribir_filas_csv(allocation_rows, allocation_csv)
    allocation_svg = arguments.salida_dir / "crecimiento_reparto_monticulo.svg"
    escribir_comparacion_svg(
        allocation_rows,
        allocation_svg,
        "Reparto voraz: tiempo vs. nodos",
        "Cantidad de nodos m",
        [
            {
                "label": "Medido y referencia O(m + B log m)",
                "measured": "milliseconds",
                "predicted": "predicted_ms",
                "color": "#1769aa",
            }
        ],
    )
    print(f"Tabla: {allocation_csv}")
    print(f"Gráfica: {allocation_svg}")

    comparison_sizes = [6, 8, 10, 12, 14, 15]
    comparison_rows = []
    for node_count in comparison_sizes:
        nodes = construir_instancia(node_count, semilla=2026 + node_count)
        budget = max(1, node_count // 3)
        incidences = sum(len(node["cubre"]) for node in nodes)
        greedy_runtime = medir_tiempo_operacion_mediano(
            lambda: cobertura_maxima_voraz(nodes, budget),
            arguments.repeticiones,
        )
        exact_runtime = medir_tiempo_operacion_mediano(
            lambda: cobertura_maxima_exacta(nodes, budget, include_trace=False),
            arguments.repeticiones,
        )
        comparison_rows.append(
            {
                "n": node_count,
                "incidences": incidences,
                "budget": budget,
                "greedy_ms": greedy_runtime * 1000,
                "greedy_work": node_count * node_count + node_count * incidences,
                "exact_ms": exact_runtime * 1000,
                "exact_work": (1 << node_count) * incidences,
            }
        )
    greedy_scale = comparison_rows[0]["greedy_ms"] / comparison_rows[0]["greedy_work"]
    exact_scale = comparison_rows[0]["exact_ms"] / comparison_rows[0]["exact_work"]
    for row in comparison_rows:
        row["greedy_predicted_ms"] = greedy_scale * row["greedy_work"]
        row["exact_predicted_ms"] = exact_scale * row["exact_work"]
    comparison_csv = arguments.salida_dir / "comparacion_exacto_vs_voraz.csv"
    escribir_filas_csv(comparison_rows, comparison_csv)
    comparison_svg = arguments.salida_dir / "comparacion_exacto_vs_voraz.svg"
    escribir_comparacion_svg(
        comparison_rows,
        comparison_svg,
        "Cobertura presupuestada: voraz y búsqueda exacta",
        "Número de candidatos N",
        [
            {
                "label": "Voraz medido / referencia O(N² + N L)",
                "measured": "greedy_ms",
                "predicted": "greedy_predicted_ms",
                "color": "#1769aa",
            },
            {
                "label": "Exacto medido / referencia O(2^N L)",
                "measured": "exact_ms",
                "predicted": "exact_predicted_ms",
                "color": "#c43c35",
            },
        ],
        logarithmic=True,
    )
    print(f"Tabla: {comparison_csv}")
    print(f"Gráfica: {comparison_svg}")


if __name__ == "__main__":
    main()
