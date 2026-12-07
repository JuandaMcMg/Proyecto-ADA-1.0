#!/usr/bin/env python3
"""Solución reproducible de las tres variantes de prueba del Grupo 2.

Los casos de prueba definen Cobertura Máxima, las fallas y las tablas de
utilidad. No especifican las fórmulas de interacción de la variante 3; las
fórmulas propuestas se indican explícitamente en el reporte.
"""

import argparse
import heapq
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterator


MAX_EXACT_TRACE_NODES = 12
MAX_EXACT_REFERENCE_NODES = 18
MAX_EXACT_GRAPH_NODES = 18


def cargar_json(ruta: Path) -> dict[str, Any]:
    """Carga un archivo JSON y deja que los errores de archivo/formato sean visibles."""
    with ruta.open(encoding="utf-8") as archivo:
        return json.load(archivo)


def validar_nodos(nodos: list[dict[str, Any]]) -> None:
    """Comprueba identificadores únicos y datos de nodos no negativos."""
    if not isinstance(nodos, list):
        raise ValueError("La sección 'nodos' debe ser una lista.")
    identificadores = [nodo["id"] for nodo in nodos]
    if len(identificadores) != len(set(identificadores)):
        raise ValueError("Los identificadores de nodos deben ser únicos.")
    if not nodos:
        raise ValueError("La lista de nodos no puede estar vacía.")


def validar_presupuesto(valor: Any, etiqueta: str) -> None:
    """Exige un presupuesto entero no negativo."""
    if isinstance(valor, bool) or not isinstance(valor, int) or valor < 0:
        raise ValueError(f"{etiqueta} debe ser un entero no negativo.")


def validar_tablas_utilidad(nodos: list[dict[str, Any]]) -> None:
    """Valida la forma, monotonía y concavidad discreta de las tablas."""
    for node in nodos:
        capacity = node["presupuesto_total_nodo"]
        validar_presupuesto(capacity, f"El tope de {node['id']}")
        table = node["utilidad"]
        if not isinstance(table, list) or len(table) != capacity + 1:
            raise ValueError(
                f"La tabla de {node['id']} debe tener exactamente tope+1 valores."
            )
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in table):
            raise ValueError(f"La tabla de {node['id']} solo puede contener números.")
        if any(table[index + 1] < table[index] for index in range(capacity)):
            raise ValueError(f"La utilidad de {node['id']} debe ser no decreciente.")
        marginal_gains = [
            table[index + 1] - table[index] for index in range(capacity)
        ]
        if any(
            marginal_gains[index] < marginal_gains[index + 1]
            for index in range(len(marginal_gains) - 1)
        ):
            raise ValueError(
                f"Las ganancias de {node['id']} deben ser decrecientes o constantes."
            )


def validar_tabla_concava(tabla: Any, etiqueta: str) -> None:
    """Valida que una tabla sea numérica, no decreciente y cóncava discreta."""
    if not isinstance(tabla, list) or not tabla:
        raise ValueError(f"La tabla {etiqueta} debe ser una lista no vacía.")
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or (isinstance(value, float) and not math.isfinite(value))
        for value in tabla
    ):
        raise ValueError(f"La tabla {etiqueta} solo puede contener números finitos.")
    marginal_gains = [
        tabla[index + 1] - tabla[index] for index in range(len(tabla) - 1)
    ]
    if any(gain < 0 for gain in marginal_gains):
        raise ValueError(f"La tabla {etiqueta} debe ser no decreciente.")
    if any(
        marginal_gains[index] < marginal_gains[index + 1]
        for index in range(len(marginal_gains) - 1)
    ):
        raise ValueError(
            f"Las ganancias marginales de {etiqueta} deben ser decrecientes o constantes."
        )


def obtener_elementos_cubiertos(nodos: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> set[str]:
    """Devuelve los elementos distintos cubiertos por los nodos indicados."""
    result: set[str] = set()
    for node in nodos:
        elements = node.get("cubre")
        if elements is None:
            raise ValueError(f"El nodo {node['id']} no contiene el campo 'cubre'.")
        result.update(elements)
    return result


def cobertura_maxima_voraz(
    nodes: list[dict[str, Any]], budget: int
) -> dict[str, Any]:
    """Voraz por ganancia marginal/costo, comparado con el mejor nodo individual.

    Para Cobertura Máxima con presupuesto, la solución incluye el mejor singleton
    junto con el resultado voraz por densidad. La cota conocida para esta política
    es (1 - 1/e)/2 para cobertura monótona submodular con costos positivos.
    """
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    covered: set[str] = set()
    spent = 0
    trace: list[dict[str, Any]] = []
    candidates = nodes[:]

    while True:
        feasible = [
            node
            for node in candidates
            if node["id"] not in selected_ids
            and spent + node["costo_participacion"] <= budget
        ]
        if not feasible:
            break

        ranked = []
        for node in feasible:
            new_elements = set(node["cubre"]) - covered
            cost = node["costo_participacion"]
            if cost <= 0:
                raise ValueError("Los costos deben ser positivos para la regla de densidad.")
            ranked.append((len(new_elements) / cost, node["id"], node, new_elements))

        density, _, chosen, new_elements = min(
            ranked, key=lambda item: (-item[0], item[1])
        )
        if not new_elements:
            break

        previous_value = len(covered)
        covered.update(new_elements)
        selected.append(chosen)
        selected_ids.add(chosen["id"])
        spent += chosen["costo_participacion"]
        trace.append(
            {
                "paso": len(trace) + 1,
                "nodo": chosen["id"],
                "nuevos_elementos": sorted(new_elements),
                "ganancia_marginal": len(new_elements),
                "costo": chosen["costo_participacion"],
                "ganancia_por_costo": round(density, 6),
                "cobertura_acumulada": len(covered),
                "costo_acumulado": spent,
                "cobertura_antes": previous_value,
            }
        )

    greedy_value = len(covered)
    greedy_ids = [node["id"] for node in selected]

    affordable_singletons = [
        node for node in nodes if node["costo_participacion"] <= budget
    ]
    best_singleton = min(
        affordable_singletons,
        key=lambda node: (-len(set(node["cubre"])), node["id"]),
    ) if affordable_singletons else None
    singleton_value = (
        len(set(best_singleton["cubre"])) if best_singleton is not None else 0
    )

    if best_singleton is not None and singleton_value > greedy_value:
        chosen_ids = [best_singleton["id"]]
        chosen_value = singleton_value
        chosen_cost = best_singleton["costo_participacion"]
        final_policy = "mejor_nodo_individual"
    elif best_singleton is None:
        chosen_ids = []
        chosen_value = 0
        chosen_cost = 0
        final_policy = "ningun_nodo_cabe_en_el_presupuesto"
    else:
        chosen_ids = greedy_ids
        chosen_value = greedy_value
        chosen_cost = spent
        final_policy = "voraz_por_ganancia_marginal_por_costo"

    return {
        "nodos": chosen_ids,
        "cobertura": chosen_value,
        "costo": chosen_cost,
        "politica_elegida": final_policy,
        "mejor_nodo_individual": {
            "nodo": best_singleton["id"] if best_singleton is not None else None,
            "cobertura": singleton_value,
            "costo": (
                best_singleton["costo_participacion"]
                if best_singleton is not None
                else None
            ),
        },
        "voraz_por_densidad": {
            "nodos": greedy_ids,
            "cobertura": greedy_value,
            "costo": spent,
            "traza": trace,
        },
    }


def cobertura_maxima_exacta(
    nodes: list[dict[str, Any]], budget: int, include_trace: bool = True
) -> dict[str, Any]:
    """Enumera todos los subconjuntos para obtener el óptimo de casos pequeños."""
    best_ids: list[str] | None = None
    best_value = -1
    best_cost = 0
    feasible_count = 0
    total_count = 1 << len(nodes)
    trace = [] if include_trace else None

    for mask in range(total_count):
        chosen = [node for index, node in enumerate(nodes) if mask & (1 << index)]
        cost = sum(node["costo_participacion"] for node in chosen)
        if cost > budget:
            if trace is not None:
                trace.append(
                    {
                        "nodos": [node["id"] for node in chosen],
                        "costo": cost,
                        "factible": False,
                        "razon": "excede_presupuesto",
                    }
                )
            continue
        feasible_count += 1
        value = len(obtener_elementos_cubiertos(chosen))
        ids = [node["id"] for node in chosen]
        if trace is not None:
            trace.append(
                {
                    "nodos": ids,
                    "costo": cost,
                    "factible": True,
                    "cobertura": value,
                }
            )
        if value > best_value or (
            value == best_value
            and (
                best_ids is None
                or cost < best_cost
                or (cost == best_cost and ids < best_ids)
            )
        ):
            best_ids = ids
            best_value = value
            best_cost = cost

    return {
        "nodos": best_ids or [],
        "cobertura": best_value,
        "costo": best_cost,
        "subconjuntos_totales": total_count,
        "subconjuntos_factibles": feasible_count,
        "traza_candidatos": trace,
    }


def resolver_variante_1(datos: dict[str, Any]) -> dict[str, Any]:
    """Resuelve cobertura máxima con presupuesto de costos."""
    nodes = datos["nodos"]
    validar_nodos(nodes)
    budget = datos["parametros"]["presupuesto_participacion_W"]
    validar_presupuesto(budget, "El presupuesto de participación")
    for node in nodes:
        validar_presupuesto(node["costo_participacion"], f"El costo de {node['id']}")
        if node["costo_participacion"] == 0:
            raise ValueError(
                f"El costo de {node['id']} debe ser positivo para calcular densidad."
            )
        if not isinstance(node.get("cubre"), list):
            raise ValueError(f"El nodo {node['id']} debe tener una lista 'cubre'.")
    start = time.perf_counter()
    approximate = cobertura_maxima_voraz(nodes, budget)
    approximate_seconds = time.perf_counter() - start

    exact = None
    exact_seconds = None
    include_trace = False
    if len(nodes) <= MAX_EXACT_REFERENCE_NODES:
        start = time.perf_counter()
        include_trace = len(nodes) <= MAX_EXACT_TRACE_NODES
        exact = cobertura_maxima_exacta(
            nodes, budget, include_trace=include_trace
        )
        exact_seconds = time.perf_counter() - start

    optimum = exact["cobertura"] if exact is not None else None
    ratio = (
        approximate["cobertura"] / optimum
        if optimum
        else 1.0 if optimum == 0
        else None
    )
    return {
        "caso": datos.get("caso", "variante_1"),
        "variante": "cobertura máxima con presupuesto de participación",
        "presupuesto": budget,
        "heuristica": approximate,
        "optimo_exacto_referencia": exact,
        "referencia_exacta_calculada": exact is not None,
        "razon_observada_vs_optimo": round(ratio, 6) if ratio is not None else None,
        "cota_teorica_indicada": "(1 - 1/e) / 2 ≈ 0.316 para voraz por densidad y mejor singleton",
        "tiempo_voraz_segundos": round(approximate_seconds, 9),
        "tiempo_exacto_segundos": (
            round(exact_seconds, 9) if exact_seconds is not None else None
        ),
        "traza_exhaustiva": {
            "subconjuntos_totales": 1 << len(nodes),
            "subconjuntos_factibles": (
                exact["subconjuntos_factibles"] if exact is not None else None
            ),
            "bitacora_completa_incluida": include_trace,
            "referencia_omitida_por_tamano": exact is None,
        },
    }


def seleccion_cobertura_voraz(
    nodes: list[dict[str, Any]],
    available_ids: set[str],
    cupo: int,
    prior_allocations: dict[str, int],
) -> dict[str, Any]:
    """Escoge hasta k nodos disponibles por máxima cobertura marginal."""
    # available_ids ya excluye los nodos fallidos de esta ronda.
    available = [node for node in nodes if node["id"] in available_ids]
    selected = []
    covered: set[str] = set()
    trace = []

    while len(selected) < cupo and available:
        ranked = [
            (len(set(node["cubre"]) - covered), node["id"], node)
            for node in available
        ]
        gain, _, chosen = min(
            ranked, key=lambda item: (-item[0], item[1])
        )
        selection_reason = "cobertura"
        utility_marginal = None
        if gain == 0:
            def next_noise_marginal(node: dict[str, Any]) -> float:
                amount = prior_allocations[node["id"]]
                if amount >= node["presupuesto_total_nodo"]:
                    return -math.inf
                table = node["utilidad"]
                return table[amount + 1] - table[amount]

            chosen = min(
                available,
                key=lambda node: (-next_noise_marginal(node), node["id"]),
            )
            utility_marginal = next_noise_marginal(chosen)
            if utility_marginal == -math.inf:
                utility_marginal = None
            selection_reason = "utilidad_de_ruido_sin_nueva_cobertura"
        selected.append(chosen)
        available.remove(chosen)
        covered.update(chosen["cubre"])
        trace_item = {
            "paso": len(trace) + 1,
            "nodo": chosen["id"],
            "ganancia_marginal_cobertura": gain,
            "cobertura_acumulada": len(covered),
            "criterio": selection_reason,
        }
        if utility_marginal is not None:
            trace_item["ganancia_marginal_utilidad_ruido"] = utility_marginal
        trace.append(trace_item)

    def medir_cobertura(grupo: list[dict[str, Any]]) -> int:
        # Para esta selección, la utilidad comparada es la cantidad de
        # elementos distintos cubiertos, no la utilidad de ruido de las tablas.
        elementos: set[str] = set()
        for nodo in grupo:
            elementos.update(nodo["cubre"])
        return len(elementos)

    intercambios_evaluados = 0
    intercambios_aceptados = 0
    while selected and available:
        coverage_before = medir_cobertura(selected)
        intercambio = None

        # Prueba sustituir un seleccionado por cada candidato no fallido.
        # Se acepta el primer intercambio que aumente estrictamente la cobertura.
        for selected_index, removed_node in enumerate(selected):
            for added_node in available:
                intercambios_evaluados += 1
                candidate = selected.copy()
                candidate[selected_index] = added_node
                candidate_coverage = medir_cobertura(candidate)
                if candidate_coverage > coverage_before:
                    intercambio = (
                        removed_node,
                        added_node,
                        candidate,
                        candidate_coverage,
                    )
                    break
            if intercambio is not None:
                break

        if intercambio is None:
            # Se revisaron todos los pares y ninguno mejoró la cobertura.
            break

        removed_node, added_node, selected, new_coverage = intercambio
        # Mantiene el cupo fijo: sale el nodo reemplazado y vuelve a ser candidato.
        available.remove(added_node)
        available.append(removed_node)
        intercambios_aceptados += 1
        trace.append(
            {
                "paso": len(trace) + 1,
                "nodo_sacado": removed_node["id"],
                "nodo_agregado": added_node["id"],
                "cobertura_antes": coverage_before,
                "cobertura_acumulada": new_coverage,
                "criterio": "intercambio_local_mejora_estricta",
            }
        )

    covered.clear()
    for node in selected:
        covered.update(node["cubre"])
    return {
        "nodos": selected,
        "traza": trace,
        "cobertura": len(covered),
        "intercambios_evaluados": intercambios_evaluados,
        "intercambios_aceptados": intercambios_aceptados,
    }


def repartir_ronda_voraz(
    selected_nodes: list[dict[str, Any]],
    prior_allocations: dict[str, int],
    budget: int,
) -> dict[str, Any]:
    """Reparte unidades por mayor ganancia marginal de la tabla de utilidad."""
    totals = prior_allocations.copy()
    per_round = {node["id"]: 0 for node in selected_nodes}
    queue = []
    trace = []

    for node in selected_nodes:
        amount = totals[node["id"]]
        table = node["utilidad"]
        if amount < node["presupuesto_total_nodo"]:
            marginal = table[amount + 1] - table[amount]
            queue.append((-marginal, node["id"], node))
    heapq.heapify(queue)

    for _ in range(budget):
        if not queue:
            break
        negative_gain, _, node = heapq.heappop(queue)
        gain = -negative_gain
        node_id = node["id"]
        totals[node_id] += 1
        per_round[node_id] += 1
        trace.append(
            {
                "unidad": len(trace) + 1,
                "nodo": node_id,
                "ganancia_marginal": gain,
                "asignado_acumulado": totals[node_id],
            }
        )
        if totals[node_id] < node["presupuesto_total_nodo"]:
            table = node["utilidad"]
            next_gain = table[totals[node_id] + 1] - table[totals[node_id]]
            heapq.heappush(queue, (-next_gain, node_id, node))

    spent = sum(per_round.values())
    return {
        "asignacion": per_round,
        "totales_acumulados": totals,
        "gastado": spent,
        "restante": budget - spent,
        "utilidad_acumulada": sum(
            node["utilidad"][totals[node["id"]]] for node in selected_nodes
        ),
        "traza": trace,
    }


def repartir_ronda_exacta(
    selected_nodes: list[dict[str, Any]],
    prior_allocations: dict[str, int],
    budget: int,
) -> dict[str, Any]:
    """Programa dinámica exacta para repartir un presupuesto discreto."""
    # El estado guarda el mejor beneficio adicional por gasto exacto.
    states: dict[int, tuple[int, tuple[int, ...]]] = {0: (0, ())}

    for node in selected_nodes:
        node_id = node["id"]
        table = node["utilidad"]
        previous = prior_allocations[node_id]
        capacity = node["presupuesto_total_nodo"] - previous
        next_states: dict[int, tuple[int, tuple[int, ...]]] = {}

        for spent, (benefit, allocations) in states.items():
            maximum_amount = min(capacity, budget - spent)
            for amount in range(maximum_amount + 1):
                new_spent = spent + amount
                new_benefit = benefit + table[previous + amount] - table[previous]
                candidate = (new_benefit, allocations + (amount,))
                current = next_states.get(new_spent)
                if current is None or candidate[0] > current[0]:
                    next_states[new_spent] = candidate
        states = next_states

    best_spent, (best_benefit, chosen_amounts) = max(
        states.items(), key=lambda item: (item[1][0], -item[0])
    )
    assignment = {
        node["id"]: chosen_amounts[index]
        for index, node in enumerate(selected_nodes)
    }
    totals = prior_allocations.copy()
    for node_id, amount in assignment.items():
        totals[node_id] += amount

    return {
        "asignacion": assignment,
        "totales_acumulados": totals,
        "gastado": best_spent,
        "restante": budget - best_spent,
        "utilidad_acumulada": sum(
            node["utilidad"][totals[node["id"]]] for node in selected_nodes
        ),
        "traza_dp": {
            "nodos_procesados": [node["id"] for node in selected_nodes],
            "gasto_maximo_considerado": budget,
            "estados_finales": len(states),
            "beneficio_incremental_optimo": best_benefit,
        },
    }


def ejecutar_politica_rondas(
    datos: dict[str, Any], policy: str
) -> dict[str, Any]:
    """Ejecuta todas las rondas para una política independiente."""
    parameters = datos["parametros"]
    nodes = datos["nodos"]
    validar_nodos(nodes)
    validar_presupuesto(parameters["numero_rondas"], "El número de rondas")
    validar_presupuesto(parameters["cupo_participantes_por_ronda_k"], "El cupo")
    validar_presupuesto(parameters["presupuesto_ruido_B"], "El presupuesto de ruido")
    validar_tablas_utilidad(nodes)
    for node in nodes:
        if not isinstance(node.get("cubre"), list):
            raise ValueError(f"El nodo {node['id']} debe tener una lista 'cubre'.")
    all_ids = {node["id"] for node in nodes}
    initial_budget = parameters["presupuesto_ruido_B"]
    remaining_budget = initial_budget
    cumulative = {node["id"]: 0 for node in nodes}
    rounds_output = []
    failure_config = datos.get("fallas", {})
    probability = failure_config.get("q")
    randomizer = random.Random(
        datos.get("semilla", failure_config.get("semilla", 2026))
    )
    if probability is not None:
        if isinstance(probability, bool) or not isinstance(probability, (int, float)):
            raise ValueError("La probabilidad q debe ser un número entre 0 y 1.")
        if not 0 <= probability <= 1:
            raise ValueError("La probabilidad q debe estar entre 0 y 1.")

    for round_index in range(parameters["numero_rondas"]):
        if probability is not None:
            failed_ids = {
                node["id"]
                for node in nodes
                if randomizer.random() < probability
            }
        else:
            if len(failure_config.get("por_ronda", [])) != parameters["numero_rondas"]:
                raise ValueError("Debe haber una lista de fallas por cada ronda.")
            failed_ids = set(failure_config["por_ronda"][round_index])
        if not failed_ids.issubset(all_ids):
            raise ValueError(f"La ronda {round_index + 1} contiene fallas de nodos desconocidos.")
        available_ids = all_ids - failed_ids
        selection = seleccion_cobertura_voraz(
            nodes,
            available_ids,
            parameters["cupo_participantes_por_ronda_k"],
            cumulative,
        )

        # Los nodos que no se eligieron no pueden recibir presupuesto en esta ronda.
        eligible = [
            node
            for node in selection["nodos"]
            if cumulative[node["id"]] < node["presupuesto_total_nodo"]
        ]
        round_budget = remaining_budget
        if policy == "gasto_uniforme":
            round_budget = min(
                remaining_budget,
                parameters["presupuesto_ruido_B"] // parameters["numero_rondas"],
            )
        elif policy == "gasto_concentrado":
            rounds_remaining = parameters["numero_rondas"] - round_index
            weight = rounds_remaining
            weight_sum = rounds_remaining * (rounds_remaining + 1) // 2
            round_budget = min(
                remaining_budget,
                (remaining_budget * weight + weight_sum - 1) // weight_sum,
            )

        if policy in {"voraz", "gasto_uniforme", "gasto_concentrado"}:
            allocation = repartir_ronda_voraz(eligible, cumulative, round_budget)
        elif policy == "programacion_dinamica":
            allocation = repartir_ronda_exacta(eligible, cumulative, round_budget)
        else:
            raise ValueError(f"Política desconocida: {policy}")

        cumulative = allocation["totales_acumulados"]
        if policy in {"gasto_uniforme", "gasto_concentrado"}:
            remaining_budget = remaining_budget - round_budget + allocation["restante"]
        else:
            remaining_budget = allocation["restante"]
        total_utility_so_far = sum(
            node["utilidad"][cumulative[node["id"]]] for node in nodes
        )
        rounds_output.append(
            {
                "ronda": round_index + 1,
                "nodos_fallidos": sorted(failed_ids),
                "seleccion": [node["id"] for node in selection["nodos"]],
                "traza_seleccion": selection["traza"],
                "intercambios_evaluados": selection["intercambios_evaluados"],
                "intercambios_aceptados": selection["intercambios_aceptados"],
                "asignacion": allocation["asignacion"],
                "unidades_gastadas": allocation["gastado"],
                "presupuesto_restante_transferido": remaining_budget,
                "utilidad_de_nodos_activos": allocation["utilidad_acumulada"],
                "utilidad_total_acumulada": total_utility_so_far,
                "detalle_politica": allocation.get("traza", allocation.get("traza_dp")),
            }
        )

    return {
        "politica": policy,
        "rondas": rounds_output,
        "totales_finales_por_nodo": cumulative,
        "presupuesto_inicial": initial_budget,
        "presupuesto_no_gastado_final": remaining_budget,
    }


def resolver_variante_2(datos: dict[str, Any]) -> dict[str, Any]:
    """Compara reparto exacto y voraz con fallas fijadas y presupuesto transferible."""
    parameters = datos["parametros"]
    nodes = datos["nodos"]
    validar_nodos(nodes)
    start = time.perf_counter()
    greedy = ejecutar_politica_rondas(datos, "voraz")
    greedy_seconds = time.perf_counter() - start
    start = time.perf_counter()
    exact = ejecutar_politica_rondas(datos, "programacion_dinamica")
    exact_seconds = time.perf_counter() - start
    start = time.perf_counter()
    uniform = ejecutar_politica_rondas(datos, "gasto_uniforme")
    uniform_seconds = time.perf_counter() - start
    start = time.perf_counter()
    concentrated = ejecutar_politica_rondas(datos, "gasto_concentrado")
    concentrated_seconds = time.perf_counter() - start
    return {
        "caso": datos.get("caso", "variante_2"),
        "variante": "selección por cobertura y reparto con fallas por ronda",
        "interpretacion_de_politicas": [
            "En cada ronda se eligen hasta k nodos disponibles con voraz de cobertura máxima.",
            "Se comparan dos políticas de reparto: ganancia marginal voraz y programación dinámica exacta.",
            "También se comparan gasto uniforme floor(B/T) y gasto concentrado proporcional a T-t+1.",
            "El presupuesto no gastado se transfiere íntegro a la siguiente ronda.",
            "El límite de cada nodo es acumulado entre rondas.",
            "Si fallas incluye q, se generan con semilla fija; si contiene por_ronda, se aplican exactamente.",
        ],
        "politica_voraz": greedy,
        "politica_exacta_dp": exact,
        "politica_gasto_uniforme": uniform,
        "politica_gasto_concentrado": concentrated,
        "tiempo_voraz_segundos": round(greedy_seconds, 9),
        "tiempo_dp_segundos": round(exact_seconds, 9),
        "tiempo_gasto_uniforme_segundos": round(uniform_seconds, 9),
        "tiempo_gasto_concentrado_segundos": round(concentrated_seconds, 9),
    }


def calcular_grados_grafo(nodos: list[dict[str, Any]], aristas: list[dict[str, str]]) -> dict[str, int]:
    """Cuenta el número de vecinos de cada nodo en un grafo no dirigido."""
    degrees = {node["id"]: 0 for node in nodos}
    known_ids = set(degrees)
    seen = set()
    for edge in aristas:
        left, right = edge["u"], edge["v"]
        if left not in known_ids or right not in known_ids or left == right:
            raise ValueError(f"Arista no válida: {edge}")
        pair = frozenset((left, right))
        if pair in seen:
            raise ValueError(f"Arista repetida: {left}-{right}")
        seen.add(pair)
        degrees[left] += 1
        degrees[right] += 1
    return degrees


def iterar_asignaciones(
    nodes: list[dict[str, Any]], budget: int
) -> Iterator[dict[str, int]]:
    """Genera, una por una, asignaciones enteras que gastan exactamente B."""

    def visit(
        index: int, remaining: int, current: dict[str, int]
    ) -> Iterator[dict[str, int]]:
        if index == len(nodes):
            if remaining == 0:
                yield current.copy()
            return
        node = nodes[index]
        maximum = min(node["presupuesto_total_nodo"], remaining)
        for amount in range(maximum + 1):
            current[node["id"]] = amount
            yield from visit(index + 1, remaining - amount, current)
        current.pop(node["id"], None)

    yield from visit(0, budget, {})


def utilidad_aditiva(
    nodes: list[dict[str, Any]],
    allocation: dict[str, int],
    degrees: dict[str, int],
    h: list[int],
    gamma: float,
) -> float:
    """Modelo propuesto: utilidad local más bonificación aditiva por cada vecino."""
    total = 0.0
    for node in nodes:
        amount = allocation[node["id"]]
        total += node["utilidad"][amount]
        total += gamma * degrees[node["id"]] * h[amount]
    return total


def utilidad_competencia(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, str]],
    allocation: dict[str, int],
    gamma: float,
) -> float:
    """Modelo propuesto: se penaliza el producto de utilidades en nodos vecinos."""
    by_id = {node["id"]: node for node in nodes}
    node_utilities = {
        node["id"]: node["utilidad"][allocation[node["id"]]]
        for node in nodes
    }
    total = sum(node_utilities.values())
    for edge in edges:
        total -= gamma * node_utilities[edge["u"]] * node_utilities[edge["v"]]
    return total


def mejorar_asignacion_por_intercambio_vecinal(
    nodos: list[dict[str, Any]],
    aristas: list[dict[str, str]],
    asignacion_inicial: dict[str, int],
    evaluar_utilidad: Callable[[dict[str, int]], float],
) -> dict[str, Any]:
    """Ajusta un reparto ya construido moviendo unidades entre vecinos.

    Acepta la primera transferencia factible que mejora la utilidad y repite
    hasta que no encuentre ninguna. Este ajuste se ejecuta después del reparto
    voraz completo; no forma parte del ciclo que elige cada siguiente unidad.
    """
    topes = {
        nodo["id"]: nodo["presupuesto_total_nodo"]
        for nodo in nodos
    }
    asignacion = asignacion_inicial.copy()
    traza = []
    movimientos_factibles_evaluados = 0

    while True:
        utilidad_antes = evaluar_utilidad(asignacion)
        movimiento = None

        for arista in aristas:
            # Se prueban las dos direcciones porque las aristas son no dirigidas.
            for origen, destino in (
                (arista["u"], arista["v"]),
                (arista["v"], arista["u"]),
            ):
                # El origen debe tener una unidad y el destino debe tener espacio.
                if asignacion[origen] == 0 or asignacion[destino] >= topes[destino]:
                    continue
                movimientos_factibles_evaluados += 1
                # La copia permite evaluar el cambio sin alterar el reparto actual.
                candidata = asignacion.copy()
                candidata[origen] -= 1
                candidata[destino] += 1
                utilidad_candidata = evaluar_utilidad(candidata)
                if utilidad_candidata > utilidad_antes + 1e-12:
                    movimiento = (origen, destino, candidata, utilidad_candidata)
                    break
            if movimiento is not None:
                break

        if movimiento is None:
            # Ninguna transferencia vecinal factible aumentó la utilidad.
            break

        origen, destino, asignacion, utilidad_despues = movimiento
        traza.append(
            {
                "paso": len(traza) + 1,
                "nodo_origen": origen,
                "nodo_destino": destino,
                "utilidad_antes": utilidad_antes,
                "utilidad_despues": utilidad_despues,
                "asignacion": asignacion.copy(),
            }
        )

    return {
        "asignacion": asignacion,
        "utilidad": evaluar_utilidad(asignacion),
        "traza": traza,
        "intercambios_realizados": len(traza),
        "movimientos_factibles_evaluados": movimientos_factibles_evaluados,
    }


def asignacion_aditiva_exacta(
    nodes: list[dict[str, Any]],
    budget: int,
    degrees: dict[str, int],
    h: list[int],
    gamma: float,
) -> dict[str, Any]:
    """DP exacta para la utilidad aditiva, que es separable por nodo."""
    states: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for node in nodes:
        next_states = {}
        degree_bonus = gamma * degrees[node["id"]]
        for spent, (value, amounts) in states.items():
            maximum = min(node["presupuesto_total_nodo"], budget - spent)
            for amount in range(maximum + 1):
                new_spent = spent + amount
                node_value = node["utilidad"][amount] + degree_bonus * h[amount]
                candidate = (value + node_value, amounts + (amount,))
                if new_spent not in next_states or candidate[0] > next_states[new_spent][0]:
                    next_states[new_spent] = candidate
        states = next_states
    if budget not in states:
        raise ValueError("No existe una asignación que use exactamente el presupuesto.")
    amounts = states[budget][1]
    allocation = {node["id"]: amounts[index] for index, node in enumerate(nodes)}
    return {
        "asignacion": allocation,
        "utilidad": utilidad_aditiva(nodes, allocation, degrees, h, gamma),
        "estados_dp_finales": len(states),
    }


def asignacion_aditiva_voraz(
    nodes: list[dict[str, Any]],
    budget: int,
    degrees: dict[str, int],
    h: list[int],
    gamma: float,
) -> dict[str, Any]:
    """Voraz por máxima ganancia marginal de la función aditiva."""
    allocation = {node["id"]: 0 for node in nodes}
    queue = []
    for node in nodes:
        if node["presupuesto_total_nodo"] == 0:
            continue
        next_gain = node["utilidad"][1] - node["utilidad"][0]
        next_gain += gamma * degrees[node["id"]] * (h[1] - h[0])
        queue.append((-next_gain, node["id"], node))
    heapq.heapify(queue)
    trace = []

    for unit_number in range(1, budget + 1):
        if not queue:
            raise ValueError("No hay capacidad suficiente para gastar el presupuesto.")
        negative_gain, _, node = heapq.heappop(queue)
        amount_before = allocation[node["id"]]
        allocation[node["id"]] += 1
        trace.append(
            {
                "unidad": unit_number,
                "nodo": node["id"],
                "ganancia_marginal": round(-negative_gain, 6),
                "asignado_al_nodo": allocation[node["id"]],
            }
        )
        amount_after = allocation[node["id"]]
        if amount_after < node["presupuesto_total_nodo"]:
            next_gain = (
                node["utilidad"][amount_after + 1]
                - node["utilidad"][amount_after]
            )
            next_gain += gamma * degrees[node["id"]] * (
                h[amount_after + 1] - h[amount_after]
            )
            heapq.heappush(queue, (-next_gain, node["id"], node))

    return {
        "asignacion": allocation,
        "utilidad": utilidad_aditiva(nodes, allocation, degrees, h, gamma),
        "traza": trace,
    }


def resolver_modelo_aditivo(caso: dict[str, Any]) -> dict[str, Any]:
    """Compara el voraz y la DP con el óptimo de referencia de la variante aditiva."""
    parameters = caso["parametros"]
    nodes = caso["nodos"]
    budget = parameters["presupuesto_ruido_B"]
    gamma = parameters["gamma"]
    validar_presupuesto(budget, "El presupuesto de ruido aditivo")
    if gamma < 0:
        raise ValueError("gamma no puede ser negativo.")
    validar_tablas_utilidad(nodes)
    degrees = calcular_grados_grafo(nodes, caso["grafo"])
    h = caso["h"]
    maximum_capacity = max(node["presupuesto_total_nodo"] for node in nodes)
    if not isinstance(h, list) or len(h) <= maximum_capacity:
        raise ValueError("La tabla h debe incluir un valor para cada asignación permitida.")
    validar_tabla_concava(h, "h")
    start = time.perf_counter()
    greedy = asignacion_aditiva_voraz(nodes, budget, degrees, h, gamma)
    greedy_seconds = time.perf_counter() - start
    start = time.perf_counter()
    exact = asignacion_aditiva_exacta(nodes, budget, degrees, h, gamma)
    exact_seconds = time.perf_counter() - start
    start = time.perf_counter()
    # Se mejora el reparto voraz ya completo; no se modifica su cola por unidad.
    local_search = mejorar_asignacion_por_intercambio_vecinal(
        nodes,
        caso["grafo"],
        greedy["asignacion"],
        lambda asignacion: utilidad_aditiva(
            nodes, asignacion, degrees, h, gamma
        ),
    )
    local_search_seconds = time.perf_counter() - start
    return {
        "variante": "grafo aditivo",
        "modelo_propuesto": "U(x)=sum_i u_i(x_i)+gamma*sum_(i,j) (h(x_i)+h(x_j)); equivalente a sum_i[u_i(x_i)+gamma*grado(i)*h(x_i)].",
        "voraz": greedy,
        "heuristica_regla_1_intercambio_vecinal": local_search,
        "optimo_dp": exact,
        "razon_voraz_vs_optimo": round(greedy["utilidad"] / exact["utilidad"], 6)
        if exact["utilidad"]
        else 1.0,
        "tiempo_voraz_segundos": round(greedy_seconds, 9),
        "tiempo_intercambio_vecinal_segundos": round(local_search_seconds, 9),
        "tiempo_dp_segundos": round(exact_seconds, 9),
    }


def asignacion_competencia_por_haz(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, str]],
    budget: int,
    gamma: float,
) -> dict[str, Any]:
    """Busca por haz una asignación competitiva sin enumerar el espacio completo.

    Conserva una franja limitada de mejores estados parciales. Cada estado
    agrega una unidad a un nodo que todavía tiene capacidad. El parámetro de
    calidad es la utilidad conjunta del modelo, no una ganancia local aislada.
    """
    beam_width = max(8, 2 * len(nodes))
    initial = {node["id"]: 0 for node in nodes}
    beam = [initial]
    trace = []

    for unit_number in range(1, budget + 1):
        candidates: dict[tuple[int, ...], dict[str, int]] = {}
        for allocation in beam:
            for node in nodes:
                node_id = node["id"]
                if allocation[node_id] >= node["presupuesto_total_nodo"]:
                    continue
                expanded = allocation.copy()
                expanded[node_id] += 1
                key = tuple(expanded[node["id"]] for node in nodes)
                candidates[key] = expanded

        ranked = sorted(
            candidates.values(),
            key=lambda allocation: (
                -utilidad_competencia(nodes, edges, allocation, gamma),
                tuple(-allocation[node["id"]] for node in nodes),
                tuple(node["id"] for node in nodes),
            ),
        )
        beam = ranked[:beam_width]
        best = beam[0]
        trace.append(
            {
                "unidad": unit_number,
                "estado_mejor": best.copy(),
                "utilidad": round(
                    utilidad_competencia(nodes, edges, best, gamma),
                    6,
                ),
            }
        )

    best = beam[0]
    return {
        "asignacion": best,
        "utilidad": utilidad_competencia(nodes, edges, best, gamma),
        "traza": trace,
        "anchura_haz": beam_width,
    }


def resolver_modelo_competencia(caso: dict[str, Any]) -> dict[str, Any]:
    """Compara voraz marginal dinámico contra enumeración exacta."""
    parameters = caso["parametros"]
    nodes = caso["nodos"]
    edges = caso["grafo"]
    budget = parameters["presupuesto_ruido_B"]
    gamma = parameters["gamma"]
    validar_presupuesto(budget, "El presupuesto de competencia")
    if gamma < 0:
        raise ValueError("gamma no puede ser negativo.")
    validar_tablas_utilidad(nodes)
    calcular_grados_grafo(nodes, edges)

    start = time.perf_counter()
    allocation = {node["id"]: 0 for node in nodes}
    greedy_trace = []
    for unit_number in range(1, budget + 1):
        best_node = None
        best_marginal = -math.inf
        current_value = utilidad_competencia(nodes, edges, allocation, gamma)
        for node in nodes:
            node_id = node["id"]
            if allocation[node_id] >= node["presupuesto_total_nodo"]:
                continue
            allocation[node_id] += 1
            marginal = utilidad_competencia(nodes, edges, allocation, gamma) - current_value
            allocation[node_id] -= 1
            if marginal > best_marginal or (
                math.isclose(marginal, best_marginal)
                and (best_node is None or node_id < best_node["id"])
            ):
                best_node = node
                best_marginal = marginal
        if best_node is None:
            raise ValueError("No hay capacidad suficiente para gastar el presupuesto.")
        allocation[best_node["id"]] += 1
        greedy_trace.append(
            {
                "unidad": unit_number,
                "nodo": best_node["id"],
                "ganancia_marginal_total": round(best_marginal, 6),
                "asignacion_parcial": allocation.copy(),
            }
        )
    greedy_seconds = time.perf_counter() - start
    greedy_value = utilidad_competencia(nodes, edges, allocation, gamma)

    start = time.perf_counter()
    # El intercambio vecinal es un refinamiento posterior a asignar las B unidades.
    local_search = mejorar_asignacion_por_intercambio_vecinal(
        nodes,
        edges,
        allocation,
        lambda asignacion: utilidad_competencia(
            nodes, edges, asignacion, gamma
        ),
    )
    local_search_seconds = time.perf_counter() - start

    heuristic = None
    heuristic_seconds = None
    if len(nodes) <= MAX_EXACT_GRAPH_NODES:
        start = time.perf_counter()
        heuristic = asignacion_competencia_por_haz(nodes, edges, budget, gamma)
        heuristic_seconds = time.perf_counter() - start

    optimal_value = None
    optimal_allocation = None
    feasible_count = None
    exact_seconds = None
    if len(nodes) <= MAX_EXACT_GRAPH_NODES:
        start = time.perf_counter()
        optimal_value = -math.inf
        feasible_count = 0
        for candidate in iterar_asignaciones(nodes, budget):
            feasible_count += 1
            value = utilidad_competencia(nodes, edges, candidate, gamma)
            candidate_tie_break = tuple(-candidate[node["id"]] for node in nodes)
            current_tie_break = (
                tuple(-optimal_allocation[node["id"]] for node in nodes)
                if optimal_allocation is not None
                else None
            )
            if value > optimal_value or (
                math.isclose(value, optimal_value)
                and (
                    current_tie_break is None
                    or candidate_tie_break > current_tie_break
                )
            ):
                optimal_value = value
                optimal_allocation = candidate
        if optimal_allocation is None:
            raise ValueError(
                "No existe una asignación que use exactamente el presupuesto."
            )
        exact_seconds = time.perf_counter() - start

    return {
        "variante": "grafo con competencia",
        "modelo_propuesto": "U(x)=sum_i u_i(x_i)-gamma*sum_(i,j) u_i(x_i)*u_j(x_j).",
        "voraz": {
            "asignacion": allocation,
            "utilidad": greedy_value,
            "traza": greedy_trace,
        },
        "heuristica_propuesta_busqueda_por_haz": heuristic,
        "heuristica_regla_1_intercambio_vecinal": local_search,
        "heuristica_alcanza_optimo": math.isclose(
            heuristic["utilidad"], optimal_value
        ) if heuristic is not None and optimal_value is not None else None,
        "optimo_exacto_referencia": (
            {
                "asignacion": optimal_allocation,
                "utilidad": optimal_value,
                "asignaciones_factibles_evaluadas": feasible_count,
            }
            if optimal_allocation is not None
            else None
        ),
        "referencia_exacta_omitida_por_tamano": optimal_allocation is None,
        "voraz_alcanza_optimo": (
            math.isclose(greedy_value, optimal_value)
            if optimal_value is not None
            else None
        ),
        "tiempo_voraz_segundos": round(greedy_seconds, 9),
        "tiempo_intercambio_vecinal_segundos": round(
            local_search_seconds, 9
        ),
        "tiempo_heuristica_segundos": (
            round(heuristic_seconds, 9)
            if heuristic_seconds is not None
            else None
        ),
        "tiempo_exacto_segundos": (
            round(exact_seconds, 9) if exact_seconds is not None else None
        ),
    }


def resolver_variante_3(datos: dict[str, Any]) -> dict[str, Any]:
    """Resuelve ambos modelos de interacción incluidos en el tercer archivo."""
    return {
        "caso": datos.get("caso", "variante_3"),
        "supuesto_modelado": (
            "Las fórmulas aditiva y de competencia no aparecen en los datos; "
            "se proponen y etiquetan en cada subresultado."
        ),
        "aditivo": resolver_modelo_aditivo(datos["aditivo"]),
        "competencia": resolver_modelo_competencia(datos["competencia"]),
    }


def resolver_archivo(ruta: Path) -> dict[str, Any]:
    """Detecta la variante en el JSON y llama al solucionador correspondiente."""
    data = cargar_json(ruta)
    if "aditivo" in data and "competencia" in data:
        return resolver_variante_3(data)

    variant_name = data.get("parametros", {}).get("variante")
    if variant_name == "costos_participacion":
        return resolver_variante_1(data)
    if variant_name == "rondas_con_fallas":
        return resolver_variante_2(data)
    raise ValueError(f"No se reconoce el formato de variante en {ruta.name}.")


def imprimir_resumen_variante(numero: int, resultado: dict[str, Any]) -> None:
    """Muestra en consola las selecciones, utilidades y tiempos importantes."""
    if numero == 1:
        heuristica = resultado["heuristica"]
        print("\nVariante 1: costos de participación")
        print(
            f"  Subconjunto: {', '.join(heuristica['nodos']) or '(vacío)'}"
        )
        print(
            f"  Cobertura: {heuristica['cobertura']} elementos; "
            f"costo: {heuristica['costo']} / {resultado['presupuesto']}"
        )
        print(
            f"  Tiempo del voraz: "
            f"{resultado['tiempo_voraz_segundos']:.6f} s"
        )
        if resultado["referencia_exacta_calculada"]:
            print(
                f"  Óptimo exacto de referencia: "
                f"{resultado['optimo_exacto_referencia']['cobertura']}"
            )
            print(
                f"  Razón observada: "
                f"{resultado['razon_observada_vs_optimo']:.4f}"
            )
        else:
            print(
                "  Referencia exacta omitida: "
                f"{resultado['traza_exhaustiva']['subconjuntos_totales']:,} "
                "subconjuntos; no se reporta razón observada."
            )
        return

    if numero == 2:
        politicas = (
            ("Voraz", "politica_voraz", "tiempo_voraz_segundos"),
            ("DP exacta", "politica_exacta_dp", "tiempo_dp_segundos"),
            (
                "Gasto uniforme",
                "politica_gasto_uniforme",
                "tiempo_gasto_uniforme_segundos",
            ),
            (
                "Gasto concentrado",
                "politica_gasto_concentrado",
                "tiempo_gasto_concentrado_segundos",
            ),
        )
        print("\nVariante 2: rondas con fallas")
        for etiqueta, clave, clave_tiempo in politicas:
            politica = resultado[clave]
            rondas = politica["rondas"]
            utilidad_final = (
                rondas[-1]["utilidad_total_acumulada"] if rondas else 0
            )
            print(
                f"  {etiqueta}: utilidad final={utilidad_final}; "
                f"saldo={politica['presupuesto_no_gastado_final']}; "
                f"tiempo={resultado[clave_tiempo]:.6f} s"
            )
            for ronda in rondas:
                print(
                    f"    Ronda {ronda['ronda']}: "
                    f"nodos={','.join(ronda['seleccion']) or '(ninguno)'}; "
                    f"fallas={len(ronda['nodos_fallidos'])}; "
                    f"intercambios={ronda['intercambios_aceptados']}/"
                    f"{ronda['intercambios_evaluados']}; "
                    f"gasto={ronda['unidades_gastadas']}; "
                    f"saldo acumulado={ronda['presupuesto_restante_transferido']}"
                )
        return

    if numero == 3:
        print("\nVariante 3: grafo e intercambios entre vecinos")
        for clave, etiqueta in (
            ("aditivo", "Aditivo"),
            ("competencia", "Competencia"),
        ):
            modelo = resultado[clave]
            local = modelo["heuristica_regla_1_intercambio_vecinal"]
            nodos_con_presupuesto = {
                nodo: cantidad
                for nodo, cantidad in local["asignacion"].items()
                if cantidad
            }
            print(
                f"  {etiqueta}: utilidad={local['utilidad']}; "
                f"intercambios={local['intercambios_realizados']}; "
                f"movimientos factibles evaluados="
                f"{local['movimientos_factibles_evaluados']}; "
                f"tiempo={modelo['tiempo_intercambio_vecinal_segundos']:.6f} s; "
                f"asignación={nodos_con_presupuesto}"
            )
            if modelo.get("referencia_exacta_omitida_por_tamano"):
                print("    Referencia exacta omitida por tamaño de instancia.")
            if modelo.get("optimo_dp") is not None:
                print(
                    f"    DP aditiva: utilidad={modelo['optimo_dp']['utilidad']}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ejecuta las variantes G2 y guarda resultados con trazas."
    )
    parser.add_argument(
        "--entrada-dir",
        type=Path,
        default=Path("docs/g2"),
        help="Carpeta que contiene variante_1.json, variante_2.json y variante_3.json.",
    )
    parser.add_argument(
        "--salida-dir",
        type=Path,
        default=Path("resultados_g2"),
        help="Carpeta donde se escribirán los resultados JSON.",
    )
    parser.add_argument(
        "--variantes",
        nargs="+",
        type=int,
        choices=(1, 2, 3),
        default=(1, 2, 3),
        help="Números de las variantes que se ejecutarán; por defecto, todas.",
    )
    arguments = parser.parse_args()
    arguments.salida_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for index in dict.fromkeys(arguments.variantes):
        filename = f"variante_{index}.json"
        result = resolver_archivo(arguments.entrada_dir / filename)
        all_results[filename] = result
        imprimir_resumen_variante(index, result)
        destination = arguments.salida_dir / f"resultado_variante_{index}.json"
        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Generado: {destination}")

    combined_path = arguments.salida_dir / "resultados_completos.json"
    combined_path.write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Generado: {combined_path}")


if __name__ == "__main__":
    main()