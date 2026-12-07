"""Pruebas de regresión para los casos oficiales de las variantes G2."""

import unittest
from pathlib import Path

from red_g2 import resolver_instancia
from solucion_variantes import (
    repartir_ronda_exacta,
    asignacion_competencia_por_haz,
    seleccion_cobertura_voraz,
    resolver_modelo_aditivo,
    resolver_modelo_competencia,
    resolver_archivo,
    resolver_variante_1,
    resolver_variante_2,
    mejorar_asignacion_por_intercambio_vecinal,
)


ROOT = Path(__file__).parent
CASES = ROOT / "docs" / "g2"
BASE_CASE = ROOT / "entrada_G2_red_15_nodos.json"


class PruebasCasoOriginal(unittest.TestCase):
    def test_ganancia_voraz_cupo_fijo(self) -> None:
        result = resolver_instancia(BASE_CASE)["resultado"]
        selection = result["seleccion_cupo_fijo_sin_costos"]

        self.assertGreaterEqual(
            selection["razon_observada_vs_optimo"],
            1 - 1 / 2.718281828459045,
        )
        self.assertEqual(len(selection["voraz"]["traza_decisiones_voraces"]), 5)
        self.assertEqual(len(result["traza_todos_los_grupos"]), 3003)
        self.assertEqual(
            sum(result["restricciones"].values()),
            4,
        )


class PruebasVarianteUno(unittest.TestCase):
    def test_presupuesto_y_aproximacion_vs_optimo(self) -> None:
        result = resolver_archivo(CASES / "variante_1.json")
        greedy = result["heuristica"]
        exact = result["optimo_exacto_referencia"]

        self.assertLessEqual(greedy["costo"], result["presupuesto"])
        self.assertLessEqual(greedy["cobertura"], exact["cobertura"])
        self.assertGreaterEqual(
            result["razon_observada_vs_optimo"],
            (1 - 1 / 2.718281828459045) / 2,
        )

    def test_presupuesto_cero_devuelve_seleccion_vacia(self) -> None:
        data = {
            "parametros": {"presupuesto_participacion_W": 0},
            "nodos": [
                {"id": "N01", "costo_participacion": 1, "cubre": ["e1"]}
            ],
        }

        result = resolver_variante_1(data)

        self.assertEqual(result["heuristica"]["nodos"], [])
        self.assertEqual(result["optimo_exacto_referencia"]["cobertura"], 0)

    def test_empate_exacto_prefiere_menor_costo(self) -> None:
        data = {
            "parametros": {"presupuesto_participacion_W": 5},
            "nodos": [
                {
                    "id": "N01",
                    "costo_participacion": 5,
                    "cubre": ["e1", "e2"],
                },
                {
                    "id": "N02",
                    "costo_participacion": 2,
                    "cubre": ["e1", "e2"],
                },
            ],
        }

        result = resolver_variante_1(data)

        self.assertEqual(result["optimo_exacto_referencia"]["nodos"], ["N02"])
        self.assertEqual(result["optimo_exacto_referencia"]["costo"], 2)

    def test_referencia_grandeomite_bitacora_exponencial(self) -> None:
        data = {
            "parametros": {"presupuesto_participacion_W": 1},
            "nodos": [
                {
                    "id": f"N{index:02d}",
                    "costo_participacion": 1,
                    "cubre": [f"e{index:02d}"],
                }
                for index in range(13)
            ],
        }

        result = resolver_variante_1(data)

        self.assertIsNone(
            result["optimo_exacto_referencia"]["traza_candidatos"]
        )
        self.assertFalse(
            result["traza_exhaustiva"]["bitacora_completa_incluida"]
        )

    def test_instancia_de_cincuenta_nodos_omite_busqueda_exponencial(self) -> None:
        data = {
            "parametros": {"presupuesto_participacion_W": 10},
            "nodos": [
                {
                    "id": f"N{index:02d}",
                    "costo_participacion": 1,
                    "cubre": [f"e{index:02d}"],
                }
                for index in range(50)
            ],
        }

        result = resolver_variante_1(data)

        self.assertIsNone(result["optimo_exacto_referencia"])
        self.assertIsNone(result["razon_observada_vs_optimo"])
        self.assertEqual(
            result["traza_exhaustiva"]["subconjuntos_totales"],
            1 << 50,
        )
        self.assertLessEqual(result["heuristica"]["costo"], 10)


class PruebasVarianteDos(unittest.TestCase):
    def test_fallas_transferencia_y_politicas(self) -> None:
        result = resolver_archivo(CASES / "variante_2.json")
        greedy = result["politica_voraz"]
        exact = result["politica_exacta_dp"]

        self.assertEqual(greedy["rondas"][0]["nodos_fallidos"], ["N09", "N10"])
        self.assertEqual(greedy["rondas"][0]["seleccion"], ["N01", "N02", "N03", "N04"])
        self.assertEqual(greedy["rondas"][0]["unidades_gastadas"], 4)
        self.assertEqual(greedy["rondas"][0]["presupuesto_restante_transferido"], 11)
        self.assertEqual(greedy["rondas"][1]["unidades_gastadas"], 11)
        self.assertEqual(greedy["presupuesto_no_gastado_final"], 0)
        self.assertEqual(
            greedy["totales_finales_por_nodo"],
            exact["totales_finales_por_nodo"],
        )
        self.assertEqual(
            [round_data["asignacion"] for round_data in greedy["rondas"]],
            [round_data["asignacion"] for round_data in exact["rondas"]],
        )
        self.assertEqual(
            greedy["rondas"][-1]["utilidad_total_acumulada"],
            exact["rondas"][-1]["utilidad_total_acumulada"],
        )

    def test_asignacion_exacta_conserva_saldo_si_ganancia_es_cero(self) -> None:
        nodes = [
            {
                "id": "N01",
                "presupuesto_total_nodo": 1,
                "utilidad": [0, 0],
            }
        ]
        result = repartir_ronda_exacta(nodes, {"N01": 0}, budget=1)

        self.assertEqual(result["gastado"], 0)
        self.assertEqual(result["restante"], 1)
        self.assertEqual(result["asignacion"], {"N01": 0})

    def test_seleccion_usa_utilidad_si_cobertura_esta_repetida(self) -> None:
        nodes = [
            {
                "id": node_id,
                "cubre": ["e1"],
                "presupuesto_total_nodo": 1,
                "utilidad": [0, marginal],
            }
            for node_id, marginal in [("N01", 5), ("N02", 8), ("N03", 3)]
        ]

        result = seleccion_cobertura_voraz(
            nodes,
            {"N01", "N02", "N03"},
            cupo=2,
            prior_allocations={"N01": 0, "N02": 0, "N03": 0},
        )

        self.assertEqual([node["id"] for node in result["nodos"]], ["N01", "N02"])
        self.assertEqual(
            result["traza"][1]["criterio"],
            "utilidad_de_ruido_sin_nueva_cobertura",
        )

    def test_fallas_probabilisticas_son_reproducibles(self) -> None:
        data = {
            "caso": "q_control",
            "semilla": 77,
            "parametros": {
                "numero_nodos": 2,
                "numero_rondas": 2,
                "cupo_participantes_por_ronda_k": 1,
                "presupuesto_ruido_B": 4,
            },
            "fallas": {"modo": "probabilista", "q": 0.5},
            "nodos": [
                {
                    "id": "N01",
                    "presupuesto_total_nodo": 2,
                    "utilidad": [0, 3, 5],
                    "cubre": ["e1"],
                },
                {
                    "id": "N02",
                    "presupuesto_total_nodo": 2,
                    "utilidad": [0, 2, 4],
                    "cubre": ["e2"],
                },
            ],
        }

        first = resolver_variante_2(data)
        second = resolver_variante_2(data)

        self.assertEqual(
            first["politica_gasto_uniforme"]["rondas"][0]["nodos_fallidos"],
            second["politica_gasto_uniforme"]["rondas"][0]["nodos_fallidos"],
        )
        self.assertGreaterEqual(
            first["politica_gasto_uniforme"]["presupuesto_no_gastado_final"],
            0,
        )

    def test_intercambio_de_participantes_mejora_cobertura_de_ronda(self) -> None:
        conjuntos = [
            {"id": "N00", "cubre": ["e0", "e2", "e4", "e5", "e6", "e9"]},
            {"id": "N01", "cubre": ["e2", "e9", "e11"]},
            {"id": "N02", "cubre": ["e1", "e5", "e7", "e9"]},
            {"id": "N03", "cubre": ["e2", "e5", "e7", "e10", "e11"]},
            {"id": "N04", "cubre": ["e6", "e7", "e8", "e10"]},
            {"id": "N05", "cubre": ["e0", "e4", "e6", "e8"]},
            {"id": "N06", "cubre": ["e0", "e2", "e4", "e5", "e6", "e8"]},
        ]

        result = seleccion_cobertura_voraz(
            conjuntos,
            {nodo["id"] for nodo in conjuntos},
            cupo=3,
            prior_allocations={},
        )

        self.assertEqual(result["cobertura"], 11)
        self.assertTrue(
            any(
                paso.get("criterio") == "intercambio_local_mejora_estricta"
                for paso in result["traza"]
            )
        )
        self.assertGreater(result["intercambios_evaluados"], 0)
        self.assertGreater(result["intercambios_aceptados"], 0)


class PruebasVarianteTres(unittest.TestCase):
    def test_modelo_aditivo_es_optimo_con_voraz(self) -> None:
        result = resolver_archivo(CASES / "variante_3.json")["aditivo"]

        self.assertAlmostEqual(
            result["voraz"]["utilidad"],
            result["optimo_dp"]["utilidad"],
        )
        self.assertEqual(sum(result["voraz"]["asignacion"].values()), 8)

    def test_modelo_aditivo_admite_nodos_sin_capacidad(self) -> None:
        case = {
            "parametros": {"presupuesto_ruido_B": 1, "gamma": 0.5},
            "nodos": [
                {"id": "N01", "presupuesto_total_nodo": 0, "utilidad": [0]},
                {"id": "N02", "presupuesto_total_nodo": 2, "utilidad": [0, 5, 8]},
            ],
            "grafo": [{"u": "N01", "v": "N02"}],
            "h": [0, 2, 3],
        }

        result = resolver_modelo_aditivo(case)

        self.assertEqual(result["voraz"]["asignacion"], {"N01": 0, "N02": 1})
        self.assertEqual(
            result["voraz"]["asignacion"],
            result["optimo_dp"]["asignacion"],
        )

    def test_modelo_aditivo_rechaza_tabla_h_no_concava(self) -> None:
        case = {
            "parametros": {"presupuesto_ruido_B": 1, "gamma": 0.5},
            "nodos": [
                {"id": "N01", "presupuesto_total_nodo": 2, "utilidad": [0, 1, 2]}
            ],
            "grafo": [],
            "h": [0, 1, 3],
        }

        with self.assertRaisesRegex(ValueError, "h.*decrecientes"):
            resolver_modelo_aditivo(case)

    def test_competencia_muestra_que_voraz_puede_fallar(self) -> None:
        result = resolver_archivo(CASES / "variante_3.json")["competencia"]

        self.assertFalse(result["voraz_alcanza_optimo"])
        self.assertLess(
            result["voraz"]["utilidad"],
            result["optimo_exacto_referencia"]["utilidad"],
        )
        self.assertEqual(
            sum(result["optimo_exacto_referencia"]["asignacion"].values()),
            2,
        )

    def test_control_competencia_por_haz_alcanza_nueve(self) -> None:
        case = {
            "parametros": {"presupuesto_ruido_B": 2, "gamma": 1},
            "grafo": [{"u": "A", "v": "B"}],
            "nodos": [
                {"id": "A", "presupuesto_total_nodo": 2, "utilidad": [0, 6, 7]},
                {"id": "B", "presupuesto_total_nodo": 2, "utilidad": [0, 5, 9]},
            ],
        }
        result = resolver_modelo_competencia(case)

        self.assertEqual(result["voraz"]["asignacion"], {"A": 2, "B": 0})
        self.assertEqual(result["voraz"]["utilidad"], 7)
        self.assertEqual(
            result["heuristica_propuesta_busqueda_por_haz"]["asignacion"],
            {"A": 0, "B": 2},
        )
        self.assertEqual(
            result["heuristica_propuesta_busqueda_por_haz"]["utilidad"],
            9,
        )

    def test_intercambio_de_unidad_vecinal_mejora_utilidad(self) -> None:
        nodos = [
            {"id": "A", "presupuesto_total_nodo": 2},
            {"id": "B", "presupuesto_total_nodo": 2},
        ]

        result = mejorar_asignacion_por_intercambio_vecinal(
            nodos,
            [{"u": "A", "v": "B"}],
            {"A": 1, "B": 0},
            lambda asignacion: 2 * asignacion["A"] + 5 * asignacion["B"],
        )

        self.assertEqual(result["asignacion"], {"A": 0, "B": 1})
        self.assertEqual(result["utilidad"], 5)
        self.assertEqual(result["intercambios_realizados"], 1)
        self.assertGreater(result["movimientos_factibles_evaluados"], 0)


if __name__ == "__main__":
    unittest.main()