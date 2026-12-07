# ADAG 2026-B — Grupo 2: Red

Implementación reproducible del caso base de 15 nodos y de las tres variantes
de prueba del Grupo 2.

## Requisitos

- Python 3.10 o posterior.
- No requiere paquetes externos; utiliza la biblioteca estándar de Python.

## Estructura del proyecto

```text
.
├── data/
│   ├── entrada_G2_red_15_nodos.json
│   ├── variante_1.json
│   ├── variante_2.json
│   └── variante_3.json
├── resultados/
│   ├── resultado_G2.json
│   ├── variantes/
│   │   ├── resultado_variante_1.json
│   │   ├── resultado_variante_2.json
│   │   ├── resultado_variante_3.json
│   │   └── resultados_completos.json
│   └── experimentos/
│       ├── crecimiento_cobertura.csv
│       ├── crecimiento_cobertura.svg
│       ├── crecimiento_reparto_monticulo.csv
│       ├── crecimiento_reparto_monticulo.svg
│       ├── comparacion_exacto_vs_voraz.csv
│       └── comparacion_exacto_vs_voraz.svg
├── src/
│   ├── red_g2.py
│   ├── solucion_variantes.py
│   └── experimentos_g2.py
├── tests/
│   └── test_solucion_variantes.py
├── .gitignore
└── README.md
```

Los archivos de `resultados/variantes/` y `resultados/experimentos/` se generan
al ejecutar los programas correspondientes y pueden regenerarse.

## Ejecutar el caso base de 15 nodos

Desde la carpeta raíz del proyecto:

```powershell
python src\red_g2.py
```

Por defecto, lee `data\entrada_G2_red_15_nodos.json` y guarda el resultado en
`resultados\resultado_G2.json`. También se pueden especificar otras rutas:

```powershell
python src\red_g2.py data\entrada_G2_red_15_nodos.json --salida resultados\resultado_G2.json
```

El programa selecciona exactamente un grupo factible para el cupo y el límite
de costos del caso base. También entrega el reparto del presupuesto entre
rondas, las trazas y las verificaciones de restricciones.

## Ejecutar las tres variantes

Desde la raíz, el programa lee los casos de `data/` y guarda sus resultados en
`resultados/variantes/` por defecto. Las rutas se pueden indicar explícitamente:

```powershell
python src\solucion_variantes.py --entrada-dir data --salida-dir resultados\variantes
```

Se generan resultados individuales (`resultado_variante_1.json`,
`resultado_variante_2.json` y `resultado_variante_3.json`) y el archivo
combinado `resultados_completos.json`.

La solución exacta de la variante 1 enumera los subconjuntos, pero solo incluye
la bitácora completa si hay hasta 12 candidatos, para evitar archivos
exponencialmente grandes. La variante 2 compara, como interpretación operativa,
el reparto voraz por ganancia marginal y la programación dinámica exacta.

Las fórmulas de interacción de la variante 3 no aparecen en los datos recibidos.
El programa utiliza dos modelos propuestos, identificados como tales en los
resultados. La variante 2 compara también los casos de fallas fijadas y
probabilísticas, además de las políticas de reparto definidas por los casos.

## Ejecutar las pruebas

```powershell
python -m unittest discover -s tests -v
```

Las pruebas cubren las restricciones del caso base, el presupuesto y la
aproximación de la variante 1, el tratamiento de fallas y la transferencia de
presupuesto de la variante 2, y los modelos aditivo y de competencia de la
variante 3. Incluyen además controles de regresión para los casos límite de
presupuesto y asignación, y verifican que la heurística de competencia propuesta
encuentre utilidad 9 en el caso de control.

## Ejecutar el experimento de crecimiento

```powershell
python src\experimentos_g2.py --repeticiones 7 --salida-dir resultados\experimentos
```

Genera mediciones con semilla fija y reporta la mediana del número de
repeticiones indicado:

- `crecimiento_cobertura.csv` y `.svg`: voraz presupuestado para
  `N=20,40,80,160,320,640`, frente a `O(N² + N L)`.
- `crecimiento_reparto_monticulo.csv` y `.svg`: reparto voraz con montículo
  para `m=10,20,40,80,160,320`, frente a `O(m + B log m)`.
- `comparacion_exacto_vs_voraz.csv` y `.svg`: voraz presupuestado frente a
  enumeración exacta para `N=6,8,10,12,14,15`; incluye las referencias
  `O(N² + N L)` y `O(2^N (N+L))` (equivalente a `O(2^N L)` cuando `L≥N`).
  La gráfica usa escala logarítmica para mostrar ambos crecimientos.

La enumeración del experimento no guarda la bitácora exponencial, para que la
medición se concentre en resolver el problema y no en escribir la traza.
