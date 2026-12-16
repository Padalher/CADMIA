<p align="center">
  <img src="docs/logo.png" alt="CADMIA" width="560">
</p>

<h3 align="center">Computational Agent-Driven Molecular Intelligence Architecture</h3>

<p align="center">

[English](README.md) · **Español**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23608477.svg)](https://doi.org/10.5281/zenodo.23608477)
[![CI](https://github.com/Padalher/CADMIA/actions/workflows/ci.yml/badge.svg)](https://github.com/Padalher/CADMIA/actions/workflows/ci.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)](pyproject.toml)

</p>

Autor: Pablo Daniel Álvarez Hernández, División Académica de Ciencias Básicas (DACB), Universidad Juárez Autónoma de Tabasco (UJAT)

Las versiones siguen [Semantic Versioning](https://semver.org/lang/es/): antes de la 1.0.0, una versión
menor puede cambiar comandos o formatos de salida, y cada cambio así queda en el changelog. La 1.0.0
marcará una interfaz pública estable.

## ¿Qué es CADMIA?

CADMIA es una suite de línea de comandos para estudiar la reactividad y la adsorción en
nanocúmulos a partir de salidas de química cuántica (ORCA y Gaussian). Lee los cálculos, obtiene
los descriptores, prepara los cálculos siguientes y registra de dónde salió cada número. Un solo
comando, `cadmia`, da acceso a todas las herramientas.

Funciones principales:

- DFT conceptual: descriptores globales (I, A, η, μ, ω) por diferencias finitas o Koopmans, y
  funciones de Fukui condensadas y descriptor dual, coincidentes con Multiwfn.
- Adsorción: configuraciones iniciales de moléculas sonda pequeñas en los sitios más reactivos,
  pre-cribado GFN2-xTB y energética de adsorción (ΔE, ΔH, ΔG, deformación e interacción).
- Estabilidad: energías de mezcla y de enlace frente a los óxidos puros, series de tamaño,
  isómeros y poblaciones de Boltzmann.
- Estructura: números de coordinación (CN, ECN), distancias de enlace, anillos, poliedros de
  coordinación y simetría puntual.
- Estructura electrónica: DOS y PDOS, potencial electrostático sobre la superficie molecular,
  espectros IR y mapas volumétricos (densidad, Fukui, Δρ). El DOS, el PDOS, el IR y las gráficas
  estructurales salen como HTML interactivo o como figuras PNG, SVG y PDF de una o dos columnas
  (`--width`).
- Cálculos: preparación de entradas, cola local secuencial y envío a SLURM, con flujos
  reanudables.
- Procedencia: resultados guardados en una base de datos SQLite local con el hash del archivo, el
  comando exacto y la versión del programa.
- Ayuda bilingüe (`--help` en inglés, `--ayuda` en español) y un reporte de texto de columnas fijas
  con todos los módulos (`reports/cadmia.out`), con resumen Markdown y tablas LaTeX bajo pedido.

### El nombre

- **Computational:** trabaja sobre las salidas de los programas de química cuántica.
- **Agent-Driven:** cada paso lo hace un agente, un módulo con una sola responsabilidad que
  registra la procedencia de lo que lee y escribe (validación, CDFT, geometría, cribado, cálculo,
  análisis, estabilidad, reporte, diagnóstico…); el orquestador (`cadmia pipeline`) los encadena.
  Los agentes son deterministas: el modelo de lenguaje opcional solo redacta texto y nunca produce
  un número.
- **Molecular:** los cúmulos y las moléculas sonda adsorbidas en ellos.
- **Intelligence:** cada decisión la guían los datos: las funciones de Fukui eligen los sitios,
  GFN2-xTB criba las configuraciones antes del DFT y los cálculos fallidos se diagnostican.
- **Architecture:** una sola suite de módulos sobre un núcleo de datos común.

## Novedades de 0.3.2

Solo lo principal; el detalle completo está en
[CHANGELOG.md](https://github.com/Padalher/CADMIA/blob/main/CHANGELOG.md) (en inglés).

- **Solvente implícito:** `prepare`, `run`, `pipeline` y `benchmark generate` aceptan `--solvent` y
  `--solvation smd|cpcm`. La revisión de nivel ahora compara también el funcional y el solvente,
  para no mezclar sin aviso energías en gas y en disolución.
- **XYZ extendido:** todo `.xyz` que escriben `geometry`, `prescreen`, `rank` y `cdft` lleva la
  energía en Hartree, la carga, la multiplicidad y las claves de la etapa, y lo leen ASE y OVITO;
  `cdft` escribe además `results/cdft_sites.xyz` con los valores CDFT por átomo como columnas.
- **Pasos de la optimización:** `cadmia xyz SALIDA --steps` escribe cada paso con su energía y sus
  fuerzas.
- **Cúmulos de un solo elemento:** `structure report` los describe (por ejemplo, B_n) con poliedros,
  anillos y un resumen del grafo de enlaces.
- **Inputs CDFT consistentes:** `prepare cdft` usa las mismas palabras clave de exactitud que la
  optimización.
- **Sin energías absurdas:** `analyze`, `stability` y `bde` se detienen si los átomos no suman.

## Lo que sigue

Planeado para las próximas versiones (puede cambiar):

- **Solvente en la base de datos del proyecto**, junto al funcional, la base y la dispersión.
- **Estilos de gráfica:** distintas formas para enlaces, ECN y DOS (barras, palitos, curvas).
- **Definiciones por módulo** en la guía; el `cadmia.out` remitirá a ellas.

## Requisitos

- Linux. CADMIA se desarrolla y se prueba en Linux, el sistema de los clústeres de cómputo; macOS y
  Windows no tienen soporte (los comandos que analizan salidas ya calculadas pueden funcionar ahí,
  sin garantía).
- Python 3.11 o posterior.
- Salidas de ORCA 6 o de Gaussian 16. ORCA solo hace falta para correr cálculos; el análisis
  funciona en cualquier equipo.
- Opcionales: `xtb` (pre-cribado), SLURM (envío de trabajos) y [MOLE](https://github.com/Padalher/MOLE)
  (`pip install mole-viewer`, visor rápido de conjuntos de estructuras).

## Inicio rápido

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Padalher/CADMIA/blob/main/examples/quickstart.ipynb)
corre los ejemplos en el navegador, sin instalar nada (cuaderno en inglés).

Desde una copia del repositorio, con las salidas de ejemplo que acompañan a las pruebas:

```bash
cadmia doctor                     # motores, dependencias y configuración
cadmia cdft --n tests/fixtures/1tial_cdft/N.out \
            --np1 tests/fixtures/1tial_cdft/N+1.out \
            --nm1 tests/fixtures/1tial_cdft/N-1.out     # descriptores + sitios reactivos ordenados
cadmia structure report tests/fixtures/1tial_orca/1tial_opt.xyz -o estructura.txt   # coordinación, enlaces, anillos
cadmia guide -es                  # la guía de uso completa
```

## Instalación, documentación y pruebas

La instalación y las pruebas son las mismas que en el [README en inglés](README.md#installation). La guía de uso en
español está en `docs/usage_guide.txt`, y cada comando documenta sus opciones con `--ayuda`.

## Cita y licencia

Si CADMIA se usa en un trabajo publicado, por favor cítalo como indica
[CITATION.cff](CITATION.cff). CADMIA es software libre, distribuido bajo la Licencia Pública General de GNU,
versión 3 o (a tu elección) cualquier versión posterior ([LICENSE](LICENSE)).

## Agradecimientos

CADMIA fue diseñado, dirigido y validado científicamente por Pablo Daniel Álvarez Hernández. Se
emplearon asistentes de código basados en IA para escribir y reestructurar partes del código, las
pruebas automatizadas y la documentación; cada cambio fue revisado y validado por el autor. Los
resultados numéricos provienen siempre de las salidas de química cuántica, nunca de un modelo de
lenguaje.

## Contacto

Errores y preguntas: [GitHub Issues](https://github.com/Padalher/CADMIA/issues).

Dudas sobre el software: contact@padalher.com

Contacto directo: Pablo Daniel Álvarez Hernández — pablo.alvarez@padalher.com — https://padalher.com
