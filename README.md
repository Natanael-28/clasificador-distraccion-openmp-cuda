# Clasificador de Distracción con OpenMP y CUDA

Proyecto de clasificación de imágenes para detectar estados de distracción, implementado en tres etapas de paralelismo progresivo: preprocesamiento con OpenMP, inferencia acelerada con CUDA y una aplicación integrada.

## Estructura del proyecto

```
clasificador-distraccion-openmp-cuda/
├── data/
│   ├── raw/
│   │   ├── clase_0/        # Imágenes: sin distracción
│   │   └── clase_1/        # Imágenes: con distracción
│   ├── train/              # Conjunto de entrenamiento
│   ├── val/                # Conjunto de validación
│   └── test/               # Conjunto de prueba
├── etapa1_openmp/          # Preprocesamiento paralelo con OpenMP
├── etapa2_cuda/            # Clasificación acelerada en GPU con CUDA
├── etapa3_app/             # Aplicación integrada final
└── reporte/                # Documentación y resultados
```

## Etapas

| Etapa | Tecnología | Descripción |
|-------|-----------|-------------|
| 1 | OpenMP (C) | Carga, redimensionado y normalización paralela de imágenes en CPU |
| 2 | CUDA (C/C++) | Extracción de características e inferencia en GPU |
| 3 | App integrada | Pipeline completo con métricas de rendimiento |

## Requisitos

- GCC con soporte OpenMP (`-fopenmp`)
- CUDA Toolkit >= 11.0
- Python >= 3.8 (scripts de utilidad y evaluación)

## Uso rápido

```bash
# Etapa 1 — preprocesamiento
cd etapa1_openmp && make && ./preprocesar

# Etapa 2 — clasificación CUDA
cd etapa2_cuda && make && ./clasificar

# Etapa 3 — aplicación completa
cd etapa3_app && make && ./app
```
