# EquiLigandFM

> Изометричный и эквивариантный генератор 3D-лигандов для Structure-Based Drug Design (SBDD) на базе технологии Flow Matching и двудольных граф-нейросетей (Bipartite EGNN). Проект предназначен для De Novo конструирования малых молекул с высокой аффинностью к белковым мишеням с автоматической валидацией физико-химических свойств и автодокингом.

[![Tech Stack](https://img.shields.io/badge/Stack-PyTorch%20%7C%20PyG%20%7C%20FastAPI%20%7C%20Streamlit-blue)](#-технологический-стек)

## 📌 Основные возможности (Key Features)
- **Эквивариантное Flow Matching (Continuous Normalizing Flows)**: Диффузионно-подобная генерация 3D-координат и атомных типов через решение обыкновенных дифференциальных уравнений (ODE Euler Solver) с явным сохранением E(3)-эквивариантности.
- **Двудольная EGNN-архитектура (Bipartite EGNN Conv)**: Эффективное моделирование межатомных взаимодействий "белок-лиганд" и "лиганд-лиганд" без необходимости построения полносвязного графа комплексной структуры.
- **Пайплайн Reject Sampling & Post-Processing**: Автоматическая UFF-релаксация геометрии в RDKit, сборка молекулярного графа с учетом валентностей и многоуровневая фильтрация генератов (PoseBusters, QED, Synthetic Accessibility, правила Липински).
- **Оракул аффинности AutoDock Vina**: Встроенный расчет энергии связывания (Vina Score / Docking Score) прямо в процессе сэмплинга лигандов.
- **REST API на FastAPI**: Асинхронный микросервис с обработкой PDB-файлов, настраиваемыми параметрами интегратора и генерацией молекулярных файлов формата SDF.
- **Интерактивный UI на Streamlit**: Веб-интерфейс с 3D-визуализацией комплексов (py3Dmol / stmol), пользовательской настройкой координат кармана связывания и экспортом метрик в CSV.

## 🛠 Технологический стек
- **Язык / Фреймворк**: Python 3.11, PyTorch 2.8, PyTorch Geometric (PyG), FastAPI, Streamlit, Hydra (OmegaConf)
- **База данных / Хранилище**: LMDB (Lightning Memory-Mapped Database для быстрого I/O граф-структур)
- **Библиотеки и утилиты**: RDKit, Meeko, AutoDock Vina, PoseBusters, Gemmi, Py3Dmol, SciPy, Pandas, WandB, Pydantic v2
- **Инфраструктура / CI/CD**: Docker (CUDA 12.9 Runtime Base Image), Docker Compose (с поддержкой NVIDIA GPU Device Reservations)

## 🚀 Быстрый старт

### Требования (Prerequisites)
- **Python**: 3.11+
- **ОС**: Linux / WSL2 / Windows (с поддержкой CUDA)
- **Docker**: Docker Engine 24.0+ и Docker Compose v2 (с установленным `nvidia-container-toolkit`)
- **GPU**: NVIDIA GPU с поддержкой CUDA 12.9+ (рекомендуется для ускорительного сэмплинга)

### Установка и запуск

1. **Клонирование репозитория:**
   ```bash
   git clone https://github.com/TatchiMi41/EquiLigandFM.git
   cd EquiLigandFM
   ```

2. **Настройка окружения:**
   
   Создайте и активируйте виртуальное окружение Python:
   ```bash
   python -m venv venv
   # Для Linux / macOS:
   source venv/bin/activate
   # Для Windows (PowerShell):
   .\venv\Scripts\Activate.ps1
   ```

   Установите базовые зависимости:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

   *Примечание по PyTorch и PyG (для GPU acceleration):*
   ```bash
   pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
   pip install pyg_lib torch_scatter torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.8.0+cu129.html
   ```

   Скопируйте пример файла конфигурации окружения `.env.example` в `.env`:
   ```bash
   cp .env.example .env
   ```

   Пример содержимого файла `.env`:
   ```env
   HOST=0.0.0.0
   PORT=8000
   PREFERRED_DEVICE=cuda
   CHECKPOINT_PATH=checkpoints/best_model.pt
   WANDB_API_KEY=your_wandb_api_key_here
   ```

3. **Запуск проекта:**

   - **Вариант 1: Локальный запуск (API + UI)**
     
     Запустите REST API сервер FastAPI:
     ```bash
     python -m service.api
     ```
     *API откроется по адресу: `http://localhost:8000` (Документация Swagger: `http://localhost:8000/docs`).*

     В отдельном терминале запустите Streamlit интерфейс:
     ```bash
     streamlit run ui/local_app.py
     ```
     *Веб-интерфейс будет доступен по адресу: `http://localhost:8501`.*

   - **Вариант 2: Запуск в Docker Compose (GPU)**
     ```bash
     docker-compose up --build
     ```

## 📂 Структура проекта

```text
EquiLigandFM/
├── checkpoints/             # Сохраненные веса обученных моделей (.pt)
├── configs/                 # Конфигурация Hydra (config.yaml) и Pydantic Settings (service_config.py)
├── service/                 # REST API микросервис на FastAPI (service/api.py)
├── src/                     # Исходный код библиотеки и модели
│   ├── dataloaders/         # Загрузка LMDB данных CrossDocked и трансформации графов
│   ├── inference/           # Решатель ОДУ (EulerSolver) для генерации координат
│   ├── model_core/          # Архитектура EquivariantFlowNet, Bipartite EGNN слои и эмбеддинги
│   ├── oracles/             # Интеграция с AutoDock Vina для расчета энергии связывания
│   ├── schemas/             # Pydantic-модели запросов и ответов API
│   ├── services/            # Модуль генерации и многоуровневой фильтрации (GenerationPipeline)
│   ├── training/            # Обучающие лоссы Flow Matching и OTFlowMatcher
│   └── utils/               # Расчет метрик (QED, SA, Lipinski), UFF-релаксация и атомарные фичи
├── ui/                      # Веб-приложение Streamlit (ui/local_app.py)
├── overfit.py               # Скрипт проверки сходимости модели (Sanity Check / Overfit test)
├── Dockerfile               # Multi-stage сборка для CUDA 12.9 runtime
├── docker-compose.yaml      # Оркестрация обучающего контейнера с пробросом GPU
└── requirements.txt         # Зависимости проекта
```

## 📄 Лицензия (License)

Этот проект распространяется по принципам Open Source под двойной лицензией:

* **Исходный код** (скрипты обучения, архитектура EGNN, API и UI) лицензирован под **GNU General Public License v3.0** — подробности см. в файле [LICENSE-GPL](LICENSE-GPL).
* **Веса модели** (чекпоинты в `checkpoints/`) лицензированы под **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** — подробности см. в файле [LICENSE-WEIGHTS](LICENSE-WEIGHTS).

---
*English summary:*
This project is dual-licensed:
* **Code** is under [GNU GPLv3](LICENSE-GPL).
* **Model Weights / Checkpoints** are under [CC BY-SA 4.0](LICENSE-WEIGHTS).

If you modify or build upon this model, you must distribute your contributions under the same open-source terms.
