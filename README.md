# 🚀 ML Production Pipeline - Sentiment Analysis

## Projektöversikt

Ett end-to-end ML-projekt som demonstrerar produktionsfärdigheter inom AI/ML.
Perfekt för att bygga kompetens som matchar moderna ML Engineer-roller.

## 🎯 Kompetenser du kommer lära dig

| Jobbkrav                   | Projektkompetens                  |
| -------------------------- | --------------------------------- |
| Scalable ML solutions      | Docker, FastAPI, batch processing |
| Engineering best practices | Testing, CI/CD, code quality      |
| Production-ready systems   | Model serving, API design         |
| Monitoring & debugging     | Logging, metrics, error handling  |
| Collaboration              | Git workflow, dokumentation       |

## 📁 Projektstruktur

```
sentiment-classifier/
├── data/                    # Träningsdata
├── src/
│   ├── data/               # Data processing
│   ├── models/             # ML modeller
│   ├── api/                # FastAPI endpoints
│   └── utils/              # Hjälpfunktioner
├── tests/                  # Enhetstester
├── notebooks/              # Explorativ analys
├── models/                 # Sparade modeller
├── docker/                 # Docker-filer
├── configs/                # Konfiguration
└── scripts/                # Utility scripts
```

## 🛠️ Teknologier

- **Python 3.10+**
- **scikit-learn / transformers** - ML modellering
- **FastAPI** - API för model serving
- **Docker** - Containerisering
- **pytest** - Testing
- **MLflow** - Experiment tracking
- **pandas / numpy** - Data processing

## 📚 Lärandeplan (4-6 veckor)

### Vecka 1-2: Grund & Data Pipeline

- [ ] Sätta upp utvecklingsmiljö
- [ ] Datainsamling och preprocessing
- [ ] Explorativ dataanalys (EDA)
- [ ] Feature engineering

### Vecka 3: Modellering

- [ ] Baseline modell (Logistic Regression)
- [ ] Förbättrad modell (Random Forest / XGBoost)
- [ ] Hyperparameter tuning
- [ ] Model evaluation & validation

### Vecka 4: Produktion

- [ ] Skapa FastAPI-applikation
- [ ] Containerisera med Docker
- [ ] Skriva tester
- [ ] Dokumentation

### Vecka 5-6: Avancerat (Bonus)

- [ ] MLflow för experiment tracking
- [ ] CI/CD pipeline
- [ ] Monitoring & logging
- [ ] Deployment till molnet

## 🚀 Snabbstart

```bash
# Klona och gå in i projektet
cd sentiment-classifier

# Skapa virtuell miljö
python -m venv venv
.\venv\Scripts\activate  # Windows

# Installera dependencies
pip install -r requirements.txt

# Kör tester
pytest tests/

# Starta API:et
uvicorn src.api.main:app --reload

# Bygg Docker-image
docker build -t sentiment-api .
```

## 📖 Detaljerad Guide

Se `docs/` mappen för steg-för-steg instruktioner.
