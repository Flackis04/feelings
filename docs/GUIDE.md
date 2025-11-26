# Steg-för-steg Guide: ML Production Pipeline

## Innehåll

1. [Projektöversikt](#projektöversikt)
2. [Miljöinstallation](#miljöinstallation)
3. [Fas 1: Data & Preprocessing](#fas-1-data--preprocessing)
4. [Fas 2: Modellering](#fas-2-modellering)
5. [Fas 3: API & Produktion](#fas-3-api--produktion)
6. [Fas 4: Testing & CI/CD](#fas-4-testing--cicd)
7. [Nästa steg](#nästa-steg)

---

## Projektöversikt

Detta projekt lär dig bygga en **komplett ML-pipeline** som matchar kraven för moderna ML Engineer-roller:

| Jobbkrav                           | Vad du lär dig                      |
| ---------------------------------- | ----------------------------------- |
| "Build scalable ML solutions"      | Docker, FastAPI, batch processing   |
| "Engineering best practices"       | Testing, clean code, Git workflow   |
| "Production-ready systems"         | API design, error handling, logging |
| "Monitoring & debugging"           | Logging, metrics, health checks     |
| "Collaborate with data scientists" | MLflow, dokumentation               |

---

## Miljöinstallation

### 1. Skapa virtuell miljö

```powershell
# Gå till projektmappen
cd c:\Users\BjRo\Documents\skapa2

# Skapa virtuell miljö
python -m venv venv

# Aktivera (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# Installera dependencies
pip install -r requirements.txt

# Ladda ner NLTK-data
python -c "import nltk; nltk.download('stopwords')"
```

### 2. Verifiera installation

```powershell
# Testa att allt fungerar
python -c "import sklearn; import fastapi; import pandas; print('Allt OK!')"
```

---

## Fas 1: Data & Preprocessing

### Mål

- Förstå dataflödet i en ML-pipeline
- Implementera textpreprocessing
- Feature extraction med TF-IDF

### Övningar

#### 1.1 Utforska preprocessing-modulen

Öppna `src/data/preprocessing.py` och studera:

- `TextPreprocessor` - rengör och normaliserar text
- `FeatureExtractor` - konverterar text till numeriska features

#### 1.2 Testa preprocessing

```python
# Kör i Python REPL eller en notebook
from src.data.preprocessing import TextPreprocessor, create_sample_data

# Skapa exempeldata
df = create_sample_data()
print(df.head())

# Testa preprocessing
preprocessor = TextPreprocessor()
sample_text = "This is AMAZING!!! I love it :) Check https://example.com"
cleaned = preprocessor.clean_text(sample_text)
print(f"Original: {sample_text}")
print(f"Cleaned: {cleaned}")
```

#### 1.3 Lägg till ny preprocessing-funktion (ÖVNING)

**Uppgift:** Lägg till en funktion som tar bort emojis från text.

Tips:

```python
import re
def remove_emojis(text):
    emoji_pattern = re.compile("["
        u"\U0001F600-\U0001F64F"  # emoticons
        u"\U0001F300-\U0001F5FF"  # symbols & pictographs
        "]+", flags=re.UNICODE)
    return emoji_pattern.sub(r'', text)
```

---

## Fas 2: Modellering

### Mål

- Träna en klassificeringsmodell
- Utvärdera modellprestanda
- Spara och ladda modeller

### Övningar

#### 2.1 Träna en modell

```powershell
# Från projektmappen
python scripts/train_model.py
```

Du bör se output som:

```
TRAINING RESULTS
==================================================
Model type: logistic_regression
Training Metrics:
  train_accuracy: 0.9167
  train_f1: 0.9167
Test Metrics:
  accuracy: 0.7500
  ...
```

#### 2.2 Jämför modeller (ÖVNING)

**Uppgift:** Träna både logistic regression och random forest, jämför resultaten.

```powershell
# Träna logistic regression
python scripts/train_model.py --model-type logistic_regression

# Träna random forest
python scripts/train_model.py --model-type random_forest
```

#### 2.3 Hyperparameter tuning (ÖVNING)

**Uppgift:** Implementera hyperparameter tuning med GridSearchCV.

Tips: Lägg till i `src/models/classifier.py`:

```python
from sklearn.model_selection import GridSearchCV

def tune_hyperparameters(X_train, y_train, param_grid):
    # Implementera här
    pass
```

---

## Fas 3: API & Produktion

### Mål

- Starta en FastAPI-server
- Testa endpoints
- Containerisera med Docker

### Övningar

#### 3.1 Starta API:et

```powershell
# Se till att du har en tränad modell först!
python scripts/train_model.py

# Starta API:et
uvicorn src.api.main:app --reload
```

Öppna http://localhost:8000/docs för Swagger UI.

#### 3.2 Testa endpoints

```powershell
# Hälsokontroll
curl http://localhost:8000/health

# Gör en prediktion
curl -X POST "http://localhost:8000/predict" `
  -H "Content-Type: application/json" `
  -d '{"text": "This product is amazing!"}'
```

#### 3.3 Kör med Docker

```powershell
# Bygg image
docker build -t sentiment-api .

# Kör container
docker run -p 8000:8000 sentiment-api
```

#### 3.4 Lägg till ny endpoint (ÖVNING)

**Uppgift:** Lägg till en `/stats` endpoint som returnerar:

- Antal prediktioner gjorda
- Genomsnittlig confidence
- Fördelning positiva/negativa

---

## Fas 4: Testing & CI/CD

### Mål

- Skriva enhetstester
- Köra tester med pytest
- Förstå CI/CD-pipelines

### Övningar

#### 4.1 Kör tester

```powershell
# Kör alla tester
pytest tests/ -v

# Kör med coverage
pytest tests/ --cov=src --cov-report=html
```

#### 4.2 Skriv fler tester (ÖVNING)

**Uppgift:** Lägg till tester för edge cases:

- Vad händer med väldigt lång text?
- Vad händer med text på andra språk?
- Vad händer med bara emojis?

#### 4.3 GitHub Actions (BONUS)

Skapa `.github/workflows/ci.yml`:

```yaml
name: CI

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: "3.10"
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run tests
        run: pytest tests/ -v
```

---

## Nästa steg

### Avancerade funktioner att implementera:

1. **MLflow integration**

   - Logga experiment
   - Jämför modellversioner
   - Model registry

2. **Monitoring**

   - Prometheus metrics
   - Grafana dashboards
   - Alert system

3. **Cloud deployment**

   - AWS/Azure/GCP
   - Kubernetes
   - Auto-scaling

4. **Avancerade modeller**
   - BERT/Transformers
   - Fine-tuning
   - Model distillation

### Resurser

- [FastAPI dokumentation](https://fastapi.tiangolo.com/)
- [scikit-learn dokumentation](https://scikit-learn.org/)
- [Docker dokumentation](https://docs.docker.com/)
- [MLflow dokumentation](https://mlflow.org/docs/latest/index.html)

---

## Tips för jobbintervjun

När du presenterar detta projekt, lyft fram:

1. **Technical depth**: Förklara varför du valde TF-IDF över andra metoder
2. **Production thinking**: Berätta om error handling, logging, monitoring
3. **Best practices**: Git workflow, testing, dokumentation
4. **Scalability**: Docker, batch processing, API design
5. **Continuous learning**: Vad du skulle göra annorlunda/bättre

Lycka till! 🚀
