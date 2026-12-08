# VibeFinder

AI-powered restaurant discovery based on dining experience and occasion, grounded in the Hugging Face dataset [`ManikaSaini/zomato-restaurant-recommendation`](https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation) (`train` split).

## Project Documentation
- [Problem Statement](docs/ProblemStatement.md)
- [System Architecture](docs/architecture.md)
- [Implementation Roadmap](docs/implementation.md)
- [Edge Cases & Failure Handling](docs/edgecases.md)
- [Documentation Review](docs/documentation_review.md)

## Phase 0 – Local Setup

### 1. Create and Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements-dev.txt
```
*(Use `pip install --no-cache-dir -r requirements.txt` for production/Render runtime.)*

### 3. Configure Environment Variables
```powershell
Copy-Item .env.example .env
```

### 4. Start the FastAPI Server
```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

### 5. Test `/health`
```powershell
Invoke-RestMethod http://localhost:8000/health
```

### 6. Run Tests
```powershell
pytest
```
