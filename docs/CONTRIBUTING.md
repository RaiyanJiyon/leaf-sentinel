# Contributing to Fed-EdgeCrop

Thank you for your interest in contributing to **Fed-EdgeCrop**! We welcome contributions from developers, researchers, and machine learning engineers.

> **Related Specifications:** [DESIGN.md](DESIGN.md) | [FEATURE.md](FEATURE.md) | [API_DOCUMENTATION.md](API_DOCUMENTATION.md)

---

## 1. Development Setup

### Fork & Clone
```bash
git clone https://github.com/<your-username>/fed-edge-crop.git
cd fed-edge-crop
```

### Environment Initialization
```bash
# Create virtual environment
python3.9 -m venv venv
source venv/bin/activate

# Install development dependencies
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt pytest black isort flake8
```

---

## 2. Code Quality & Formatting Standards

We enforce strict formatting and linting rules across the codebase:

* **Line length limit:** 100 characters
* **Code Formatter:** `black`
* **Import Sorter:** `isort`
* **Linter:** `flake8`

### Format Code Before Committing
```bash
# Format Python code
black core/ models/ data/ distillation/ optimization/ evaluation/ deployment/ experiments/ --line-length 100
isort core/ models/ data/ distillation/ optimization/ evaluation/ deployment/ experiments/ --profile black

# Check style compliance
flake8 core/ models/ data/ --max-line-length 100
```

---

## 3. Running Unit Tests

Run test suites using `pytest`:

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=core --cov=models --cov=distillation --cov-report=term-missing
```

---

## 4. Git Branching & Pull Request Workflow

1. **Create a Feature Branch:**
   ```bash
   git checkout -b feature/amazing-feature
   ```

2. **Commit Changes with Clear Messages:**
   ```bash
   git commit -m "feat(core): add FedProx proximal term adjustment"
   ```

3. **Push to GitHub & Open Pull Request:**
   ```bash
   git push origin feature/amazing-feature
   ```
   * Ensure code passes all `pytest` checks.
   * Provide a concise description of changes in your PR description.
