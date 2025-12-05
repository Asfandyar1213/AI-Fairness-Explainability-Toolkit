# AI Fairness and Explainability Toolkit 

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![PyPI](https://img.shields.io/pypi/v/ai-fairness-toolkit?color=blue&logo=pypi&logoColor=white)](https://pypi.org/project/ai-fairness-toolkit/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15512041.svg)](https://doi.org/10.5281/zenodo.15512041)

## 🌟 Overview

The AI Fairness and Explainability Toolkit is an open-source platform designed to evaluate, visualize, and improve AI models with a focus on fairness, explainability, and ethical considerations. Unlike traditional benchmarking tools that focus primarily on performance metrics, this toolkit helps developers understand and mitigate bias, explain model decisions, and ensure ethical AI deployment.

## 🚀 Recent Advancements

This project has seen significant development and enhancement! Here's what has been accomplished:

### Phase 1 Implementation - Complete ✅

**Five major high-impact features have been successfully implemented:**

1. **Multi-Class Fairness Metrics** (`multiclass_fairness.py`)
   - Extended fairness evaluation beyond binary classification to support 3+ classes
   - Implements one-vs-rest decomposition for fairness metrics
   - Supports demographic parity, equalized odds, and equal opportunity for multi-class problems
   - Includes multiple averaging strategies (macro, micro, weighted)
   - Provides detailed group-level analysis for each class

2. **Automated Fairness Audit Report Generator** (`audit.py`)
   - Comprehensive fairness auditing with professional HTML report generation
   - Automated risk assessment with 0-100 scoring system
   - Risk level categorization (Low/Medium/High/Critical)
   - Actionable recommendations based on detected issues
   - Multiple output formats (HTML, JSON)
   - Detailed performance and fairness metric analysis per demographic group

3. **Command-Line Interface (CLI)** (`cli.py`)
   - Production-ready CLI tool with 4 powerful commands:
     - `afet check`: Quick fairness validation
     - `afet report`: Generate comprehensive audit reports
     - `afet mitigate`: Apply bias mitigation techniques
     - `afet compare`: Compare multiple models on fairness metrics
   - Rich console output with color-coded results (using Rich library)
   - Support for multiple sensitive attributes
   - Flexible input/output formats

4. **Counterfactual Explanations** (`counterfactual.py`)
   - Generate "what-if" explanations showing minimal changes needed for different predictions
   - Fairness-aware counterfactuals that respect protected attributes
   - Multiple counterfactual generation for diverse explanations
   - Cost-aware recourse generation
   - Support for immutable features and feature constraints
   - DataFrame conversion and text visualization utilities

5. **Adversarial Debiasing** (`adversarial_debiasing.py`)
   - Deep learning-based fair representation learning
   - Dual backend support (TensorFlow and PyTorch)
   - Adversarial training to remove bias from learned representations
   - Configurable predictor and adversary network architectures
   - Fair representation extraction for downstream tasks
   - Scikit-learn compatible API

### Additional Enhancements

- **Model Comparison Framework** (`model_comparison.py`): Compare multiple ML models across performance and fairness metrics with statistical significance testing
- **Comprehensive Examples**: Demo scripts showcasing all Phase 1 features (`demo_phase1.py`, `demo_phase1_simple.py`)
- **Rich Documentation**: `QUICKSTART.md` with detailed usage examples for all new features
- **Extended Dependencies**: Added support for modern libraries (Click, Rich, TensorFlow/PyTorch)
- **Production-Ready Code**: Robust error handling, logging, and validation throughout

### Repository Health

- ✅ Well-structured codebase with modular architecture
- ✅ Comprehensive testing infrastructure
- ✅ Community guidelines (CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md)
- ✅ CI/CD pipeline configured
- ✅ Documentation ready for ReadTheDocs
- ✅ PyPI package configuration
- ✅ MIT License for open collaboration

### What's Next

The toolkit is now ready for:
- Real-world fairness audits and model evaluation
- Integration into ML pipelines and workflows
- Research on fairness and explainability
- Educational purposes for learning about AI ethics

---

**Phase 1 contributed by**: [@theqasimkhan](https://github.com/theqasimkhan)

## 🎯 Mission

To democratize ethical AI development by providing tools that make fairness and explainability accessible to all developers, regardless of their expertise in ethics or advanced ML techniques.

## ✨ Key Features

### Core Features
- **Comprehensive Fairness Assessment**: Evaluate models across different demographic groups using multiple fairness metrics
- **Intersectional Fairness Analysis**: Analyze how multiple protected attributes interact to affect model outcomes
- **Bias Mitigation**: Implement pre-processing, in-processing, and post-processing techniques
- **Interactive Visualization**: Explore model behavior with interactive dashboards, radar plots, heatmaps, and other visualizations
- **Synthetic Data Generation**: Create datasets with controlled bias for testing fairness metrics and mitigation techniques
- **Model Comparison**: Compare multiple models across fairness and performance metrics
- **Explainability Tools**: Understand model decisions with various XAI techniques
- **Production-Ready**: Easy integration with existing ML workflows
- **Extensible Architecture**: Add custom metrics and visualizations

### 🆕 Phase 1 Enhancements (New!)

1. **Multi-Class Fairness Metrics** - Evaluate fairness for classification problems with 3+ classes using one-vs-rest decomposition
2. **Automated Audit Reports** - Generate professional HTML reports with risk assessment (0-100 scoring) and actionable recommendations
3. **Command-Line Interface** - Quick fairness checks via CLI with 4 commands: `check`, `report`, `mitigate`, `compare`
4. **Counterfactual Explanations** - Generate "what-if" explanations showing minimal changes needed for different predictions
5. **Adversarial Debiasing** - Deep learning-based fair representation learning (TensorFlow and PyTorch support)


## 🚀 Quick Start

### Installation

```bash
# Install from PyPI
pip install ai-fairness-toolkit

# Or install from source
pip install git+https://github.com/theqasimkhan/AI-Fairness-Explainability-Toolkit.git
```

### Basic Usage

```python
from ai_fairness_toolkit import FairnessAnalyzer, BiasMitigator, ModelExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import fetch_openml
import pandas as pd

# Load sample data
data = fetch_openml(data_id=1590, as_frame=True)
X, y = data.data, data.target

# Initialize analyzer
analyzer = FairnessAnalyzer(sensitive_features=X['sex'])

# Train a model
model = RandomForestClassifier()
model.fit(X, y)

# Evaluate fairness
results = analyzer.evaluate(model, X, y)
print(results.fairness_metrics)

# Generate interactive report
analyzer.visualize().show()
```

### Phase 1 Features Usage

```python
# 1. Multi-Class Fairness
from afet.core.multiclass_fairness import MultiClassFairnessMetrics
from sklearn.datasets import load_iris

iris = load_iris()
mcfm = MultiClassFairnessMetrics(classes=[0, 1, 2])
metrics = mcfm.evaluate(y_test, y_pred, sensitive_features)

# 2. Automated Audit Report
from afet.core.audit import FairnessAuditor

auditor = FairnessAuditor(model, model_name='MyModel')
results = auditor.audit(X, y, {'race': sensitive})
auditor.generate_html_report(results, 'audit.html')

# 3. CLI Tool
# afet check --model model.pkl --data test.csv --target y --sensitive race
# afet report --model model.pkl --data test.csv --output report.html

# 4. Counterfactual Explanations
from afet.core.counterfactual import CounterfactualExplainer

explainer = CounterfactualExplainer(model, feature_names, immutable_features=['race'])
cf = explainer.generate_counterfactual(instance, desired_class=1)

# 5. Adversarial Debiasing
from afet.core.adversarial_debiasing import AdversarialDebiasing

ad_model = AdversarialDebiasing(backend='tensorflow', n_epochs=20)
ad_model.fit(X_train, y_train, sensitive_features=sensitive_train)
```

For more examples, see [QUICKSTART.md](QUICKSTART.md)

## 🏗️ Project Structure

```
ai-fairness-toolkit/
├── ai_fairness_toolkit/      # Main package
│   ├── core/                 # Core functionality
│   │   ├── metrics/          # Fairness and performance metrics
│   │   ├── bias_mitigation/  # Bias mitigation techniques
│   │   ├── explainers/       # Model explainability tools
│   │   └── visualization/    # Visualization components
│   ├── examples/             # Example notebooks
│   └── utils/                # Utility functions
├── tests/                    # Test suite
├── docs/                     # Documentation
├── examples/                 # Example scripts
└── scripts/                  # Utility scripts
```

## 🛠️ Technology Stack

- **Core**: Python 3.8+
- **ML Frameworks**: scikit-learn, TensorFlow, PyTorch
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Testing**: pytest, pytest-cov
- **Documentation**: Sphinx, ReadTheDocs
- **CI/CD**: GitHub Actions

## 📚 Documentation

For detailed documentation, please visit [ai-fairness-toolkit.readthedocs.io](https://ai-fairness-toolkit.readthedocs.io/).

## 🤝 How to Contribute

We welcome contributions from the community! Here's how you can help:

1. **Report bugs**: Submit issues on GitHub
2. **Fix issues**: Check out the [good first issues](https://github.com/theqasimkhan/AI-Fairness-Explainability-Toolkit/labels/good%20first%20issue)
3. **Add features**: Implement new metrics or visualizations
4. **Improve docs**: Help enhance our documentation
5. **Share feedback**: Let us know how you're using the toolkit

### Development Setup

```bash
# Clone the repository
git clone https://github.com/theqasimkhan/AI-Fairness-Explainability-Toolkit.git
cd AI-Fairness-Explainability-Toolkit

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -e .[dev]

# Run tests
pytest
```

### Code Style

We use Black for code formatting and flake8 for linting. Please ensure your code passes both before submitting a PR.

```bash
# Auto-format code
black .

# Run linter
flake8
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📚 References

- [AI Fairness 360](https://aif360.mybluemix.net/)
- [Fairlearn](https://fairlearn.org/)
- [InterpretML](https://interpret.ml/)
- [SHAP](https://shap.readthedocs.io/)
- [Responsible AI Toolbox](https://responsibleaitoolbox.ai/)

## 📬 Contact

For questions or feedback, please open an issue on our [GitHub repository](https://github.com/theqasimkhan/AI-Fairness-Explainability-Toolkit/issues). or contact @taimoorkhaniajaznabi2@gmail.com

## 🤝 Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->
<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://github.com/all-contributors/all-contributors) specification. Contributions of any kind welcome!

## 🗺️ Roadmap

- **Phase 1**: Core fairness metrics and basic explainability tools
- **Phase 2**: Interactive dashboards and visualization components
- **Phase 3**: Advanced mitigation strategies and customizable metrics
- **Phase 4**: Integration with CI/CD pipelines and MLOps workflows
- **Phase 5**: Domain-specific extensions for healthcare, finance, etc.

## 📜 License

MIT License

---

*AFET is currently in development. We're looking for contributors and early adopters to help shape the future of ethical AI evaluation!*
