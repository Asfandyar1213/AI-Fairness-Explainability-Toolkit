# AI Fairness and Explainability Toolkit - Quick Start Guide

## Installation

```bash
# Install from source
cd AI-Fairness-Explainability-Toolkit
pip install -e .

# Or install specific dependencies for Phase 1 enhancements
pip install click rich scikit-posthocs tensorflow  # or pytorch
```

## Phase 1 Enhancements - Quick Examples

### 1. Multi-Class Fairness Metrics

```python
from afet.core.multiclass_fairness import MultiClassFairnessMetrics
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import numpy as np

# Load data
iris = load_iris()
X, y = iris.data, iris.target

# Create synthetic sensitive attribute
sensitive = np.random.choice(['A', 'B'], size=len(y))

# Train model
X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, sensitive, test_size=0.3, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluate fairness
mcfm = MultiClassFairnessMetrics(classes=[0, 1, 2], protected_attribute='group')
metrics = mcfm.evaluate(y_test, y_pred, s_test, averaging='macro')

print("Multi-class Fairness Metrics:")
print(f"  Demographic Parity Difference: {metrics['demographic_parity_difference']:.3f}")
print(f"  Equalized Odds Difference: {metrics['equalized_odds_difference']:.3f}")
print(f"  Equal Opportunity Difference: {metrics['equal_opportunity_difference']:.3f}")
```

### 2. Automated Fairness Audit

```python
from afet.core.audit import FairnessAuditor
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
import numpy as np

# Generate data
X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
sensitive = np.random.choice(['Group_A', 'Group_B'], size=1000)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Run audit
auditor = FairnessAuditor(
    model=model, 
    model_name='RandomForest',
    task_type='binary'
)

results = auditor.audit(
    X=X, 
    y_true=y, 
    sensitive_features={'group': sensitive}
)

# Generate HTML report
auditor.generate_html_report(results, 'fairness_audit.html')

print(f"Risk Level: {results['risk_assessment']['risk_level']}")
print(f"Risk Score: {results['risk_assessment']['risk_score']}/100")
print(f"Report saved to: fairness_audit.html")
```

### 3. CLI Tool Usage

```bash
# Quick fairness check
afet check --model model.pkl --data test.csv --target approved --sensitive race,gender

# Generate comprehensive report
afet report --model model.pkl --data test.csv --target approved --sensitive race --output report.html

# Apply bias mitigation
afet mitigate --model model.pkl --data train.csv --target approved --sensitive race --method reweighing --save mitigated_model.pkl

# Compare multiple models
afet compare --models model1.pkl,model2.pkl,model3.pkl --data test.csv --target approved --sensitive race
```

### 4. Counterfactual Explanations

```python
from afet.core.counterfactual import CounterfactualExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
import numpy as np

# Generate and train
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
feature_names = [f'feature_{i}' for i in range(10)]

model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# Create explainer
explainer = CounterfactualExplainer(
    model=model,
    feature_names=feature_names,
    immutable_features=['feature_0', 'feature_1']  # Protected attributes
)

# Generate counterfactual for a rejected instance
instance = X[0]
cf = explainer.generate_counterfactual(
    instance, 
    desired_class=1,
    max_iterations=500
)

# Display results
print(explainer.visualize_counterfactual(cf))

# Or as DataFrame
df = explainer.to_dataframe(cf)
print(df)
```

### 5. Adversarial Debiasing

```python
from afet.core.adversarial_debiasing import AdversarialDebiasing
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np

# Generate data
X, y = make_classification(n_samples=2000, n_features=20, random_state=42)
sensitive = np.random.choice([0, 1], size=2000)

# Split data
X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    X, y, sensitive, test_size=0.3, random_state=42
)

# Train adversarial debiasing model
model = AdversarialDebiasing(
    backend='tensorflow',  # or 'pytorch'
    adversary_loss_weight=1.0,
    n_epochs=20, 
    verbose=True
)

model.fit(X_train, y_train, sensitive_features=s_train)

# Make predictions
y_pred = model.predict(X_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")

# Get fair representation
fair_representation = model.get_representation(X_test)
print(f"Fair representation shape: {fair_representation.shape}")
```

## Integrated Workflow Example

```python
from afet.core.multiclass_fairness import MultiClassFairnessMetrics
from afet.core.audit import FairnessAuditor
from afet.core.counterfactual import CounterfactualExplainer
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
import numpy as np

# 1. Prepare data
X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
sensitive = np.random.choice(['A', 'B', 'C'], size=1000)
feature_names = [f'feature_{i}' for i in range(20)]

# 2. Train model
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# 3. Run comprehensive audit
auditor = FairnessAuditor(model=model, model_name='RF', task_type='binary')
audit_results = auditor.audit(X, y, {'group': sensitive})
auditor.generate_html_report(audit_results, 'full_audit.html')

# 4. If issues found, explain with counterfactuals
if audit_results['risk_assessment']['risk_level'] != 'MINIMAL':
    # Find a rejected instance
    y_pred = model.predict(X)
    rejected_idx = np.where((y == 1) & (y_pred == 0))[0][0]
    
    explainer = CounterfactualExplainer(
        model=model,
        feature_names=feature_names,
        immutable_features=['feature_0']  # Sensitive attribute
    )
    
    cf = explainer.generate_counterfactual(X[rejected_idx], desired_class=1)
    print(explainer.visualize_counterfactual(cf))

print(f"\nAudit complete! Risk level: {audit_results['risk_assessment']['risk_level']}")
print(f"Full report saved to: full_audit.html")
```

## Next Steps

1. **Explore Examples**: Check the `examples/` directory for more detailed notebooks
2. **Read Documentation**: View full API documentation at [link to docs]
3. **Run Tests**: Execute `pytest` to verify installation
4. **Try CLI**: Use `afet --help` to see all available commands

## Common Issues

**TensorFlow not found**: Install with `pip install tensorflow>=2.8.0`  
**PyTorch not found**: Install with `pip install torch>=1.10.0`  
**CLI not found**: Make sure to install with `pip install -e .` to register entry points
