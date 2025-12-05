"""
Automated Fairness Audit Report Generator

This module provides comprehensive fairness auditing with automated report generation,
risk assessment, and actionable recommendations.
"""

from typing import Dict, List, Optional, Union, Any, Tuple
import numpy as np
import pandas as pd
from datetime import datetime
import json
from pathlib import Path


class FairnessAuditor:
    """
    Comprehensive fairness auditing with automated report generation.
    
    This class provides a one-stop solution for auditing ML models for fairness,
    generating detailed HTML reports with visualizations, risk assessments, and
    actionable recommendations.
    
    Parameters
    ----------
    model : object
        Trained ML model with predict() and optionally predict_proba() methods
    model_name : str, optional
        Name of the model for reporting
    task_type : str, optional
        Type of ML task: 'binary', 'multiclass', or 'regression'
        
    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from sklearn.datasets import make_classification
    >>> 
    >>> X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    >>> sensitive = np.random.choice(['A', 'B'], size=1000)
    >>> 
    >>> model = RandomForestClassifier().fit(X, y)
    >>> 
    >>> auditor = FairnessAuditor(model, model_name='RandomForest', task_type='binary')
    >>> report = auditor.audit(X, y, sensitive_features={'group': sensitive})
    >>> auditor.generate_html_report(report, 'audit_report.html')
    """
    
    def __init__(
        self,
        model: Any,
        model_name: str = 'Model',
        task_type: str = 'binary'
    ):
        self.model = model
        self.model_name = model_name
        self.task_type = task_type
        self.audit_results = None
        
    def audit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y_true: Union[np.ndarray, pd.Series],
        sensitive_features: Dict[str, Union[np.ndarray, pd.Series]],
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Perform comprehensive fairness audit.
        
        Parameters
        ----------
        X : array-like or DataFrame
            Feature matrix
        y_true : array-like
            True labels
        sensitive_features : dict
            Dictionary mapping sensitive attribute names to their values
        feature_names : list, optional
            Names of features
            
        Returns
        -------
        dict
            Comprehensive audit results
        """
        # Make predictions
        y_pred = self.model.predict(X)
        
        try:
            y_pred_proba = self.model.predict_proba(X)
            if y_pred_proba.shape[1] == 2 and self.task_type == 'binary':
                y_pred_proba = y_pred_proba[:, 1]
        except (AttributeError, IndexError):
            y_pred_proba = None
        
        # Initialize results
        results = {
            'metadata': self._get_metadata(X, y_true, sensitive_features),
            'performance_metrics': self._calculate_performance_metrics(
                y_true, y_pred, y_pred_proba
            ),
            'fairness_metrics': {},
            'group_analysis': {},
            'risk_assessment': {},
            'recommendations': []
        }
        
        # Calculate fairness metrics for each sensitive attribute
        for attr_name, attr_values in sensitive_features.items():
            results['fairness_metrics'][attr_name] = (
                self._calculate_fairness_metrics(y_true, y_pred, attr_values)
            )
            results['group_analysis'][attr_name] = (
                self._analyze_groups(y_true, y_pred, attr_values)
            )
        
        # Perform risk assessment
        results['risk_assessment'] = self._assess_risk(results)
        
        # Generate recommendations
        results['recommendations'] = self._generate_recommendations(results)
        
        self.audit_results = results
        return results
    
    def _get_metadata(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y_true: Union[np.ndarray, pd.Series],
        sensitive_features: Dict[str, Union[np.ndarray, pd.Series]]
    ) -> Dict[str, Any]:
        """Get audit metadata."""
        return {
            'model_name': self.model_name,
            'task_type': self.task_type,
            'timestamp': datetime.now().isoformat(),
            'n_samples': len(y_true),
            'n_features': X.shape[1] if hasattr(X, 'shape') else len(X[0]),
            'sensitive_attributes': list(sensitive_features.keys()),
            'class_distribution': dict(zip(*np.unique(y_true, return_counts=True)))
        }
    
    def _calculate_performance_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray]
    ) -> Dict[str, float]:
        """Calculate model performance metrics."""
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, confusion_matrix
        )
        
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
            'recall': float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
            'f1_score': float(f1_score(y_true, y_pred, average='weighted', zero_division=0))
        }
        
        if y_pred_proba is not None and self.task_type == 'binary':
            try:
                metrics['roc_auc'] = float(roc_auc_score(y_true, y_pred_proba))
            except:
                pass
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        return metrics
    
    def _calculate_fairness_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive_features: np.ndarray
    ) -> Dict[str, float]:
        """Calculate fairness metrics."""
        unique_groups = np.unique(sensitive_features)
        
        # Demographic Parity
        selection_rates = []
        for group in unique_groups:
            mask = sensitive_features == group
            if np.sum(mask) > 0:
                selection_rates.append(np.mean(y_pred[mask] == 1))
        
        demographic_parity_diff = (
            max(selection_rates) - min(selection_rates) 
            if len(selection_rates) > 1 else 0.0
        )
        
        # Equal Opportunity
        tprs = []
        for group in unique_groups:
            mask = sensitive_features == group
            true_positives = np.sum((y_true[mask] == 1) & (y_pred[mask] == 1))
            total_positives = np.sum(y_true[mask] == 1)
            tpr = true_positives / total_positives if total_positives > 0 else 0.0
            tprs.append(tpr)
        
        equal_opportunity_diff = (
            max(tprs) - min(tprs) 
            if len(tprs) > 1 else 0.0
        )
        
        # Equalized Odds
        fprs = []
        for group in unique_groups:
            mask = sensitive_features == group
            false_positives = np.sum((y_true[mask] == 0) & (y_pred[mask] == 1))
            total_negatives = np.sum(y_true[mask] == 0)
            fpr = false_positives / total_negatives if total_negatives > 0 else 0.0
            fprs.append(fpr)
        
        fpr_diff = max(fprs) - min(fprs) if len(fprs) > 1 else 0.0
        equalized_odds_diff = (equal_opportunity_diff + fpr_diff) / 2
        
        # Disparate Impact
        if len(selection_rates) > 1 and min(selection_rates) > 0:
            disparate_impact = min(selection_rates) / max(selection_rates)
        else:
            disparate_impact = 1.0
        
        return {
            'demographic_parity_difference': float(demographic_parity_diff),
            'equal_opportunity_difference': float(equal_opportunity_diff),
            'equalized_odds_difference': float(equalized_odds_diff),
            'disparate_impact': float(disparate_impact),
            'selection_rates': {str(g): float(r) for g, r in zip(unique_groups, selection_rates)},
            'true_positive_rates': {str(g): float(r) for g, r in zip(unique_groups, tprs)},
            'false_positive_rates': {str(g): float(r) for g, r in zip(unique_groups, fprs)}
        }
    
    def _analyze_groups(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive_features: np.ndarray
    ) -> pd.DataFrame:
        """Analyze metrics per group."""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        unique_groups = np.unique(sensitive_features)
        results = []
        
        for group in unique_groups:
            mask = sensitive_features == group
            yt = y_true[mask]
            yp = y_pred[mask]
            
            results.append({
                'group': str(group),
                'size': int(np.sum(mask)),
                'percentage': float(np.sum(mask) / len(y_true) * 100),
                'accuracy': float(accuracy_score(yt, yp)),
                'precision': float(precision_score(yt, yp, average='weighted', zero_division=0)),
                'recall': float(recall_score(yt, yp, average='weighted', zero_division=0)),
                'f1_score': float(f1_score(yt, yp, average='weighted', zero_division=0)),
                'positive_rate': float(np.mean(yp == 1))
            })
        
        return pd.DataFrame(results)
    
    def _assess_risk(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assess fairness risk level.
        
        Returns risk score from 0 (no risk) to 100 (high risk) and risk level.
        """
        risk_score = 0
        risk_factors = []
        
        # Check each sensitive attribute
        for attr_name, fairness_metrics in results['fairness_metrics'].items():
            # Demographic Parity (threshold: 0.1)
            dp_diff = fairness_metrics['demographic_parity_difference']
            if dp_diff > 0.2:
                risk_score += 30
                risk_factors.append(f"High demographic parity violation for {attr_name} ({dp_diff:.3f})")
            elif dp_diff > 0.1:
                risk_score += 15
                risk_factors.append(f"Moderate demographic parity violation for {attr_name} ({dp_diff:.3f})")
            
            # Equal Opportunity (threshold: 0.1)
            eo_diff = fairness_metrics['equal_opportunity_difference']
            if eo_diff > 0.2:
                risk_score += 30
                risk_factors.append(f"High equal opportunity violation for {attr_name} ({eo_diff:.3f})")
            elif eo_diff > 0.1:
                risk_score += 15
                risk_factors.append(f"Moderate equal opportunity violation for {attr_name} ({eo_diff:.3f})")
            
            # Disparate Impact (80% rule)
            di = fairness_metrics['disparate_impact']
            if di < 0.8:
                risk_score += 25
                risk_factors.append(f"Disparate impact violation for {attr_name} ({di:.3f} < 0.8)")
        
        # Cap at 100
        risk_score = min(risk_score, 100)
        
        # Determine risk level
        if risk_score >= 70:
            risk_level = "HIGH"
        elif risk_score >= 40:
            risk_level = "MEDIUM"
        elif risk_score >= 20:
            risk_level = "LOW"
        else:
            risk_level = "MINIMAL"
        
        return {
            'risk_score': risk_score,
            'risk_level': risk_level,
            'risk_factors': risk_factors
        }
    
    def _generate_recommendations(self, results: Dict[str, Any]) -> List[Dict[str, str]]:
        """Generate actionable recommendations based on audit results."""
        recommendations = []
        risk_level = results['risk_assessment']['risk_level']
        
        # Based on risk level
        if risk_level in ['HIGH', 'MEDIUM']:
            recommendations.append({
                'priority': 'HIGH',
                'category': 'Bias Mitigation',
                'recommendation': 'Apply bias mitigation techniques before deployment',
                'actions': [
                    'Consider reweighing training examples to balance group representation',
                    'Implement in-processing techniques like Prejudice Remover',
                    'Apply post-processing calibration to adjust predictions'
                ]
            })
        
        # Specific metric recommendations
        for attr_name, fairness_metrics in results['fairness_metrics'].items():
            if fairness_metrics['demographic_parity_difference'] > 0.1:
                recommendations.append({
                    'priority': 'HIGH' if fairness_metrics['demographic_parity_difference'] > 0.2 else 'MEDIUM',
                    'category': 'Demographic Parity',
                    'recommendation': f'Reduce selection rate disparity for {attr_name}',
                    'actions': [
                        'Examine if there are features that correlate with the sensitive attribute',
                        'Consider removing or transforming proxy variables',
                        'Apply demographic parity constraint during training'
                    ]
                })
            
            if fairness_metrics['equal_opportunity_difference'] > 0.1:
                recommendations.append({
                    'priority': 'HIGH' if fairness_metrics['equal_opportunity_difference'] > 0.2 else 'MEDIUM',
                    'category': 'Equal Opportunity',
                    'recommendation': f'Ensure equal true positive rates across groups for {attr_name}',
                    'actions': [
                        'Investigate why certain groups have lower recall',
                        'Collect more representative training data for underserved groups',
                        'Apply equalized odds post-processing'
                    ]
                })
            
            if fairness_metrics['disparate_impact'] < 0.8:
                recommendations.append({
                    'priority': 'HIGH',
                    'category': 'Regulatory Compliance',
                    'recommendation': f'Address 80% rule violation for {attr_name}',
                    'actions': [
                        'This may violate legal requirements (EEOC, Fair Housing Act, etc.)',
                        'Consult with legal team before deployment',
                        'Apply threshold optimization per group'
                    ]
                })
        
        # General recommendations
        if risk_level != 'MINIMAL':
            recommendations.append({
                'priority': 'MEDIUM',
                'category': 'Monitoring',
                'recommendation': 'Implement continuous fairness monitoring',
                'actions': [
                    'Set up automated fairness checks in production',
                    'Monitor fairness metrics over time for drift',
                    'Create alerts when fairness thresholds are violated'
                ]
            })
            
            recommendations.append({
                'priority': 'MEDIUM',
                'category': 'Explainability',
                'recommendation': 'Add model explainability to understand bias sources',
                'actions': [
                    'Use SHAP or LIME to identify contributing features',
                    'Analyze feature importance across different groups',
                    'Generate counterfactual explanations for rejected cases'
                ]
            })
        
        return recommendations
    
    def generate_html_report(
        self,
        results: Optional[Dict[str, Any]] = None,
        output_path: str = 'fairness_audit_report.html'
    ) -> str:
        """
        Generate comprehensive HTML report.
        
        Parameters
        ----------
        results : dict, optional
            Audit results (uses self.audit_results if not provided)
        output_path : str
            Path to save the HTML report
            
        Returns
        -------
        str
            Path to the generated report
        """
        if results is None:
            results = self.audit_results
        
        if results is None:
            raise ValueError("No audit results available. Run audit() first.")
        
        html_content = self._generate_html_content(results)
        
        # Write to file
        Path(output_path).write_text(html_content, encoding='utf-8')
        
        return output_path
    
    def _generate_html_content(self, results: Dict[str, Any]) -> str:
        """Generate HTML content for the report."""
        metadata = results['metadata']
        performance = results['performance_metrics']
        risk = results['risk_assessment']
        recommendations = results['recommendations']
        
        # Determine risk color
        risk_colors = {
            'HIGH': '#dc3545',
            'MEDIUM': '#ffc107',
            'LOW': '#17a2b8',
            'MINIMAL': '#28a745'
        }
        risk_color = risk_colors.get(risk['risk_level'], '#6c757d')
        
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fairness Audit Report - {metadata['model_name']}</title>
    <style>
        * {{
            margin:0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            background: #f5f5f5;
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 40px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            margin-bottom: 10px;
            font-size: 2.5em;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #3498db;
        }}
        h3 {{
            color: #555;
            margin-top: 20px;
            margin-bottom: 10px;
        }}
        .metadata {{
            background: #ecf0f1;
            padding: 20px;
            border-radius: 5px;
            margin-bottom: 30px;
        }}
        .metadata p {{
            margin: 5px 0;
        }}
        .risk-badge {{
            display: inline-block;
            padding: 10px 20px;
            border-radius: 5px;
            color: white;
            font-weight: bold;
            font-size: 1.2em;
            background: {risk_color};
        }}
        .metric-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .metric-card {{
            background: #f8f9fa;
            padding: 20px;
            border-radius: 5px;
            text-align: center;
            border-left: 4px solid #3498db;
        }}
        .metric-value {{
            font-size: 2em;
            font-weight: bold;
            color: #3498db;
        }}
        .metric-label {{
            color: #666;
            margin-top: 5px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        table th, table td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        table th {{
            background: #3498db;
            color: white;
            font-weight: 600;
        }}
        table tr:hover {{
            background: #f5f5f5;
        }}
        .recommendation {{
            background: #fff3cd;
            border-left: 4px solid #ffc107;
            padding: 15px;
            margin: 15px 0;
            border-radius: 3px;
        }}
        .recommendation.high {{
            background: #f8d7da;
            border-left-color: #dc3545;
        }}
        .recommendation.medium {{
            background: #fff3cd;
            border-left-color: #ffc107;
        }}
        .recommendation.low {{
            background: #d1ecf1;
            border-left-color: #17a2b8;
        }}
        .rec-title {{
            font-weight: bold;
            color: #333;
            margin-bottom: 5px;
        }}
        .rec-actions {{
            margin-top: 10px;
        }}
        .rec-actions li {{
            margin: 5px 0;
            margin-left: 20px;
        }}
        .footer {{
            margin-top: 40px;
            padding-top: 20px;
            border-top: 1px solid #ddd;
            text-align: center;
            color: #666;
            font-size: 0.9em;
        }}
        .risk-factors {{
            background: #fee;
            padding: 15px;
            border-radius: 5px;
            margin: 15px 0;
        }}
        .risk-factors li {{
            margin: 8px 0;
            margin-left: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🛡️ AI Fairness Audit Report</h1>
        <p style="color: #666; margin-bottom: 30px;">Model: <strong>{metadata['model_name']}</strong> | 
        Generated: {datetime.fromisoformat(metadata['timestamp']).strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <div class="metadata">
            <h3>📋 Audit Metadata</h3>
            <p><strong>Task Type:</strong> {metadata['task_type']}</p>
            <p><strong>Samples:</strong> {metadata['n_samples']:,}</p>
            <p><strong>Features:</strong> {metadata['n_features']}</p>
            <p><strong>Sensitive Attributes:</strong> {', '.join(metadata['sensitive_attributes'])}</p>
        </div>
        
        <h2>🎯 Risk Assessment</h2>
        <p><span class="risk-badge">{risk['risk_level']} RISK</span> 
        <span style="margin-left: 20px; font-size: 1.5em; font-weight: bold;">Score: {risk['risk_score']}/100</span></p>
        
        {self._generate_risk_factors_html(risk)}
        
        <h2>📊 Performance Metrics</h2>
        <div class="metric-grid">
            <div class="metric-card">
                <div class="metric-value">{performance['accuracy']:.3f}</div>
                <div class="metric-label">Accuracy</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{performance['precision']:.3f}</div>
                <div class="metric-label">Precision</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{performance['recall']:.3f}</div>
                <div class="metric-label">Recall</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{performance['f1_score']:.3f}</div>
                <div class="metric-label">F1 Score</div>
            </div>
        </div>
        
        {self._generate_fairness_metrics_html(results['fairness_metrics'])}
        
        {self._generate_group_analysis_html(results['group_analysis'])}
        
        {self._generate_recommendations_html(recommendations)}
        
        <div class="footer">
            <p>Generated by AI Fairness and Explainability Toolkit (AFET)</p>
            <p>Report generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
    </div>
</body>
</html>
"""
        return html
    
    def _generate_risk_factors_html(self, risk: Dict[str, Any]) -> str:
        """Generate HTML for risk factors."""
        if not risk['risk_factors']:
            return "<p style='color: green;'><strong>✓ No significant fairness risks detected</strong></p>"
        
        html = "<div class='risk-factors'><h3>⚠️ Risk Factors:</h3><ul>"
        for factor in risk['risk_factors']:
            html += f"<li>{factor}</li>"
        html += "</ul></div>"
        return html
    
    def _generate_fairness_metrics_html(self, fairness_metrics: Dict[str, Dict]) -> str:
        """Generate HTML for fairness metrics."""
        html = "<h2>⚖️ Fairness Metrics</h2>"
        
        for attr_name, metrics in fairness_metrics.items():
            html += f"<h3>Sensitive Attribute: {attr_name}</h3>"
            html += "<div class='metric-grid'>"
            
            # Demographic Parity
            dp_value = metrics['demographic_parity_difference']
            dp_color = '#28a745' if dp_value <= 0.1 else ('#ffc107' if dp_value <= 0.2 else '#dc3545')
            html += f"""
            <div class="metric-card" style="border-left-color: {dp_color};">
                <div class="metric-value" style="color: {dp_color};">{dp_value:.3f}</div>
                <div class="metric-label">Demographic Parity Diff</div>
            </div>
            """
            
            # Equal Opportunity
            eo_value = metrics['equal_opportunity_difference']
            eo_color = '#28a745' if eo_value <= 0.1 else ('#ffc107' if eo_value <= 0.2 else '#dc3545')
            html += f"""
            <div class="metric-card" style="border-left-color: {eo_color};">
                <div class="metric-value" style="color: {eo_color};">{eo_value:.3f}</div>
                <div class="metric-label">Equal Opportunity Diff</div>
            </div>
            """
            
            # Disparate Impact
            di_value = metrics['disparate_impact']
            di_color = '#28a745' if di_value >= 0.8 else ('#ffc107' if di_value >= 0.6 else '#dc3545')
            html += f"""
            <div class="metric-card" style="border-left-color: {di_color};">
                <div class="metric-value" style="color: {di_color};">{di_value:.3f}</div>
                <div class="metric-label">Disparate Impact</div>
            </div>
            """
            
            html += "</div>"
        
        return html
    
    def _generate_group_analysis_html(self, group_analysis: Dict[str, pd.DataFrame]) -> str:
        """Generate HTML for group-level analysis."""
        html = "<h2>👥 Group-Level Analysis</h2>"
        
        for attr_name, df in group_analysis.items():
            html += f"<h3>Groups by {attr_name}</h3>"
            html += df.to_html(index=False, float_format=lambda x: f'{x:.3f}' if isinstance(x, float) else str(x))
        
        return html
    
    def _generate_recommendations_html(self, recommendations: List[Dict]) -> str:
        """Generate HTML for recommendations."""
        html = "<h2>💡 Recommendations</h2>"
        
        if not recommendations:
            html += "<p>No specific recommendations at this time.</p>"
            return html
        
        for rec in recommendations:
            priority_class = rec['priority'].lower()
            html += f"""
            <div class="recommendation {priority_class}">
                <div class="rec-title">[{rec['priority']}] {rec['category']}: {rec['recommendation']}</div>
                <div class="rec-actions">
                    <strong>Actions:</strong>
                    <ul>
            """
            for action in rec['actions']:
                html += f"<li>{action}</li>"
            html += "</ul></div></div>"
        
        return html
    
    def to_json(self, output_path: str = 'audit_results.json') -> str:
        """
        Save audit results to JSON file.
        
        Parameters
        ----------
        output_path : str
            Path to save JSON file
            
        Returns
        -------
        str
            Path to saved file
        """
        if self.audit_results is None:
            raise ValueError("No audit results available. Run audit() first.")
        
        # Convert DataFrames to dict
        results_copy = self.audit_results.copy()
        for attr_name in results_copy['group_analysis']:
            if isinstance(results_copy['group_analysis'][attr_name], pd.DataFrame):
                results_copy['group_analysis'][attr_name] = (
                    results_copy['group_analysis'][attr_name].to_dict('records')
                )
        
        with open(output_path, 'w') as f:
            json.dump(results_copy, f, indent=2)
        
        return output_path
