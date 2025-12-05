"""
Multi-Class Fairness Metrics

This module extends fairness evaluation to multi-class classification problems
using one-vs-rest decomposition and aggregation strategies.
"""

from typing import Dict, List, Optional, Union, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import label_binarize


class MultiClassFairnessMetrics:
    """
    Fairness metrics for multi-class classification problems.
    
    Implements fairness metrics for multi-class classification by decomposing
    the problem into binary classification tasks (one-vs-rest) and aggregating
    results using micro and macro averaging.
    
    Parameters
    ----------
    classes : array-like
        List of class labels
    protected_attribute : str
        Name of the protected attribute
    favorable_label : optional
        The favorable class label (default: None, uses all classes)
        
    Examples
    --------
    >>> from sklearn.datasets import load_iris
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from sklearn.model_selection import train_test_split
    >>> 
    >>> # Load data
    >>> iris = load_iris()
    >>> X, y = iris.data, iris.target
    >>> 
    >>> # Create synthetic sensitive attribute
    >>> sensitive = np.random.choice(['A', 'B'], size=len(y))
    >>> 
    >>> # Train model
    >>> X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    ...     X, y, sensitive, test_size=0.3, random_state=42
    ... )
    >>> model = RandomForestClassifier().fit(X_train, y_train)
    >>> y_pred = model.predict(X_test)
    >>> 
    >>> # Evaluate fairness
    >>> mcfm = MultiClassFairnessMetrics(classes=[0, 1, 2], protected_attribute='group')
    >>> metrics = mcfm.evaluate(y_test, y_pred, s_test)
    """
    
    def __init__(
        self, 
        classes: Union[List, np.ndarray],
        protected_attribute: str = 'sensitive_feature',
        favorable_label: Optional[int] = None
    ):
        self.classes = np.array(classes)
        self.n_classes = len(self.classes)
        self.protected_attribute = protected_attribute
        self.favorable_label = favorable_label
        
    def _binarize_labels(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert multi-class labels to binary format (one-vs-rest).
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted labels
            
        Returns
        -------
        y_true_bin : np.ndarray
            Binarized true labels (n_samples, n_classes)
        y_pred_bin : np.ndarray
            Binarized predicted labels (n_samples, n_classes)
        """
        y_true_bin = label_binarize(y_true, classes=self.classes)
        y_pred_bin = label_binarize(y_pred, classes=self.classes)
        
        # Handle binary classification edge case
        if self.n_classes == 2:
            y_true_bin = np.hstack([1 - y_true_bin, y_true_bin])
            y_pred_bin = np.hstack([1 - y_pred_bin, y_pred_bin])
            
        return y_true_bin, y_pred_bin
    
    def demographic_parity_multiclass(
        self,
        y_pred: np.ndarray,
        sensitive_features: np.ndarray,
        averaging: str = 'macro'
    ) -> Union[float, Dict[int, float]]:
        """
        Calculate demographic parity for multi-class classification.
        
        Demographic parity is satisfied when each class is predicted at the
        same rate across all groups.
        
        Parameters
        ----------
        y_pred : np.ndarray
            Predicted labels
        sensitive_features : np.ndarray
            Protected attribute values
        averaging : str, default='macro'
            Aggregation strategy: 'macro', 'micro', 'per_class', or 'weighted'
            
        Returns
        -------
        float or dict
            Demographic parity difference (or dict if averaging='per_class')
        """
        unique_groups = np.unique(sensitive_features)
        
        if averaging == 'per_class':
            # Calculate separately for each class
            results = {}
            for cls in self.classes:
                class_rates = []
                for group in unique_groups:
                    group_mask = sensitive_features == group
                    if np.sum(group_mask) > 0:
                        rate = np.mean(y_pred[group_mask] == cls)
                        class_rates.append(rate)
                
                if len(class_rates) > 1:
                    results[cls] = max(class_rates) - min(class_rates)
                else:
                    results[cls] = 0.0
            return results
        
        elif averaging == 'macro':
            # Average across all classes
            per_class = self.demographic_parity_multiclass(
                y_pred, sensitive_features, averaging='per_class'
            )
            return np.mean(list(per_class.values()))
        
        elif averaging == 'micro':
            # Calculate overall selection rate difference
            group_distributions = []
            for group in unique_groups:
                group_mask = sensitive_features == group
                if np.sum(group_mask) > 0:
                    # Distribution of predictions for this group
                    dist = np.array([
                        np.mean(y_pred[group_mask] == cls) 
                        for cls in self.classes
                    ])
                    group_distributions.append(dist)
            
            # Calculate maximum difference in distributions
            if len(group_distributions) > 1:
                group_distributions = np.array(group_distributions)
                max_diff = np.max(np.ptp(group_distributions, axis=0))
                return max_diff
            return 0.0
        
        elif averaging == 'weighted':
            # Weighted by class frequency
            per_class = self.demographic_parity_multiclass(
                y_pred, sensitive_features, averaging='per_class'
            )
            class_counts = np.array([np.sum(y_pred == cls) for cls in self.classes])
            weights = class_counts / len(y_pred)
            
            weighted_sum = sum(
                per_class[cls] * weights[i] 
                for i, cls in enumerate(self.classes)
            )
            return weighted_sum
        
        else:
            raise ValueError(f"Unknown averaging strategy: {averaging}")
    
    def equalized_odds_multiclass(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive_features: np.ndarray,
        averaging: str = 'macro'
    ) -> Union[float, Dict[int, Dict[str, float]]]:
        """
        Calculate equalized odds for multi-class classification.
        
        Equalized odds is satisfied when TPR and FPR are equal across groups
        for all classes.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted labels
        sensitive_features : np.ndarray
            Protected attribute values
        averaging : str, default='macro'
            Aggregation strategy: 'macro', 'micro', 'per_class'
            
        Returns
        -------
        float or dict
            Equalized odds difference
        """
        unique_groups = np.unique(sensitive_features)
        
        if averaging == 'per_class':
            # Calculate TPR and FPR for each class and group
            results = {}
            
            for cls in self.classes:
                # Binarize: current class vs rest
                y_true_binary = (y_true == cls).astype(int)
                y_pred_binary = (y_pred == cls).astype(int)
                
                tprs = []
                fprs = []
                
                for group in unique_groups:
                    group_mask = sensitive_features == group
                    if np.sum(group_mask) > 0:
                        yt = y_true_binary[group_mask]
                        yp = y_pred_binary[group_mask]
                        
                        # TPR: P(pred=1 | true=1)
                        true_positives = np.sum(yt == 1)
                        if true_positives > 0:
                            tpr = np.sum((yt == 1) & (yp == 1)) / true_positives
                        else:
                            tpr = 0.0
                        
                        # FPR: P(pred=1 | true=0)
                        true_negatives = np.sum(yt == 0)
                        if true_negatives > 0:
                            fpr = np.sum((yt == 0) & (yp == 1)) / true_negatives
                        else:
                            fpr = 0.0
                        
                        tprs.append(tpr)
                        fprs.append(fpr)
                
                # Calculate max differences
                tpr_diff = max(tprs) - min(tprs) if len(tprs) > 1 else 0.0
                fpr_diff = max(fprs) - min(fprs) if len(fprs) > 1 else 0.0
                
                results[cls] = {
                    'tpr_difference': tpr_diff,
                    'fpr_difference': fpr_diff,
                    'equalized_odds': (tpr_diff + fpr_diff) / 2
                }
            
            return results
        
        elif averaging == 'macro':
            # Average across all classes
            per_class = self.equalized_odds_multiclass(
                y_true, y_pred, sensitive_features, averaging='per_class'
            )
            eo_values = [metrics['equalized_odds'] for metrics in per_class.values()]
            return np.mean(eo_values)
        
        elif averaging == 'micro':
            # Global confusion matrix approach
            y_true_bin, y_pred_bin = self._binarize_labels(y_true, y_pred)
            
            group_tprs = []
            group_fprs = []
            
            for group in unique_groups:
                group_mask = sensitive_features == group
                if np.sum(group_mask) > 0:
                    # Calculate micro-averaged TPR and FPR
                    yt_bin = y_true_bin[group_mask]
                    yp_bin = y_pred_bin[group_mask]
                    
                    tp = np.sum((yt_bin == 1) & (yp_bin == 1))
                    fn = np.sum((yt_bin == 1) & (yp_bin == 0))
                    fp = np.sum((yt_bin == 0) & (yp_bin == 1))
                    tn = np.sum((yt_bin == 0) & (yp_bin == 0))
                    
                    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                    
                    group_tprs.append(tpr)
                    group_fprs.append(fpr)
            
            tpr_diff = max(group_tprs) - min(group_tprs) if len(group_tprs) > 1 else 0.0
            fpr_diff = max(group_fprs) - min(group_fprs) if len(group_fprs) > 1 else 0.0
            
            return (tpr_diff + fpr_diff) / 2
        
        else:
            raise ValueError(f"Unknown averaging strategy: {averaging}")
    
    def equal_opportunity_multiclass(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive_features: np.ndarray,
        averaging: str = 'macro'
    ) -> Union[float, Dict[int, float]]:
        """
        Calculate equal opportunity for multi-class classification.
        
        Equal opportunity is satisfied when TPR is equal across groups for all classes.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted labels
        sensitive_features : np.ndarray
            Protected attribute values
        averaging : str, default='macro'
            Aggregation strategy: 'macro', 'micro', 'per_class'
            
        Returns
        -------
        float or dict
            Equal opportunity difference
        """
        unique_groups = np.unique(sensitive_features)
        
        if averaging == 'per_class':
            results = {}
            
            for cls in self.classes:
                y_true_binary = (y_true == cls).astype(int)
                y_pred_binary = (y_pred == cls).astype(int)
                
                tprs = []
                for group in unique_groups:
                    group_mask = sensitive_features == group
                    if np.sum(group_mask) > 0:
                        yt = y_true_binary[group_mask]
                        yp = y_pred_binary[group_mask]
                        
                        true_positives = np.sum(yt == 1)
                        if true_positives > 0:
                            tpr = np.sum((yt == 1) & (yp == 1)) / true_positives
                            tprs.append(tpr)
                
                results[cls] = max(tprs) - min(tprs) if len(tprs) > 1 else 0.0
            
            return results
        
        elif averaging in ['macro', 'micro']:
            per_class = self.equal_opportunity_multiclass(
                y_true, y_pred, sensitive_features, averaging='per_class'
            )
            return np.mean(list(per_class.values()))
        
        else:
            raise ValueError(f"Unknown averaging strategy: {averaging}")
    
    def evaluate(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive_features: np.ndarray,
        averaging: str = 'macro'
    ) -> Dict[str, Union[float, Dict]]:
        """
        Comprehensive fairness evaluation for multi-class classification.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted labels
        sensitive_features : np.ndarray
            Protected attribute values
        averaging : str, default='macro'
            Aggregation strategy
            
        Returns
        -------
        dict
            Dictionary containing all fairness metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'demographic_parity_difference': self.demographic_parity_multiclass(
                y_pred, sensitive_features, averaging=averaging
            ),
            'equalized_odds_difference': self.equalized_odds_multiclass(
                y_true, y_pred, sensitive_features, averaging=averaging
            ),
            'equal_opportunity_difference': self.equal_opportunity_multiclass(
                y_true, y_pred, sensitive_features, averaging=averaging
            )
        }
        
        # Add per-class metrics if requested
        if averaging == 'per_class':
            metrics['per_class_demographic_parity'] = self.demographic_parity_multiclass(
                y_pred, sensitive_features, averaging='per_class'
            )
            metrics['per_class_equalized_odds'] = self.equalized_odds_multiclass(
                y_true, y_pred, sensitive_features, averaging='per_class'
            )
            metrics['per_class_equal_opportunity'] = self.equal_opportunity_multiclass(
                y_true, y_pred, sensitive_features, averaging='per_class'
            )
        
        return metrics
    
    def group_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        sensitive_features: np.ndarray
    ) -> pd.DataFrame:
        """
        Calculate detailed metrics for each group.
        
        Parameters
        ----------
        y_true : np.ndarray
            True labels
        y_pred : np.ndarray
            Predicted labels
        sensitive_features : np.ndarray
            Protected attribute values
            
        Returns
        -------
        pd.DataFrame
            DataFrame with metrics for each group
        """
        unique_groups = np.unique(sensitive_features)
        results = []
        
        for group in unique_groups:
            group_mask = sensitive_features == group
            yt = y_true[group_mask]
            yp = y_pred[group_mask]
            
            # Calculate metrics
            accuracy = accuracy_score(yt, yp)
            
            # Per-class accuracy
            class_accuracies = {}
            for cls in self.classes:
                cls_mask = yt == cls
                if np.sum(cls_mask) > 0:
                    cls_accuracy = np.mean(yp[cls_mask] == cls)
                    class_accuracies[f'class_{cls}_accuracy'] = cls_accuracy
            
            result = {
                'group': group,
                'size': np.sum(group_mask),
                'accuracy': accuracy,
                **class_accuracies
            }
            
            results.append(result)
        
        return pd.DataFrame(results)
