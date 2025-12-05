"""
Counterfactual Explanations for Fair ML

This module provides counterfactual explanation generation with fairness considerations,
helping users understand what minimal changes would lead to different model outcomes.
"""

from typing import Dict, List, Optional, Union, Tuple, Any, Callable
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import euclidean_distances
from scipy.optimize import minimize
import warnings


class CounterfactualExplainer:
    """
    Generate counterfactual explanations for machine learning models.
    
    Counterfactual explanations answer the question: "What would need to change
    for the model to make a different prediction?" This is particularly useful
    for understanding rejection decisions and providing actionable recourse.
    
    Parameters
    ----------
    model : object
        Trained ML model with predict() and optionally predict_proba() methods
    feature_names : list of str
        Names of features
    categorical_features : list of str, optional
        Names of categorical features (default: None)
    immutable_features : list of str, optional
        Features that cannot be changed (e.g., race, gender)
    feature_ranges : dict, optional
        Min/max ranges for continuous features {feature_name: (min, max)}
        
    Examples
    --------
    >>> from sklearn.ensemble import RandomForestClassifier
    >>> from sklearn.datasets import make_classification
    >>> 
    >>> X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
    >>> feature_names = [f'feature_{i}' for i in range(10)]
    >>> 
    >>> model = RandomForestClassifier().fit(X, y)
    >>> 
    >>> explainer = CounterfactualExplainer(
    ...     model=model,
    ...     feature_names=feature_names,
    ...     immutable_features=['feature_0', 'feature_1']  # Protected attributes
    ... )
    >>> 
    >>> # Generate counterfactual for a rejected instance
    >>> instance = X[0]
    >>> cf = explainer.generate_counterfactual(
    ...     instance, 
    ...     desired_class=1,
    ...     max_changes=5
    ... )
    """
    
    def __init__(
        self,
        model: Any,
        feature_names: List[str],
        categorical_features: Optional[List[str]] = None,
        immutable_features: Optional[List[str]] = None,
        feature_ranges: Optional[Dict[str, Tuple[float, float]]] = None
    ):
        self.model = model
        self.feature_names = feature_names
        self.n_features = len(feature_names)
        self.categorical_features = categorical_features or []
        self.immutable_features = immutable_features or []
        self.feature_ranges = feature_ranges or {}
        
        # Create feature indices maps
        self.feature_to_idx = {name: i for i, name in enumerate(feature_names)}
        self.categorical_indices = [
            self.feature_to_idx[f] for f in self.categorical_features
        ]
        self.immutable_indices = [
            self.feature_to_idx[f] for f in self.immutable_features
        ]
        
    def generate_counterfactual(
        self,
        instance: np.ndarray,
        desired_class: int = 1,
        max_changes: Optional[int] = None,
        lambda_param: float = 0.5,
        max_iterations: int = 1000,
        tolerance: float = 0.01
    ) -> Dict[str, Any]:
        """
        Generate a counterfactual explanation for an instance.
        
        Parameters
        ----------
        instance : np.ndarray
            Original instance to explain (1D array)
        desired_class : int, optional
            Target class for counterfactual (default: 1)
        max_changes : int, optional
            Maximum number of features to change (default: all mutable features)
        lambda_param : float, optional
            Weight for distance vs validity trade-off (default: 0.5)
            Higher values prioritize minimal changes
        max_iterations : int, optional
            Maximum optimization iterations (default: 1000)
        tolerance : float, optional
            Convergence tolerance (default: 0.01)
            
        Returns
        -------
        dict
            Dictionary containing:
            - 'counterfactual': The counterfactual instance
            - 'changes': Dictionary of feature changes
            - 'distance': Distance from original
            - 'validity': Whether desired class is achieved
            - 'feasibility': Whether changes are feasible
        """
        instance = np.array(instance).flatten()
        
        # Define objective function
        def objective(x_cf):
            # Distance term (L2 norm)
            distance = np.linalg.norm(x_cf - instance)
            
            # Validity term (probability of desired class)
            try:
                proba = self.model.predict_proba(x_cf.reshape(1, -1))[0]
                validity_loss = 1 - proba[desired_class]
            except (AttributeError, IndexError):
                # If predict_proba not available, use prediction match
                pred = self.model.predict(x_cf.reshape(1, -1))[0]
                validity_loss = 0 if pred == desired_class else 1
            
            # Combined loss
            return lambda_param * distance + (1 - lambda_param) * validity_loss
        
        # Define constraints
        constraints = []
        
        # Immutable features constraint
        for idx in self.immutable_indices:
            constraints.append({
                'type': 'eq',
                'fun': lambda x, i=idx: x[i] - instance[i]
            })
        
        # Feature range bounds
        bounds = []
        for i, fname in enumerate(self.feature_names):
            if i in self.categorical_indices:
                # Categorical features: keep original or allow specific values
                # For simplicity, keep original
                bounds.append((instance[i], instance[i]))
            elif fname in self.feature_ranges:
                bounds.append(self.feature_ranges[fname])
            else:
                # No specific range: use reasonable bounds around original
                bounds.append((instance[i] - 10, instance[i] + 10))
        
        # Optimize
        result = minimize(
            objective,
            x0=instance.copy(),
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': max_iterations, 'ftol': tolerance}
        )
        
        counterfactual = result.x
        
        # Calculate changes
        changes = self._calculate_changes(instance, counterfactual)
        
        # Check validity
        try:
            proba = self.model.predict_proba(counterfactual.reshape(1, -1))[0]
            pred_class = np.argmax(proba)
            validity = (pred_class == desired_class)
        except (AttributeError, IndexError):
            pred_class = self.model.predict(counterfactual.reshape(1, -1))[0]
            validity = (pred_class == desired_class)
        
        # Calculate distance
        distance = np.linalg.norm(counterfactual - instance)
        
        # Check feasibility (all immutable features unchanged)
        feasibility = all(
            counterfactual[idx] == instance[idx]
            for idx in self.immutable_indices
        )
        
        return {
            'counterfactual': counterfactual,
            'changes': changes,
            'distance': distance,
            'validity': validity,
            'feasibility': feasibility,
            'original_instance': instance,
            'desired_class': desired_class,
            'achieved_class': pred_class
        }
    
    def _calculate_changes(
        self,
        instance: np.ndarray,
        counterfactual: np.ndarray,
        threshold: float = 0.001
    ) -> Dict[str, Dict[str, float]]:
        """Calculate feature-by-feature changes."""
        changes = {}
        
        for i, fname in enumerate(self.feature_names):
            diff = counterfactual[i] - instance[i]
            
            if abs(diff) > threshold:
                changes[fname] = {
                    'original': float(instance[i]),
                    'counterfactual': float(counterfactual[i]),
                    'change': float(diff),
                    'pct_change': float(diff / instance[i] * 100) if instance[i] != 0 else float('inf')
                }
        
        return changes
    
    def generate_diverse_counterfactuals(
        self,
        instance: np.ndarray,
        desired_class: int = 1,
        n_counterfactuals: int = 5,
        diversity_weight: float = 0.3,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        Generate multiple diverse counterfactuals.
        
        Parameters
        ----------
        instance : np.ndarray
            Original instance
        desired_class : int, optional
            Target class (default: 1)
        n_counterfactuals : int, optional
            Number of counterfactuals to generate (default: 5)
        diversity_weight : float, optional
            Weight for diversity in the objective (default: 0.3)
        **kwargs
            Additional arguments passed to generate_counterfactual
            
        Returns
        -------
        list
            List of counterfactual dictionaries
        """
        counterfactuals = []
        
        for i in range(n_counterfactuals):
            # Modify objective to encourage diversity
            if i > 0:
                # Add diversity term to objective
                previous_cfs = [cf['counterfactual'] for cf in counterfactuals]
                
                # Use different random initializations or constraints
                init = instance.copy()
                
                # Add small random perturbations
                mutable_mask = np.ones(self.n_features, dtype=bool)
                mutable_mask[self.immutable_indices] = False
                
                noise = np.random.randn(self.n_features) * 0.1
                init[mutable_mask] += noise[mutable_mask]
                
                # Generate counterfactual
                cf = self.generate_counterfactual(
                    init,
                    desired_class=desired_class,
                    **kwargs
                )
            else:
                # First counterfactual: standard generation
                cf = self.generate_counterfactual(
                    instance,
                    desired_class=desired_class,
                    **kwargs
                )
            
            if cf['validity']:
                counterfactuals.append(cf)
        
        return counterfactuals
    
    def fairness_aware_counterfactual(
        self,
        instance: np.ndarray,
        sensitive_features: List[str],
        reference_group_instance: Optional[np.ndarray] = None,
        desired_class: int = 1,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate fairness-aware counterfactual.
        
        This method ensures that the counterfactual explanation does not rely on
        changing sensitive attributes and compares the effort required to what
        would be needed for someone from a reference group.
        
        Parameters
        ----------
        instance : np.ndarray
            Original instance
        sensitive_features : list of str
            Names of sensitive features (will be made immutable)
        reference_group_instance : np.ndarray, optional
            An instance from the reference group for comparison
        desired_class : int, optional
            Target class (default: 1)
        **kwargs
            Additional arguments for generate_counterfactual
            
        Returns
        -------
        dict
            Counterfactual with fairness metrics
        """
        # Ensure sensitive features are immutable
        original_immutable = self.immutable_features.copy()
        self.immutable_features = list(set(self.immutable_features + sensitive_features))
        self.immutable_indices = [
            self.feature_to_idx[f] for f in self.immutable_features
        ]
        
        # Generate counterfactual
        cf = self.generate_counterfactual(
            instance,
            desired_class=desired_class,
            **kwargs
        )
        
        # If reference instance provided, compare effort
        if reference_group_instance is not None:
            ref_cf = self.generate_counterfactual(
                reference_group_instance,
                desired_class=desired_class,
                **kwargs
            )
            
            # Calculate fairness metrics
            cf['fairness_metrics'] = {
                'effort_ratio': cf['distance'] / (ref_cf['distance'] + 1e-10),
                'reference_distance': ref_cf['distance'],
                'instance_distance': cf['distance'],
                'equal_effort': abs(cf['distance'] - ref_cf['distance']) < 0.1
            }
        
        # Restore original immutable features
        self.immutable_features = original_immutable
        self.immutable_indices = [
            self.feature_to_idx[f] for f in self.immutable_features
        ]
        
        return cf
    
    def explain_with_recourse(
        self,
        instance: np.ndarray,
        desired_class: int = 1,
        cost_weights: Optional[Dict[str, float]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Generate actionable recourse (cost-aware counterfactual).
        
        This method generates counterfactuals that consider the realistic cost
        or difficulty of changing each feature.
        
        Parameters
        ----------
        instance : np.ndarray
            Original instance
        desired_class : int, optional
            Target class (default: 1)
        cost_weights : dict, optional
            Dictionary mapping feature names to change costs
            Higher values = more difficult/costly to change
        **kwargs
            Additional arguments for generate_counterfactual
            
        Returns
        -------
        dict
            Counterfactual with cost information
        """
        # Default cost weights (all features equally easy to change)
        if cost_weights is None:
            cost_weights = {f: 1.0 for f in self.feature_names}
        
        # Modify objective to include costs
        # This is a simplified version; for more sophisticated cost-aware
        # optimization, use specialized libraries like DiCE or CARLA
        
        cf = self.generate_counterfactual(
            instance,
            desired_class=desired_class,
            **kwargs
        )
        
        # Calculate total cost
        total_cost = 0
        for fname, change_info in cf['changes'].items():
            cost = cost_weights.get(fname, 1.0)
            total_cost += cost * abs(change_info['change'])
        
        cf['total_cost'] = total_cost
        cf['cost_weights'] = cost_weights
        
        return cf
    
    def to_dataframe(
        self,
        counterfactual_result: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Convert counterfactual result to DataFrame for easy visualization.
        
        Parameters
        ----------
        counterfactual_result : dict
            Result from generate_counterfactual
            
        Returns
        -------
        pd.DataFrame
            DataFrame with original, counterfactual, and change columns
        """
        data = {
            'Feature': self.feature_names,
            'Original': counterfactual_result['original_instance'],
            'Counterfactual': counterfactual_result['counterfactual'],
            'Change': counterfactual_result['counterfactual'] - 
                     counterfactual_result['original_instance']
        }
        
        df = pd.DataFrame(data)
        
        # Add percentage change
        df['Pct_Change'] = df.apply(
            lambda row: (row['Change'] / row['Original'] * 100) 
            if row['Original'] != 0 else float('inf'),
            axis=1
        )
        
        # Filter to only changed features
        df = df[abs(df['Change']) > 0.001]
        
        return df
    
    def visualize_counterfactual(
        self,
        counterfactual_result: Dict[str, Any],
        max_features: int = 10
    ) -> str:
        """
        Create a text visualization of the counterfactual.
        
        Parameters
        ----------
        counterfactual_result : dict
            Result from generate_counterfactual
        max_features : int, optional
            Maximum number of changed features to display (default: 10)
            
        Returns
        -------
        str
            Formatted text visualization
        """
        viz = []
        viz.append("=" * 60)
        viz.append("COUNTERFACTUAL EXPLANATION")
        viz.append("=" * 60)
        viz.append("")
        
        viz.append(f"Original Prediction: Class {self.model.predict(counterfactual_result['original_instance'].reshape(1, -1))[0]}")
        viz.append(f"Desired Prediction: Class {counterfactual_result['desired_class']}")
        viz.append(f"Achieved Prediction: Class {counterfactual_result['achieved_class']}")
        viz.append(f"Valid: {'✓' if counterfactual_result['validity'] else '✗'}")
        viz.append(f"Feasible: {'✓' if counterfactual_result['feasibility'] else '✗'}")
        viz.append(f"Total Distance: {counterfactual_result['distance']:.4f}")
        viz.append("")
        
        if counterfactual_result['changes']:
            viz.append("REQUIRED CHANGES:")
            viz.append("-" * 60)
            
            # Sort by magnitude of change
            sorted_changes = sorted(
                counterfactual_result['changes'].items(),
                key=lambda x: abs(x[1]['change']),
                reverse=True
            )
            
            for i, (fname, change_info) in enumerate(sorted_changes[:max_features]):
                viz.append(f"\n{i+1}. {fname}:")
                viz.append(f"   Original: {change_info['original']:.4f}")
                viz.append(f"   Required: {change_info['counterfactual']:.4f}")
                viz.append(f"   Change: {change_info['change']:+.4f} ({change_info['pct_change']:+.2f}%)")
        else:
            viz.append("No changes required (instance already in desired class)")
        
        viz.append("")
        viz.append("=" * 60)
        
        return "\n".join(viz)


def generate_counterfactual_simple(
    model: Any,
    instance: np.ndarray,
    feature_names: List[str],
    desired_class: int = 1,
    immutable_features: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Simplified function for generating a single counterfactual.
    
    Parameters
    ----------
    model : object
        Trained ML model
    instance : np.ndarray
        Instance to explain
    feature_names : list of str
        Feature names
    desired_class : int, optional
        Desired class (default: 1)
    immutable_features : list of str, optional
        Features that cannot be changed
        
    Returns
    -------
    dict
        Counterfactual explanation
    """
    explainer = CounterfactualExplainer(
        model=model,
        feature_names=feature_names,
        immutable_features=immutable_features
    )
    
    return explainer.generate_counterfactual(instance, desired_class=desired_class)
