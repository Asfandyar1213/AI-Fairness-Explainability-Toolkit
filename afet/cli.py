"""
Command-Line Interface for AI Fairness and Explainability Toolkit

Provides user-friendly CLI commands for fairness checking, report generation,
bias mitigation, and model comparison.
"""

import click
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from typing import Optional, List

# Try to import rich for better console output
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich import print as rprint
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False
    console = None


@click.group()
@click.version_option(version='0.2.0')
def cli():
    """
    AI Fairness and Explainability Toolkit (AFET) CLI
    
    A comprehensive toolkit for evaluating and improving AI model fairness.
    """
    pass


@cli.command()
@click.option('--model', '-m', required=True, type=click.Path(exists=True), 
              help='Path to trained model (.pkl, .joblib)')
@click.option('--data', '-d', required=True, type=click.Path(exists=True),
              help='Path to test data (.csv, .parquet)')
@click.option('--target', '-t', required=True,
              help='Name of target column')
@click.option('--sensitive', '-s', required=True,
              help='Comma-separated names of sensitive attributes')
@click.option('--threshold', type=float, default=0.1,
              help='Fairness threshold for pass/fail (default: 0.1)')
@click.option('--verbose', '-v', is_flag=True,
              help='Show detailed output')
def check(model: str, data: str, target: str, sensitive: str, threshold: float, verbose: bool):
    """
    Quick fairness check on a model.
    
    Example:
        afet check -m model.pkl -d data.csv -t approved -s race,gender
    """
    try:
        # Load model
        if RICH_AVAILABLE:
            console.print(f"[cyan]Loading model from {model}...[/cyan]")
        else:
            print(f"Loading model from {model}...")
        
        model_obj = joblib.load(model)
        
        # Load data
        if data.endswith('.csv'):
            df = pd.read_csv(data)
        elif data.endswith('.parquet'):
            df = pd.read_parquet(data)
        else:
            raise ValueError("Data must be .csv or .parquet")
        
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in data")
        
        # Prepare data
        y_true = df[target].values
        sensitive_attrs = [s.strip() for s in sensitive.split(',')]
        
        for attr in sensitive_attrs:
            if attr not in df.columns:
                raise ValueError(f"Sensitive attribute '{attr}' not found in data")
        
        X = df.drop(columns=[target] + sensitive_attrs)
        
        # Make predictions
        y_pred = model_obj.predict(X.values)
        
        # Calculate fairness metrics
        from afet.core.fairness_metrics import FairnessMetrics
        
        results = {}
        for attr in sensitive_attrs:
            fm = FairnessMetrics(protected_attribute=attr)
            metrics = fm.get_comprehensive_metrics(y_pred, y_true, df[attr].values)
            results[attr] = metrics
        
        # Display results
        _display_check_results(results, threshold, verbose)
        
        # Exit code based on fairness
        passed = all(
            metrics.get('demographic_parity_difference', 999) <= threshold and
            metrics.get('equal_opportunity_difference', 999) <= threshold
            for metrics in results.values()
        )
        
        sys.exit(0 if passed else 1)
        
    except Exception as e:
        if RICH_AVAILABLE:
            console.print(f"[red]Error: {str(e)}[/red]")
        else:
            print(f"Error: {str(e)}")
        sys.exit(1)


@cli.command()
@click.option('--model', '-m', required=True, type=click.Path(exists=True),
              help='Path to trained model')
@click.option('--data', '-d', required=True, type=click.Path(exists=True),
              help='Path to test data')
@click.option('--target', '-t', required=True,
              help='Name of target column')
@click.option('--sensitive', '-s', required=True,
              help='Comma-separated names of sensitive attributes')
@click.option('--output', '-o', default='fairness_report.html',
              help='Output path for report (default: fairness_report.html)')
@click.option('--format', type=click.Choice(['html', 'json'], case_sensitive=False),
              default='html', help='Report format')
def report(model: str, data: str, target: str, sensitive: str, output: str, format: str):
    """
    Generate comprehensive fairness audit report.
    
    Example:
        afet report -m model.pkl -d data.csv -t approved -s race,gender -o report.html
    """
    try:
        # Load model and data
        if RICH_AVAILABLE:
            console.print("[cyan]Generating fairness audit report...[/cyan]")
        else:
            print("Generating fairness audit report...")
        
        model_obj = joblib.load(model)
        
        if data.endswith('.csv'):
            df = pd.read_csv(data)
        elif data.endswith('.parquet'):
            df = pd.read_parquet(data)
        else:
            raise ValueError("Data must be .csv or .parquet")
        
        # Prepare data
        y_true = df[target].values
        sensitive_attrs = [s.strip() for s in sensitive.split(',')]
        
        X = df.drop(columns=[target] + sensitive_attrs)
        sensitive_features = {attr: df[attr].values for attr in sensitive_attrs}
        
        # Run audit
        from afet.core.audit import FairnessAuditor
        
        task_type = 'binary'  # Default, could be detected
        auditor = FairnessAuditor(
            model=model_obj,
            model_name=Path(model).stem,
            task_type=task_type
        )
        
        audit_results = auditor.audit(
            X=X.values,
            y_true=y_true,
            sensitive_features=sensitive_features
        )
        
        # Generate report
        if format == 'html':
            output_path = auditor.generate_html_report(audit_results, output)
        else:
            output_path = auditor.to_json(output)
        
        if RICH_AVAILABLE:
            console.print(f"[green]✓ Report generated: {output_path}[/green]")
            console.print(f"[yellow]Risk Level: {audit_results['risk_assessment']['risk_level']}[/yellow]")
            console.print(f"[yellow]Risk Score: {audit_results['risk_assessment']['risk_score']}/100[/yellow]")
        else:
            print(f"✓ Report generated: {output_path}")
            print(f"Risk Level: {audit_results['risk_assessment']['risk_level']}")
            print(f"Risk Score: {audit_results['risk_assessment']['risk_score']}/100")
        
    except Exception as e:
        if RICH_AVAILABLE:
            console.print(f"[red]Error: {str(e)}[/red]")
        else:
            print(f"Error: {str(e)}")
        sys.exit(1)


@cli.command()
@click.option('--model', '-m', required=True, type=click.Path(exists=True),
              help='Path to trained model')
@click.option('--data', '-d', required=True, type=click.Path(exists=True),
              help='Path to training data')
@click.option('--target', '-t', required=True,
              help='Name of target column')
@click.option('--sensitive', '-s', required=True,
              help='Name of sensitive attribute')
@click.option('--method', type=click.Choice(['reweighing', 'prejudice_remover', 'calibrated_eo'],
                                           case_sensitive=False),
              default='reweighing',
              help='Bias mitigation method')
@click.option('--save', required=True,
              help='Path to save mitigated model')
def mitigate(model: str, data: str, target: str, sensitive: str, method: str, save: str):
    """
    Apply bias mitigation to a model.
    
    Example:
        afet mitigate -m model.pkl -d train.csv -t approved -s race --method reweighing --save mitigated.pkl
    """
    try:
        if RICH_AVAILABLE:
            console.print(f"[cyan]Applying {method} bias mitigation...[/cyan]")
        else:
            print(f"Applying {method} bias mitigation...")
        
        # Load data
        if data.endswith('.csv'):
            df = pd.read_csv(data)
        elif data.endswith('.parquet'):
            df = pd.read_parquet(data)
        else:
            raise ValueError("Data must be .csv or .parquet")
        
        y = df[target].values
        X = df.drop(columns=[target])
        sensitive_values = df[sensitive].values
        
        # Load original model
        original_model = joblib.load(model)
        
        if method == 'reweighing':
            from afet.core.bias_mitigation import Reweighing
            from sklearn.base import clone
            
            # Apply reweighing
            reweigher = Reweighing(sensitive_attr=sensitive, target_attr=target)
            
            # Create DataFrame with necessary columns
            df_temp = df.copy()
            weights = reweigher.fit_transform(df_temp[[sensitive, target]])
            
            # Retrain model with weights
            mitigated_model = clone(original_model)
            X_clean = df.drop(columns=[target, sensitive])
            mitigated_model.fit(X_clean.values, y, sample_weight=weights)
            
        elif method == 'prejudice_remover':
            from afet.core.bias_mitigation import PrejudiceRemover
            
            mitigated_model = PrejudiceRemover(
                eta=1.0,
                sensitive_cols=[sensitive]
            )
            X_clean = df.drop(columns=[target])
            mitigated_model.fit(X_clean.values, y, sensitive=sensitive_values)
            
        elif method == 'calibrated_eo':
            from afet.core.bias_mitigation import CalibratedEqualizedOddsPostprocessing
            
            # Train on original model predictions
            X_clean = df.drop(columns=[target, sensitive])
            y_prob = original_model.predict_proba(X_clean.values)[:, 1]
            
            post_processor = CalibratedEqualizedOddsPostprocessing(cost_constraint='weighted')
            post_processor.fit(y, y_prob, sensitive=sensitive_values)
            
            # Save both model and post-processor
            mitigated_model = {
                'model': original_model,
                'post_processor': post_processor
            }
        
        # Save mitigated model
        joblib.dump(mitigated_model, save)
        
        if RICH_AVAILABLE:
            console.print(f"[green]✓ Mitigated model saved to: {save}[/green]")
        else:
            print(f"✓ Mitigated model saved to: {save}")
        
    except Exception as e:
        if RICH_AVAILABLE:
            console.print(f"[red]Error: {str(e)}[/red]")
        else:
            print(f"Error: {str(e)}")
        sys.exit(1)


@cli.command()
@click.option('--models', '-m', required=True,
              help='Comma-separated paths to models')
@click.option('--data', '-d', required=True, type=click.Path(exists=True),
              help='Path to test data')
@click.option('--target', '-t', required=True,
              help='Name of target column')
@click.option('--sensitive', '-s', required=True,
              help='Name of sensitive attribute')
@click.option('--output', '-o',
              help='Optional output file for results (.csv)')
def compare(models: str, data: str, target: str, sensitive: str, output: Optional[str]):
    """
    Compare multiple models on fairness and performance.
    
    Example:
        afet compare -m model1.pkl,model2.pkl,model3.pkl -d test.csv -t approved -s race
    """
    try:
        # Load models
        model_paths = [p.strip() for p in models.split(',')]
        model_objs = {}
        
        for path in model_paths:
            model_name = Path(path).stem
            model_objs[model_name] = joblib.load(path)
        
        if RICH_AVAILABLE:
            console.print(f"[cyan]Comparing {len(model_objs)} models...[/cyan]")
        else:
            print(f"Comparing {len(model_objs)} models...")
        
        # Load data
        if data.endswith('.csv'):
            df = pd.read_csv(data)
        elif data.endswith('.parquet'):
            df = pd.read_parquet(data)
        else:
            raise ValueError("Data must be .csv or .parquet")
        
        y_true = df[target].values
        X = df.drop(columns=[target, sensitive])
        sensitive_values = df[sensitive].values
        
        # Compare models
        from afet.core.model_comparison import ModelComparator
        
        comparator = ModelComparator(protected_attribute=sensitive)
        
        results = []
        for name, model in model_objs.items():
            metrics = comparator.evaluate_model(
                model=model,
                X=X.values,
                y_true=y_true,
                sensitive_features=sensitive_values,
                model_name=name
            )
            results.append(metrics)
        
        # Display results
        results_df = pd.DataFrame(results)
        _display_comparison_results(results_df)
        
        # Save if requested
        if output:
            results_df.to_csv(output, index=False)
            if RICH_AVAILABLE:
                console.print(f"[green]✓ Results saved to: {output}[/green]")
            else:
                print(f"✓ Results saved to: {output}")
        
    except Exception as e:
        if RICH_AVAILABLE:
            console.print(f"[red]Error: {str(e)}[/red]")
        else:
            print(f"Error: {str(e)}")
        sys.exit(1)


def _display_check_results(results: dict, threshold: float, verbose: bool):
    """Display fairness check results."""
    if RICH_AVAILABLE:
        # Create table
        table = Table(title="Fairness Check Results", show_header=True, header_style="bold cyan")
        table.add_column("Sensitive Attribute", style="cyan")
        table.add_column("Accuracy", justify="right")
        table.add_column("Demographic Parity", justify="right")
        table.add_column("Equal Opportunity", justify="right")
        table.add_column("Status", justify="center")
        
        for attr, metrics in results.items():
            dp = metrics.get('statistical_parity_difference', 0)
            eo = metrics.get('equal_opportunity_difference', 0)  
            acc = metrics.get('accuracy', 0)
            
            # Determine status
            if dp <= threshold and eo <= threshold:
                status = "[green]✓ PASS[/green]"
            else:
                status = "[red]✗ FAIL[/red]"
            
            table.add_row(
                attr,
                f"{acc:.3f}",
                f"{dp:.3f}",
                f"{eo:.3f}",
                status
            )
        
        console.print(table)
        
        # Summary
        all_passed = all(
            metrics.get('statistical_parity_difference', 999) <= threshold and
            metrics.get('equal_opportunity_difference', 999) <= threshold
            for metrics in results.values()
        )
        
        if all_passed:
            console.print(Panel("[green]✓ Model PASSED fairness check[/green]", border_style="green"))
        else:
            console.print(Panel("[red]✗ Model FAILED fairness check[/red]", border_style="red"))
    else:
        # Simple text output
        print("\n=== Fairness Check Results ===")
        for attr, metrics in results.items():
            print(f"\nSensitive Attribute: {attr}")
            print(f"  Accuracy: {metrics.get('accuracy', 0):.3f}")
            print(f"  Demographic Parity: {metrics.get('statistical_parity_difference', 0):.3f}")
            print(f"  Equal Opportunity: {metrics.get('equal_opportunity_difference', 0):.3f}")


def _display_comparison_results(results_df: pd.DataFrame):
    """Display model comparison results."""
    if RICH_AVAILABLE:
        # Create table
        table = Table(title="Model Comparison", show_header=True, header_style="bold cyan")
        
        for col in results_df.columns:
            table.add_column(col, justify="right" if col != "model" else "left")
        
        for _, row in results_df.iterrows():
            table.add_row(*[f"{v:.3f}" if isinstance(v, float) else str(v) for v in row])
        
        console.print(table)
    else:
        # Simple text output
        print("\n=== Model Comparison ===")
        print(results_df.to_string(index=False))


if __name__ == '__main__':
    cli()
