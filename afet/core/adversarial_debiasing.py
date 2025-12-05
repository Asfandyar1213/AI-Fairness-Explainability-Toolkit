"""
Adversarial Debiasing for Fair Machine Learning

This module implements adversarial debiasing, an in-processing technique that learns
fair representations by training a classifier while simultaneously training an adversary
that tries to predict sensitive attributes from the learned representations.
"""

from typing import Dict, List, Optional, Union, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import check_X_y, check_array
import warnings


class AdversarialDebiasing(BaseEstimator, ClassifierMixin):
    """
    Adversarial debiasing for fair machine learning.
    
    This method learns fair representations by training a predictor network to
    predict the target variable while simultaneously training an adversary network
    to predict the sensitive attribute. The predictor is trained to fool the adversary,
    creating representations that are invariant to the sensitive attribute.
    
    Parameters
    ----------
    backend : str, optional
        Deep learning backend: 'tensorflow' or 'pytorch' (default: 'tensorflow')
    adversary_loss_weight : float, optional
        Weight for adversarial loss (default: 1.0)
        Higher values enforce stronger fairness
    predictor_hidden_dims : list of int, optional
        Hidden layer dimensions for predictor (default: [64, 32])
    adversary_hidden_dims : list of int, optional
        Hidden layer dimensions for adversary (default: [32])
    learning_rate : float, optional
        Learning rate for optimization (default: 0.001)
    n_epochs : int, optional
        Number of training epochs (default: 50)
    batch_size : int, optional
        Mini-batch size (default: 32)
    random_state : int, optional
        Random seed for reproducibility
    verbose : bool, optional
        Whether to print training progress (default: False)
        
    Examples
    --------
    >>> from sklearn.datasets import make_classification
    >>> from sklearn.model_selection import train_test_split
    >>> 
    >>> X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    >>> sensitive = np.random.choice([0, 1], size=1000)
    >>> 
    >>> X_train, X_test, y_train, y_test, s_train, s_test = train_test_split(
    ...     X, y, sensitive, test_size=0.3, random_state=42
    ... )
    >>> 
    >>> # Train adversarial debiasing model
    >>> model = AdversarialDebiasing(backend='tensorflow', n_epochs=20)
    >>> model.fit(X_train, y_train, sensitive_features=s_train)
    >>> 
    >>> # Make predictions
    >>> y_pred = model.predict(X_test)
    """
    
    def __init__(
        self,
        backend: str = 'tensorflow',
        adversary_loss_weight: float = 1.0,
        predictor_hidden_dims: List[int] = None,
        adversary_hidden_dims: List[int] = None,
        learning_rate: float = 0.001,
        n_epochs: int = 50,
        batch_size: int = 32,
        random_state: Optional[int] = None,
        verbose: bool = False
    ):
        self.backend = backend.lower()
        self.adversary_loss_weight = adversary_loss_weight
        self.predictor_hidden_dims = predictor_hidden_dims or [64, 32]
        self.adversary_hidden_dims = adversary_hidden_dims or [32]
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose
        
        self.model_ = None
        self.classes_ = None
        self.n_features_ = None
        
        # Validate backend
        if self.backend not in ['tensorflow', 'pytorch']:
            raise ValueError("backend must be 'tensorflow' or 'pytorch'")
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sensitive_features: Union[np.ndarray, pd.Series]
    ):
        """
        Train the adversarial debiasing model.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data
        y : array-like of shape (n_samples,)
            Target values
        sensitive_features : array-like of shape (n_samples,)
            Sensitive attribute values
            
        Returns
        -------
        self
            Fitted estimator
        """
        # Convert to numpy arrays
        X, y = check_X_y(X, y)
        sensitive_features = np.asarray(sensitive_features)
        
        self.classes_ = np.unique(y)
        self.n_features_ = X.shape[1]
        
        # Encode labels if necessary
        if not np.issubdtype(y.dtype, np.number):
            le_y = LabelEncoder()
            y = le_y.fit_transform(y)
        else:
            y = y.astype(int)
        
        if not np.issubdtype(sensitive_features.dtype, np.number):
            le_s = LabelEncoder()
            sensitive_features = le_s.fit_transform(sensitive_features)
        else:
            sensitive_features = sensitive_features.astype(int)
        
        # Train based on backend
        if self.backend == 'tensorflow':
            self._fit_tensorflow(X, y, sensitive_features)
        else:  # pytorch
            self._fit_pytorch(X, y, sensitive_features)
        
        return self
    
    def _fit_tensorflow(self, X, y, sensitive_features):
        """Train using TensorFlow/Keras."""
        try:
            import tensorflow as tf
            from tensorflow import keras
            from tensorflow.keras import layers
        except ImportError:
            raise ImportError(
                "TensorFlow is required for backend='tensorflow'. "
                "Install with: pip install tensorflow"
            )
        
        # Set random seed
        if self.random_state is not None:
            tf.random.set_seed(self.random_state)
            np.random.seed(self.random_state)
        
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))
        n_sensitive_classes = len(np.unique(sensitive_features))
        
        # Build predictor network
        input_layer = layers.Input(shape=(n_features,), name='input')
        
        # Shared representation layer
        representation = input_layer
        for i, dim in enumerate(self.predictor_hidden_dims):
            representation = layers.Dense(
                dim, activation='relu', name=f'predictor_hidden_{i}'
            )(representation)
        
        # Predictor output
        predictor_output = layers.Dense(
            n_classes, activation='softmax', name='predictor_output'
        )(representation)
        
        # Adversary network (tries to predict sensitive attribute from representation)
        adversary = representation
        for i, dim in enumerate(self.adversary_hidden_dims):
            adversary = layers.Dense(
                dim, activation='relu', name=f'adversary_hidden_{i}'
            )(adversary)
        
        adversary_output = layers.Dense(
            n_sensitive_classes, activation='softmax', name='adversary_output'
        )(adversary)
        
        # Build model
        model = keras.Model(
            inputs=input_layer,
            outputs=[predictor_output, adversary_output]
        )
        
        # Custom training step
        optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        loss_fn = keras.losses.SparseCategoricalCrossentropy()
        
        # Convert to tf.data.Dataset
        dataset = tf.data.Dataset.from_tensor_slices((
            X.astype(np.float32),
            y.astype(np.int32),
            sensitive_features.astype(np.int32)
        ))
        dataset = dataset.shuffle(buffer_size=n_samples).batch(self.batch_size)
        
        # Training loop
        for epoch in range(self.n_epochs):
            epoch_pred_loss = 0
            epoch_adv_loss = 0
            n_batches = 0
            
            for batch_X, batch_y, batch_s in dataset:
                with tf.GradientTape() as tape:
                    # Forward pass
                    pred_output, adv_output = model(batch_X, training=True)
                    
                    # Predictor loss (we want to minimize this)
                    pred_loss = loss_fn(batch_y, pred_output)
                    
                    # Adversary loss (we want to maximize this for the predictor)
                    # So we minimize the negative loss
                    adv_loss = loss_fn(batch_s, adv_output)
                    
                    # Combined loss
                    # Predictor wants to minimize pred_loss and maximize adv_loss
                    # (make adversary fail)
                    total_loss = pred_loss - self.adversary_loss_weight * adv_loss
                
                # Compute gradients and update weights
                gradients = tape.gradient(total_loss, model.trainable_variables)
                optimizer.apply_gradients(zip(gradients, model.trainable_variables))
                
                epoch_pred_loss += pred_loss.numpy()
                epoch_adv_loss += adv_loss.numpy()
                n_batches += 1
            
            if self.verbose and (epoch + 1) % 10 == 0:
                avg_pred_loss = epoch_pred_loss / n_batches
                avg_adv_loss = epoch_adv_loss / n_batches
                print(f"Epoch {epoch+1}/{self.n_epochs} - "
                      f"Pred Loss: {avg_pred_loss:.4f}, "
                      f"Adv Loss: {avg_adv_loss:.4f}")
        
        self.model_ = model
    
    def _fit_pytorch(self, X, y, sensitive_features):
        """Train using PyTorch."""
        try:
            import torch
            import torch.nn as nn
            import torch.optim as optim
            from torch.utils.data import TensorDataset, DataLoader
        except ImportError:
            raise ImportError(
                "PyTorch is required for backend='pytorch'. "
                "Install with: pip install torch"
            )
        
        # Set random seed
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)
        
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))
        n_sensitive_classes = len(np.unique(sensitive_features))
        
        # Define neural network
        class AdversarialNet(nn.Module):
            def __init__(self, input_dim, predictor_dims, adversary_dims, n_classes, n_sensitive):
                super(AdversarialNet, self).__init__()
                
                # Predictor network
                predictor_layers = []
                prev_dim = input_dim
                for dim in predictor_dims:
                    predictor_layers.extend([
                        nn.Linear(prev_dim, dim),
                        nn.ReLU()
                    ])
                    prev_dim = dim
                predictor_layers.append(nn.Linear(prev_dim, n_classes))
                self.predictor = nn.Sequential(*predictor_layers)
                
                # Adversary network (uses representation from predictor)
                # Get representation dimension (last hidden layer of predictor)
                repr_dim = predictor_dims[-1]
                adversary_layers = []
                prev_dim = repr_dim
                for dim in adversary_dims:
                    adversary_layers.extend([
                        nn.Linear(prev_dim, dim),
                        nn.ReLU()
                    ])
                    prev_dim = dim
                adversary_layers.append(nn.Linear(prev_dim, n_sensitive))
                self.adversary = nn.Sequential(*adversary_layers)
                
                # Store representation layer index
                self.repr_layer_idx = -2  # Before the final output layer
            
            def forward(self, x):
                # Get representation (before final layer)
                representation = x
                for i, layer in enumerate(self.predictor[:-1]):
                    representation = layer(representation)
                
                # Predictor output
                pred_output = self.predictor[-1](representation)
                
                # Adversary output (from representation)
                adv_output = self.adversary(representation)
                
                return pred_output, adv_output
        
        # Create model
        model = AdversarialNet(
            input_dim=n_features,
            predictor_dims=self.predictor_hidden_dims,
            adversary_dims=self.adversary_hidden_dims,
            n_classes=n_classes,
            n_sensitive=n_sensitive_classes
        )
        
        # Create data loader
        tensor_X = torch.FloatTensor(X)
        tensor_y = torch.LongTensor(y)
        tensor_s = torch.LongTensor(sensitive_features)
        
        dataset = TensorDataset(tensor_X, tensor_y, tensor_s)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)
        
        # Optimizer and loss
        optimizer = optim.Adam(model.parameters(), lr=self.learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        model.train()
        for epoch in range(self.n_epochs):
            epoch_pred_loss = 0
            epoch_adv_loss = 0
            n_batches = 0
            
            for batch_X, batch_y, batch_s in dataloader:
                optimizer.zero_grad()
                
                # Forward pass
                pred_output, adv_output = model(batch_X)
                
                # Losses
                pred_loss = criterion(pred_output, batch_y)
                adv_loss = criterion(adv_output, batch_s)
                
                # Combined loss
                # Predictor wants low pred_loss and high adv_loss (adversary fails)
                total_loss = pred_loss - self.adversary_loss_weight * adv_loss
                
                # Backward pass
                total_loss.backward()
                optimizer.step()
                
                epoch_pred_loss += pred_loss.item()
                epoch_adv_loss += adv_loss.item()
                n_batches += 1
            
            if self.verbose and (epoch + 1) % 10 == 0:
                avg_pred_loss = epoch_pred_loss / n_batches
                avg_adv_loss = epoch_adv_loss / n_batches
                print(f"Epoch {epoch+1}/{self.n_epochs} - "
                      f"Pred Loss: {avg_pred_loss:.4f}, "
                      f"Adv Loss: {avg_adv_loss:.4f}")
        
        model.eval()
        self.model_ = model
    
    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Predict class probabilities.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples
            
        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Class probabilities
        """
        X = check_array(X)
        
        if self.backend == 'tensorflow':
            import tensorflow as tf
            pred_output, _ = self.model_(X.astype(np.float32), training=False)
            return pred_output.numpy()
        else:  # pytorch
            import torch
            self.model_.eval()
            with torch.no_grad():
                tensor_X = torch.FloatTensor(X)
                pred_output, _ = self.model_(tensor_X)
                proba = torch.softmax(pred_output, dim=1).numpy()
            return proba
    
    def predict(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Predict class labels.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples
            
        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted class labels
        """
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)
    
    def get_representation(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """
        Get learned fair representation.
        
        This method returns the intermediate representation learned by the predictor,
        which should be invariant to the sensitive attribute.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input samples
            
        Returns
        -------
        representation : ndarray of shape (n_samples, representation_dim)
            Learned fair representation
        """
        X = check_array(X)
        
        if self.backend == 'tensorflow':
            import tensorflow as tf
            # Get output of last hidden layer before predictor output
            representation_model = tf.keras.Model(
                inputs=self.model_.input,
                outputs=self.model_.layers[-3].output  # Last hidden layer
            )
            return representation_model(X.astype(np.float32), training=False).numpy()
        else:  # pytorch
            import torch
            self.model_.eval()
            with torch.no_grad():
                tensor_X = torch.FloatTensor(X)
                # Get representation (before final predictor layer)
                representation = tensor_X
                for layer in self.model_.predictor[:-1]:
                    representation = layer(representation)
                return representation.numpy()


def adversarial_debias(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sensitive_train: np.ndarray,
    backend: str = 'tensorflow',
    adversary_loss_weight: float = 1.0,
    n_epochs: int = 50,
    verbose: bool = False
) -> AdversarialDebiasing:
    """
    Simplified function for adversarial debiasing.
    
    Parameters
    ----------
    X_train : np.ndarray
        Training data
    y_train : np.ndarray
        Training labels
    sensitive_train : np.ndarray
        Sensitive attribute values
    backend : str, optional
        'tensorflow' or 'pytorch' (default: 'tensorflow')
    adversary_loss_weight : float, optional
        Weight for adversarial loss (default: 1.0)
    n_epochs : int, optional
        Number of training epochs (default: 50)
    verbose : bool, optional
        Whether to print training progress
        
    Returns
    -------
    AdversarialDebiasing
        Fitted adversarial debiasing model
    """
    model = AdversarialDebiasing(
        backend=backend,
        adversary_loss_weight=adversary_loss_weight,
        n_epochs=n_epochs,
        verbose=verbose
    )
    
    model.fit(X_train, y_train, sensitive_train)
    return model
