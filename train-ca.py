import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold, cross_validate, RandomizedSearchCV, train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, Lasso
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import lightgbm as lgb
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

# 创建结果保存目录
result_dir = "  "
external_validation_dir = os.path.join(result_dir, "external_validation")
os.makedirs(result_dir, exist_ok=True)
os.makedirs(external_validation_dir, exist_ok=True)

class ElsevierStyle:
    """Elsevier style plotting settings"""
    
    @staticmethod
    def set_style():
        """Set Elsevier style"""
        plt.rcParams.update({
            'font.family': 'Times New Roman',
            'font.size': 11,
            'axes.labelsize': 11,
            'axes.titlesize': 12,
            'axes.linewidth': 0.8,
            'axes.edgecolor': 'black',
            'axes.spines.top': True,
            'axes.spines.right': True,
            'axes.spines.bottom': True,
            'axes.spines.left': True,
            'grid.linewidth': 0.2,
            'grid.alpha': 0.7,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 9,
            'legend.frameon': True,
            'legend.framealpha': 0.8,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1,
            'savefig.format': 'svg'  # 仅保存为SVG格式
        })
    
    @staticmethod
    def get_colors():
        """Elsevier professional color scheme"""
        return [
            '#1F77B4', '#FF7F0E', '#2CA02C', '#D62728', '#9467BD',
            '#8C564B', '#E377C2', '#7F7F7F', '#BCBD22', '#17BECF',
            '#FF9898', '#98DF8A', '#FFBB78', '#C5B0D5', '#AEC7E8'
        ]
    
    @staticmethod
    def create_figure(figsize=(6, 5)):
        """Create Elsevier style figure"""
        ElsevierStyle.set_style()
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax

class InhibitionRatePredictor:
    """Inhibition Rate Prediction Model Class"""
    
    def __init__(self, result_dir):
        self.result_dir = result_dir
        self.external_validation_dir = os.path.join(result_dir, "external_validation")
        os.makedirs(self.external_validation_dir, exist_ok=True)
        self.models = {}
        self.colors = ElsevierStyle.get_colors()
        self.has_test_set = False
        self.best_model_name = None  # 存储最佳模型名称
        
    def load_and_split_data(self, file_path, test_size=0.2, random_state=42):
        """Load data and split into train/test sets by mixture_id"""
        print("Loading data...")
        self.data = pd.read_csv(file_path)
        print(f"Data shape: {self.data.shape}")
        
        # Process features and target variable
        feature_columns = ['time', 'CA', 'IA', 'Mp', 'Eta_D_epsiC', 'Eta_sh_p', 'Cl-090', 'TI2_L', 'concentration']
        X = self.data[feature_columns]
        y = self.data['inhibition_rate']
        groups = self.data['mixture_id']
        
        # Get unique mixture IDs for splitting
        unique_mixtures = self.data['mixture_id'].unique()
        print(f"Total unique mixtures: {len(unique_mixtures)}")
        
        # Split mixtures into train and test
        train_mixtures, test_mixtures = train_test_split(
            unique_mixtures, 
            test_size=test_size, 
            random_state=random_state
        )
        
        # Create train/test masks based on mixture IDs
        train_mask = self.data['mixture_id'].isin(train_mixtures)
        test_mask = self.data['mixture_id'].isin(test_mixtures)
        
        # Split the data
        self.X_train = X[train_mask]
        self.X_test = X[test_mask]
        self.y_train = y[train_mask]
        self.y_test = y[test_mask]
        self.groups_train = groups[train_mask]
        self.groups_test = groups[test_mask]
        
        # Store full dataset for reference
        self.X = X
        self.y = y
        self.groups = groups
        
        print(f"\nData split summary:")
        print(f"Training set: {len(self.X_train)} samples, {len(train_mixtures)} mixtures")
        print(f"Test set: {len(self.X_test)} samples, {len(test_mixtures)} mixtures")
        print(f"Train/Test ratio: {len(self.X_train)/len(X):.2f}/{len(self.X_test)/len(X):.2f}")
        
        self.has_test_set = True
        return self.X_train, self.X_test, self.y_train, self.y_test, self.groups_train, self.groups_test
    
    def create_models(self):
        """Create machine learning models with Pipeline to prevent data leakage"""
        self.models = {
            'Random Forest': Pipeline([
                ('scaler', StandardScaler()),
                ('model', RandomForestRegressor(
                    n_estimators=50,
                    max_depth=5,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    max_features=0.5,
                    bootstrap=True,
                    random_state=42,
                    n_jobs=-1
                ))
            ]),
            'Gradient Boosting': Pipeline([
                ('scaler', StandardScaler()),
                ('model', GradientBoostingRegressor(
                    n_estimators=80,
                    max_depth=4,
                    learning_rate=0.03,
                    subsample=0.6,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    random_state=42
                ))
            ]),
            'LightGBM': Pipeline([
                ('scaler', StandardScaler()),
                ('model', lgb.LGBMRegressor(
                    n_estimators=80,
                    max_depth=5,
                    learning_rate=0.03,
                    subsample=0.6,
                    colsample_bytree=0.6,
                    reg_alpha=0.2,
                    reg_lambda=0.2,
                    random_state=42,
                    n_jobs=-1
                ))
            ]),
            'Extra Trees': Pipeline([
                ('scaler', StandardScaler()),
                ('model', ExtraTreesRegressor(
                    n_estimators=80,
                    max_depth=8,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    max_features=0.6,
                    bootstrap=True,
                    random_state=42,
                    n_jobs=-1
                ))
            ]),
            # 新添加的模型
            'LASSO': Pipeline([
                ('scaler', StandardScaler()),
                ('model', Lasso(
                    alpha=0.1,
                    random_state=42,
                    max_iter=2000
                ))
            ]),
            'Elastic Net': Pipeline([
                ('scaler', StandardScaler()),
                ('model', ElasticNet(
                    alpha=0.1,
                    l1_ratio=0.5,
                    random_state=42,
                    max_iter=2000
                ))
            ]),
            'SVR': Pipeline([
                ('scaler', StandardScaler()),
                ('model', SVR(
                    kernel='rbf',
                    C=1.0,
                    epsilon=0.1,
                    gamma='scale'
                ))
            ]),
            'KNN': Pipeline([
                ('scaler', StandardScaler()),
                ('model', KNeighborsRegressor(
                    n_neighbors=5,
                    weights='uniform',
                    algorithm='auto'
                ))
            ])
        }
        return self.models
    
    def hyperparameter_tuning(self, model_name, pipeline, param_distributions, n_iter=15):
        """Hyperparameter tuning using only training data"""
        print(f"Performing hyperparameter tuning for {model_name}...")
        
        if not self.has_test_set:
            raise ValueError("Please split data first using load_and_split_data()")
        
        # Use grouped cross-validation for random search
        group_kfold = GroupKFold(n_splits=3)
        
        # Add 'model__' prefix to parameter names for pipeline
        param_distributions_prefixed = {}
        for param, values in param_distributions.items():
            param_distributions_prefixed[f'model__{param}'] = values
        
        random_search = RandomizedSearchCV(
            pipeline, 
            param_distributions_prefixed,
            n_iter=n_iter,
            cv=group_kfold,
            scoring='r2',
            n_jobs=-1,
            random_state=42
        )
        
        # Perform random search on training data only
        random_search.fit(self.X_train, self.y_train, groups=self.groups_train)
        
        print(f"{model_name} best parameters: {random_search.best_params_}")
        print(f"{model_name} best R²: {random_search.best_score_:.4f}")
        
        return random_search.best_estimator_
    
    def optimize_all_models(self):
        """Perform hyperparameter optimization for all models using training data"""
        print("\nStarting hyperparameter optimization...")
        
        if not self.has_test_set:
            raise ValueError("Please split data first using load_and_split_data()")
        
        # Define hyperparameter search spaces for each model (with pipeline prefix)
        param_spaces = {
            'Random Forest': {
                'n_estimators': [40, 60, 80],
                'max_depth': [6, 8, 10],
                'min_samples_split': [8, 10, 12],
                'min_samples_leaf': [4, 5, 6],
                'max_features': [0.5, 0.6, 0.7]
            },
            'Gradient Boosting': {
                'n_estimators': [60, 80, 100],
                'max_depth': [3, 4, 5],
                'learning_rate': [0.02, 0.03, 0.05],
                'subsample': [0.5, 0.6, 0.7],
                'min_samples_split': [8, 10, 12],
                'min_samples_leaf': [4, 5, 6]
            },
            'LightGBM': {
                'n_estimators': [60, 80, 100],
                'max_depth': [4, 5, 6],
                'learning_rate': [0.02, 0.03, 0.05],
                'subsample': [0.5, 0.6, 0.7],
                'colsample_bytree': [0.5, 0.6, 0.7],
                'reg_alpha': [0.1, 0.2, 0.3],
                'reg_lambda': [0.1, 0.2, 0.3]
            },
            'Extra Trees': {
                'n_estimators': [60, 80, 100],
                'max_depth': [6, 8, 10],
                'min_samples_split': [8, 10, 12],
                'min_samples_leaf': [4, 5, 6],
                'max_features': [0.5, 0.6, 0.7]
            },
            # 新添加模型的超参数搜索空间
            'LASSO': {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
                'max_iter': [1000, 2000, 3000],
                'selection': ['cyclic', 'random']
            },
            'Elastic Net': {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
                'max_iter': [1000, 2000, 3000],
                'selection': ['cyclic', 'random']
            },
            'SVR': {
                'C': [0.1, 1.0, 10.0, 100.0],
                'epsilon': [0.01, 0.1, 0.2, 0.5],
                'kernel': ['linear', 'rbf', 'poly'],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
            },
            'KNN': {
                'n_neighbors': [3, 5, 7, 9, 11, 13],
                'weights': ['uniform', 'distance'],
                'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute'],
                'leaf_size': [10, 20, 30, 40, 50]
            }
        }
        
        optimized_models = {}
        
        for model_name, pipeline in self.models.items():
            if model_name in param_spaces:
                optimized_model = self.hyperparameter_tuning(
                    model_name, pipeline, param_spaces[model_name], n_iter=12
                )
                optimized_models[model_name] = optimized_model
            else:
                optimized_models[model_name] = pipeline
        
        self.models = optimized_models
        return optimized_models
    
    def train_and_evaluate(self):
        """Train models on training data and evaluate on test data"""
        print("\nStarting model training and evaluation...")
        
        if not self.has_test_set:
            raise ValueError("Please split data first using load_and_split_data()")
        
        # Use GroupKFold for cross-validation on training data
        group_kfold = GroupKFold(n_splits=5)
        results = {}
        
        for model_name, pipeline in self.models.items():
            print(f"\nTraining {model_name}...")
            
            # Cross-validation on training data
            cv_results = cross_validate(
                pipeline, self.X_train, self.y_train, 
                groups=self.groups_train,
                cv=group_kfold,
                scoring=['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error'],
                return_train_score=True,
                return_estimator=True,
                n_jobs=-1
            )
            
            # Calculate cross-validation metrics
            cv_metrics = {
                'cv_r2_mean': cv_results['test_r2'].mean(),
                'cv_r2_std': cv_results['test_r2'].std(),
                'cv_rmse_mean': np.sqrt(-cv_results['test_neg_mean_squared_error']).mean(),
                'cv_rmse_std': np.sqrt(-cv_results['test_neg_mean_squared_error']).std(),
                'cv_mae_mean': (-cv_results['test_neg_mean_absolute_error']).mean(),
                'cv_mae_std': (-cv_results['test_neg_mean_absolute_error']).std(),
                'train_r2_mean': cv_results['train_r2'].mean(),
                'train_rmse_mean': np.sqrt(-cv_results['train_neg_mean_squared_error']).mean(),
                'overfitting_gap': cv_results['train_r2'].mean() - cv_results['test_r2'].mean()
            }
            
            # Train final model on full training data
            final_model = pipeline.fit(self.X_train, self.y_train)
            
            # Evaluate on training data (full training set)
            y_train_pred = final_model.predict(self.X_train)
            train_r2 = r2_score(self.y_train, y_train_pred)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
            train_mae = mean_absolute_error(self.y_train, y_train_pred)
            train_mse = mean_squared_error(self.y_train, y_train_pred)
            
            # Evaluate on test data
            y_test_pred = final_model.predict(self.X_test)
            test_r2 = r2_score(self.y_test, y_test_pred)
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
            test_mae = mean_absolute_error(self.y_test, y_test_pred)
            test_mse = mean_squared_error(self.y_test, y_test_pred)
            
            results[model_name] = {
                'model': final_model,
                'cv_metrics': cv_metrics,
                'train_metrics': {
                    'train_r2': train_r2,
                    'train_rmse': train_rmse,
                    'train_mae': train_mae,
                    'train_mse': train_mse
                },
                'test_metrics': {
                    'test_r2': test_r2,
                    'test_rmse': test_rmse,
                    'test_mae': test_mae,
                    'test_mse': test_mse
                },
                'cv_estimators': cv_results['estimator'],
                'y_train_pred': y_train_pred,
                'y_test_pred': y_test_pred
            }
            
            print(f"{model_name} CV R²: {cv_metrics['cv_r2_mean']:.4f} ± {cv_metrics['cv_r2_std']:.4f}")
            print(f"{model_name} Train R²: {train_r2:.4f}")
            print(f"{model_name} Test R²: {test_r2:.4f}")
            print(f"{model_name} Overfitting gap: {cv_metrics['overfitting_gap']:.4f}")
        
        self.results = results
        
        # 基于交叉验证结果选择最佳模型
        self.select_best_model_based_on_cv()
        
        return results
    
    def select_best_model_based_on_cv(self):
        """Select the best model based on cross-validation performance"""
        print("\nSelecting best model based on cross-validation performance...")
        
        best_model_name = None
        best_cv_r2 = -float('inf')
        
        for model_name, result in self.results.items():
            cv_r2 = result['cv_metrics']['cv_r2_mean']
            print(f"{model_name}: CV R² = {cv_r2:.4f}")
            
            if cv_r2 > best_cv_r2:
                best_cv_r2 = cv_r2
                best_model_name = model_name
        
        self.best_model_name = best_model_name
        print(f"Best model selected: {best_model_name} (CV R²: {best_cv_r2:.4f})")
        
        return best_model_name

    # 其余的方法保持不变...
    def save_plot(self, filename):
        """Save plot in SVG format only"""
        plt.savefig(f'{self.result_dir}/{filename}.svg', 
                   dpi=300, bbox_inches='tight', format='svg')
    
    def plot_model_comparison(self):
        """Plot model comparison including test set performance"""
        ElsevierStyle.set_style()
        
        # Prepare data
        model_names = list(self.results.keys())
        cv_r2_scores = [self.results[name]['cv_metrics']['cv_r2_mean'] for name in model_names]
        test_r2_scores = [self.results[name]['test_metrics']['test_r2'] for name in model_names]
        cv_rmse_scores = [self.results[name]['cv_metrics']['cv_rmse_mean'] for name in model_names]
        test_rmse_scores = [self.results[name]['test_metrics']['test_rmse'] for name in model_names]
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # R² comparison
        x = np.arange(len(model_names))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, cv_r2_scores, width, label='CV R²', 
                       color=self.colors[0], alpha=0.8)
        bars2 = ax1.bar(x + width/2, test_r2_scores, width, label='Test R²', 
                       color=self.colors[1], alpha=0.8)
        
        # Highlight best model
        if self.best_model_name:
            best_idx = model_names.index(self.best_model_name)
            bars1[best_idx].set_edgecolor('red')
            bars1[best_idx].set_linewidth(2)
            bars2[best_idx].set_edgecolor('red')
            bars2[best_idx].set_linewidth(2)
        
        ax1.set_ylabel('R² Score')
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_names, rotation=45)
        ax1.legend()
        ax1.set_ylim(0, 1.0)
        ax1.grid(True, alpha=0.3)
        
        # Add values on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # RMSE comparison
        bars3 = ax2.bar(x - width/2, cv_rmse_scores, width, label='CV RMSE', 
                       color=self.colors[0], alpha=0.8)
        bars4 = ax2.bar(x + width/2, test_rmse_scores, width, label='Test RMSE', 
                       color=self.colors[1], alpha=0.8)
        
        # Highlight best model
        if self.best_model_name:
            best_idx = model_names.index(self.best_model_name)
            bars3[best_idx].set_edgecolor('red')
            bars3[best_idx].set_linewidth(2)
            bars4[best_idx].set_edgecolor('red')
            bars4[best_idx].set_linewidth(2)
        
        ax2.set_ylabel('RMSE')
        ax2.set_xticks(x)
        ax2.set_xticklabels(model_names, rotation=45)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Add values on bars
        for bars in [bars3, bars4]:
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        self.save_plot('model_comparison_with_test')
        plt.show()
    
    def plot_prediction_vs_actual(self, model_name, dataset='test'):
        """Plot predicted vs actual values for training or test set"""
        model = self.results[model_name]['model']
        
        if dataset == 'train':
            X_plot = self.X_train
            y_plot = self.y_train
            concentrations = self.data.loc[self.X_train.index, 'concentration']
        else:
            X_plot = self.X_test
            y_plot = self.y_test
            concentrations = self.data.loc[self.X_test.index, 'concentration']
        
        y_pred = model.predict(X_plot)
        
        fig, ax = ElsevierStyle.create_figure((7, 6))
        
        # Create scatter plot colored by concentration
        scatter = ax.scatter(y_plot, y_pred, c=concentrations, alpha=0.7, 
                           s=30, cmap='viridis')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Concentration', rotation=270, labelpad=15)
        
        # Add perfect prediction line
        max_val = max(y_plot.max(), y_pred.max())
        min_val = min(y_plot.min(), y_pred.min())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, 
                linewidth=2, label='Perfect Prediction')
        
        # Calculate metrics
        r2 = r2_score(y_plot, y_pred)
        rmse = np.sqrt(mean_squared_error(y_plot, y_pred))
        mae = mean_absolute_error(y_plot, y_pred)
        mse = mean_squared_error(y_plot, y_pred)
        
        # Add metrics text
        textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}\nMSE = {mse:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', bbox=props)
        
        ax.set_xlabel('Actual Inhibition Rate', fontweight='bold')
        ax.set_ylabel('Predicted Inhibition Rate', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self.save_plot(f'{model_name}_prediction_vs_actual_{dataset}')
        plt.show()
        
        return r2, rmse, mae, mse
    
    def plot_feature_importance(self, model_name):
        """Plot feature importance (only for tree-based models)"""
        model = self.results[model_name]['model']
        
        # Extract the actual model from the pipeline
        actual_model = model.named_steps['model']
        
        if hasattr(actual_model, 'feature_importances_'):
            feature_importance = actual_model.feature_importances_
            feature_names = self.X_train.columns
            
            # Create feature importance DataFrame
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': feature_importance
            }).sort_values('importance', ascending=True)
            
            fig, ax = ElsevierStyle.create_figure((9, 6))
            
            # Plot horizontal bar chart
            bars = ax.barh(importance_df['feature'], importance_df['importance'], 
                          color=self.colors[0], alpha=0.8, height=0.7)
            
            ax.set_xlabel('Feature Importance', fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')
            
            # Add values on bars
            for bar in bars:
                width = bar.get_width()
                ax.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                       f'{width:.4f}', ha='left', va='center', fontsize=10)
            
            # Highlight concentration feature
            if 'concentration' in importance_df['feature'].values:
                concentration_idx = importance_df[importance_df['feature'] == 'concentration'].index[0]
                bars[concentration_idx].set_color('#D62728')  # Red highlight
            
            plt.tight_layout()
            self.save_plot(f'{model_name}_feature_importance')
            plt.show()
    
    def plot_residuals(self, model_name, dataset='test'):
        """Plot residual analysis for training or test set"""
        model = self.results[model_name]['model']
        
        if dataset == 'train':
            X_plot = self.X_train
            y_plot = self.y_train
            concentrations = self.data.loc[self.X_train.index, 'concentration']
        else:
            X_plot = self.X_test
            y_plot = self.y_test
            concentrations = self.data.loc[self.X_test.index, 'concentration']
        
        y_pred = model.predict(X_plot)
        residuals = y_plot - y_pred
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        ElsevierStyle.set_style()
        
        # Residuals vs predicted values
        scatter = ax1.scatter(y_pred, residuals, c=concentrations, 
                            alpha=0.6, s=20, cmap='coolwarm')
        ax1.axhline(y=0, color='red', linestyle='--', alpha=0.8, linewidth=2)
        ax1.set_xlabel('Predicted Values', fontweight='bold')
        ax1.set_ylabel('Residuals', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax1)
        cbar.set_label('Concentration', rotation=270, labelpad=15)
        
        # Residual distribution
        n, bins, patches = ax2.hist(residuals, bins=30, alpha=0.7, 
                                  color=self.colors[1], edgecolor='black')
        ax2.set_xlabel('Residuals', fontweight='bold')
        ax2.set_ylabel('Frequency', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Add normal distribution curve
        from scipy.stats import norm
        mu, std = norm.fit(residuals)
        x = np.linspace(residuals.min(), residuals.max(), 100)
        p = norm.pdf(x, mu, std)
        ax2.plot(x, p * len(residuals) * (bins[1] - bins[0]), 'r-', linewidth=2, 
                label=f'Normal Distribution\nμ={mu:.3f}\nσ={std:.3f}')
        ax2.legend()
        
        plt.tight_layout()
        self.save_plot(f'{model_name}_residuals_{dataset}')
        plt.show()

    def plot_time_concentration_analysis(self):
        """Plot analysis of time and concentration effects on inhibition rate"""
        ElsevierStyle.set_style()
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Inhibition rate distribution by time points
        time_data = [self.data[self.data['time'] == t]['inhibition_rate'] for t in sorted(self.data['time'].unique())]
        box1 = ax1.boxplot(time_data, labels=sorted(self.data['time'].unique()))
        ax1.set_xlabel('Time (hours)', fontweight='bold')
        ax1.set_ylabel('Inhibition Rate', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # 2. Concentration vs inhibition rate relationship
        scatter = ax2.scatter(self.data['concentration'], self.data['inhibition_rate'], 
                            c=self.data['time'], alpha=0.6, s=20, cmap='viridis')
        ax2.set_xlabel('Concentration', fontweight='bold')
        ax2.set_ylabel('Inhibition Rate', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        cbar2 = plt.colorbar(scatter, ax=ax2)
        cbar2.set_label('Time', rotation=270, labelpad=15)
        
        # 3. Inhibition rate statistics by mixture
        mixture_stats = self.data.groupby('mixture_id')['inhibition_rate'].agg(['mean', 'std']).head(20)
        ax3.bar(range(len(mixture_stats)), mixture_stats['mean'], 
               yerr=mixture_stats['std'], capsize=3, alpha=0.7, color=self.colors[2])
        ax3.set_xlabel('Mixture ID', fontweight='bold')
        ax3.set_ylabel('Mean Inhibition Rate', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # 4. Feature correlation with inhibition rate
        corr_matrix = self.X.corrwith(self.y).sort_values(ascending=False)
        bars = ax4.barh(range(len(corr_matrix)), corr_matrix.values, color=self.colors[3])
        ax4.set_yticks(range(len(corr_matrix)))
        ax4.set_yticklabels(corr_matrix.index)
        ax4.set_xlabel('Correlation with Inhibition Rate', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # Add values on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax4.text(width + 0.01 if width > 0 else width - 0.05, 
                    bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left' if width > 0 else 'right', 
                    va='center', fontsize=9)
        
        plt.tight_layout()
        self.save_plot('time_concentration_analysis')
        plt.show()

    def evaluate_by_concentration_levels(self, model_name):
        """Evaluate model performance by concentration levels (quartiles) on test set"""
        print(f"\nEvaluating {model_name} by concentration levels...")
        
        model = self.results[model_name]['model']
        
        # Get test set predictions
        y_test_pred = model.predict(self.X_test)
        
        # Get concentration values from test set
        concentrations = self.X_test['concentration']
        
        # Calculate concentration quartiles
        q1 = concentrations.quantile(0.25)
        q2 = concentrations.quantile(0.50)
        q3 = concentrations.quantile(0.75)
        
        print(f"Concentration quartiles: Q1={q1:.4f}, Q2={q2:.4f}, Q3={q3:.4f}")
        
        # Define concentration levels
        concentration_levels = {
            'Extremely Low (0-25%)': concentrations <= q1,
            'Low (25-50%)': (concentrations > q1) & (concentrations <= q2),
            'High (50-75%)': (concentrations > q2) & (concentrations <= q3),
            'Extremely High (75-100%)': concentrations > q3
        }
        
        results_by_level = {}
        
        for level_name, mask in concentration_levels.items():
            if mask.sum() > 0:  # Ensure there are samples in this level
                y_true_level = self.y_test[mask]
                y_pred_level = y_test_pred[mask]
                
                r2 = r2_score(y_true_level, y_pred_level)
                rmse = np.sqrt(mean_squared_error(y_true_level, y_pred_level))
                mae = mean_absolute_error(y_true_level, y_pred_level)
                mse = mean_squared_error(y_true_level, y_pred_level)
                
                results_by_level[level_name] = {
                    'r2': r2,
                    'rmse': rmse,
                    'mae': mae,
                    'mse': mse,
                    'n_samples': mask.sum()
                }
                
                print(f"{level_name}: R²={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}, Samples={mask.sum()}")
        
        return results_by_level

    def evaluate_by_time_points(self, model_name):
        """Evaluate model performance by time points on test set"""
        print(f"\nEvaluating {model_name} by time points...")
        
        model = self.results[model_name]['model']
        
        # Get test set predictions
        y_test_pred = model.predict(self.X_test)
        
        # Get time values from test set
        times = self.X_test['time']
        
        # Define time points to evaluate (common experimental time points)
        time_points = [24, 48, 72, 96]
        
        results_by_time = {}
        
        for time_point in time_points:
            mask = times == time_point
            
            if mask.sum() > 0:  # Ensure there are samples at this time point
                y_true_time = self.y_test[mask]
                y_pred_time = y_test_pred[mask]
                
                r2 = r2_score(y_true_time, y_pred_time)
                rmse = np.sqrt(mean_squared_error(y_true_time, y_pred_time))
                mae = mean_absolute_error(y_true_time, y_pred_time)
                mse = mean_squared_error(y_true_time, y_pred_time)
                
                results_by_time[f'{time_point}h'] = {
                    'r2': r2,
                    'rmse': rmse,
                    'mae': mae,
                    'mse': mse,
                    'n_samples': mask.sum()
                }
                
                print(f"Time {time_point}h: R²={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}, Samples={mask.sum()}")
        
        return results_by_time

    def evaluate_by_concentration_and_time(self, model_name):
        """Evaluate model performance by concentration levels and time points on test set"""
        print(f"\nEvaluating {model_name} by concentration levels and time points...")
        
        model = self.results[model_name]['model']
        
        # Get test set predictions
        y_test_pred = model.predict(self.X_test)
        
        # Get concentration and time values from test set
        concentrations = self.X_test['concentration']
        times = self.X_test['time']
        
        # Calculate concentration quartiles
        q1 = concentrations.quantile(0.25)
        q2 = concentrations.quantile(0.50)
        q3 = concentrations.quantile(0.75)
        
        # Define concentration levels
        concentration_levels = {
            'Extremely Low (0-25%)': concentrations <= q1,
            'Low (25-50%)': (concentrations > q1) & (concentrations <= q2),
            'High (50-75%)': (concentrations > q2) & (concentrations <= q3),
            'Extremely High (75-100%)': concentrations > q3
        }
        
        # Define time points
        time_points = [24, 48, 72, 96]
        
        results_by_conc_time = {}
        
        for level_name, conc_mask in concentration_levels.items():
            results_by_conc_time[level_name] = {}
            
            for time_point in time_points:
                # Combine concentration and time masks
                time_mask = times == time_point
                combined_mask = conc_mask & time_mask
                
                if combined_mask.sum() > 0:  # Ensure there are samples in this combination
                    y_true_combined = self.y_test[combined_mask]
                    y_pred_combined = y_test_pred[combined_mask]
                    
                    r2 = r2_score(y_true_combined, y_pred_combined)
                    rmse = np.sqrt(mean_squared_error(y_true_combined, y_pred_combined))
                    mae = mean_absolute_error(y_true_combined, y_pred_combined)
                    mse = mean_squared_error(y_true_combined, y_pred_combined)
                    
                    results_by_conc_time[level_name][f'{time_point}h'] = {
                        'r2': r2,
                        'rmse': rmse,
                        'mae': mae,
                        'mse': mse,
                        'n_samples': combined_mask.sum()
                    }
                    
                    print(f"{level_name}, {time_point}h: R²={r2:.4f}, RMSE={rmse:.4f}, MAE={mae:.4f}, Samples={combined_mask.sum()}")
                else:
                    results_by_conc_time[level_name][f'{time_point}h'] = {
                        'r2': np.nan,
                        'rmse': np.nan,
                        'mae': np.nan,
                        'mse': np.nan,
                        'n_samples': 0
                    }
                    print(f"{level_name}, {time_point}h: No samples available")
        
        return results_by_conc_time

    def plot_concentration_time_performance(self, model_name):
        """Plot model performance by concentration levels and time points"""
        ElsevierStyle.set_style()
        
        # Get detailed evaluation results
        conc_time_results = self.evaluate_by_concentration_and_time(model_name)
        
        # Prepare data for plotting
        conc_levels = list(conc_time_results.keys())
        time_points = ['24h', '48h', '72h', '96h']
        
        # Create R² and RMSE arrays
        r2_matrix = np.zeros((len(conc_levels), len(time_points)))
        rmse_matrix = np.zeros((len(conc_levels), len(time_points)))
        sample_matrix = np.zeros((len(conc_levels), len(time_points)))
        
        for i, conc_level in enumerate(conc_levels):
            for j, time_point in enumerate(time_points):
                if time_point in conc_time_results[conc_level]:
                    r2_matrix[i, j] = conc_time_results[conc_level][time_point]['r2']
                    rmse_matrix[i, j] = conc_time_results[conc_level][time_point]['rmse']
                    sample_matrix[i, j] = conc_time_results[conc_level][time_point]['n_samples']
                else:
                    r2_matrix[i, j] = np.nan
                    rmse_matrix[i, j] = np.nan
                    sample_matrix[i, j] = 0
        
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. R² heatmap
        im1 = ax1.imshow(r2_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
        ax1.set_xticks(range(len(time_points)))
        ax1.set_xticklabels(time_points)
        ax1.set_yticks(range(len(conc_levels)))
        ax1.set_yticklabels(conc_levels)
        ax1.set_title('R² by Concentration and Time', fontweight='bold')
        
        # Add values on heatmap
        for i in range(len(conc_levels)):
            for j in range(len(time_points)):
                if not np.isnan(r2_matrix[i, j]):
                    text = ax1.text(j, i, f'{r2_matrix[i, j]:.3f}',
                                   ha="center", va="center", color="black", fontweight='bold')
        
        # Add colorbar
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label('R² Score', rotation=270, labelpad=15)
        
        # 2. RMSE heatmap
        im2 = ax2.imshow(rmse_matrix, cmap='YlOrRd', aspect='auto')
        ax2.set_xticks(range(len(time_points)))
        ax2.set_xticklabels(time_points)
        ax2.set_yticks(range(len(conc_levels)))
        ax2.set_yticklabels(conc_levels)
        ax2.set_title('RMSE by Concentration and Time', fontweight='bold')
        
        # Add values on heatmap
        for i in range(len(conc_levels)):
            for j in range(len(time_points)):
                if not np.isnan(rmse_matrix[i, j]):
                    text = ax2.text(j, i, f'{rmse_matrix[i, j]:.3f}',
                                   ha="center", va="center", color="black", fontweight='bold')
        
        # Add colorbar
        cbar2 = plt.colorbar(im2, ax=ax2)
        cbar2.set_label('RMSE', rotation=270, labelpad=15)
        
        # 3. Sample count heatmap
        im3 = ax3.imshow(sample_matrix, cmap='Blues', aspect='auto')
        ax3.set_xticks(range(len(time_points)))
        ax3.set_xticklabels(time_points)
        ax3.set_yticks(range(len(conc_levels)))
        ax3.set_yticklabels(conc_levels)
        ax3.set_title('Sample Count by Concentration and Time', fontweight='bold')
        
        # Add values on heatmap
        for i in range(len(conc_levels)):
            for j in range(len(time_points)):
                if sample_matrix[i, j] > 0:
                    text = ax3.text(j, i, f'{int(sample_matrix[i, j])}',
                                   ha="center", va="center", color="black", fontweight='bold')
        
        # Add colorbar
        cbar3 = plt.colorbar(im3, ax=ax3)
        cbar3.set_label('Sample Count', rotation=270, labelpad=15)
        
        # 4. Bar chart for R² by concentration and time
        x = np.arange(len(time_points))
        width = 0.2
        
        for i, conc_level in enumerate(conc_levels):
            r2_values = [conc_time_results[conc_level][tp]['r2'] for tp in time_points]
            ax4.bar(x + i*width, r2_values, width, label=conc_level, 
                   color=self.colors[i], alpha=0.8)
        
        ax4.set_xlabel('Time Points', fontweight='bold')
        ax4.set_ylabel('R² Score', fontweight='bold')
        ax4.set_xticks(x + width*1.5)
        ax4.set_xticklabels(time_points)
        ax4.legend()
        ax4.set_ylim(0, 1.0)
        ax4.set_title('R² by Concentration Level and Time Point', fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        self.save_plot(f'{model_name}_concentration_time_performance')
        plt.show()
        
        return conc_time_results

    def export_concentration_time_results(self, model_name):
        """Export concentration and time evaluation results to CSV"""
        conc_time_results = self.evaluate_by_concentration_and_time(model_name)
        
        # Prepare data for CSV
        data_rows = []
        
        for conc_level, time_data in conc_time_results.items():
            for time_point, metrics in time_data.items():
                data_rows.append({
                    'Concentration_Level': conc_level,
                    'Time_Point': time_point,
                    'R2': metrics['r2'],
                    'RMSE': metrics['rmse'],
                    'MAE': metrics['mae'],
                    'MSE': metrics['mse'],
                    'Sample_Count': metrics['n_samples']
                })
        
        # Create DataFrame and save to CSV
        results_df = pd.DataFrame(data_rows)
        csv_path = f'{self.result_dir}/{model_name}_concentration_time_results.csv'
        results_df.to_csv(csv_path, index=False)
        
        print(f"Concentration and time results saved to: {csv_path}")
        
        return results_df

    def plot_detailed_evaluation(self, model_name):
        """Create detailed evaluation plots for concentration levels and time points"""
        ElsevierStyle.set_style()
        
        # Get detailed evaluation results
        conc_results = self.evaluate_by_concentration_levels(model_name)
        time_results = self.evaluate_by_time_points(model_name)
        
        # Create figure with subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. R² by concentration level
        conc_levels = list(conc_results.keys())
        r2_conc = [conc_results[level]['r2'] for level in conc_levels]
        
        bars1 = ax1.bar(conc_levels, r2_conc, color=self.colors[0], alpha=0.8)
        ax1.set_ylabel('R² Score', fontweight='bold')
        ax1.set_title('R² by Concentration Level', fontweight='bold')
        ax1.set_ylim(0, 1.0)
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Add values on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 2. RMSE by concentration level
        rmse_conc = [conc_results[level]['rmse'] for level in conc_levels]
        
        bars2 = ax2.bar(conc_levels, rmse_conc, color=self.colors[1], alpha=0.8)
        ax2.set_ylabel('RMSE', fontweight='bold')
        ax2.set_title('RMSE by Concentration Level', fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add values on bars
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 3. R² by time point
        time_points = list(time_results.keys())
        r2_time = [time_results[time]['r2'] for time in time_points]
        
        bars3 = ax3.bar(time_points, r2_time, color=self.colors[2], alpha=0.8)
        ax3.set_ylabel('R² Score', fontweight='bold')
        ax3.set_title('R² by Time Point', fontweight='bold')
        ax3.set_ylim(0, 1.0)
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Add values on bars
        for bar in bars3:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # 4. RMSE by time point
        rmse_time = [time_results[time]['rmse'] for time in time_points]
        
        bars4 = ax4.bar(time_points, rmse_time, color=self.colors[3], alpha=0.8)
        ax4.set_ylabel('RMSE', fontweight='bold')
        ax4.set_title('RMSE by Time Point', fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add values on bars
        for bar in bars4:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        self.save_plot(f'{model_name}_detailed_evaluation')
        plt.show()
        
        return conc_results, time_results

    def save_best_model_for_external_validation(self):
        """Save the best model and related files for external validation"""
        print("\nSaving best model for external validation...")
        
        if not self.best_model_name:
            raise ValueError("No best model selected. Please run training first.")
        
        best_result = self.results[self.best_model_name]
        best_model = best_result['model']
        
        # Extract scaler and model from pipeline
        scaler = best_model.named_steps['scaler']
        model = best_model.named_steps['model']
        
        # Save model and scaler
        joblib.dump(model, os.path.join(self.external_validation_dir, "best_model.pkl"))
        joblib.dump(scaler, os.path.join(self.external_validation_dir, "scaler.pkl"))
        
        # Save feature names
        with open(os.path.join(self.external_validation_dir, "feature_names.txt"), 'w') as f:
            for feature in self.X_train.columns:
                f.write(f"{feature}\n")
        
        print(f"Best model saved: {self.best_model_name}")
        print(f"Model files saved to: {self.external_validation_dir}")
        
        return self.best_model_name, best_result

    def generate_detailed_evaluation_report(self):
        """Generate detailed evaluation report with concentration and time analysis"""
        report_path = f'{self.result_dir}/detailed_evaluation_report.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Detailed Model Evaluation Report\n")
            f.write("=" * 80 + "\n\n")
            
            # Use best model based on cross-validation
            if not self.best_model_name:
                f.write("No best model selected. Please run training first.\n")
                return None, None, None
            
            f.write(f"Best Model: {self.best_model_name}\n")
            f.write(f"Overall Test R²: {self.results[self.best_model_name]['test_metrics']['test_r2']:.4f}\n")
            f.write(f"Overall Test RMSE: {self.results[self.best_model_name]['test_metrics']['test_rmse']:.4f}\n")
            f.write(f"Overall Test MAE: {self.results[self.best_model_name]['test_metrics']['test_mae']:.4f}\n\n")
            
            # Concentration level analysis
            f.write("Performance by Concentration Levels:\n")
            f.write("-" * 100 + "\n")
            f.write(f"{'Concentration Level':<25} {'R²':<10} {'RMSE':<10} {'MAE':<10} {'MSE':<10} {'Samples':<10}\n")
            f.write("-" * 100 + "\n")
            
            conc_results = self.evaluate_by_concentration_levels(self.best_model_name)
            for level, metrics in conc_results.items():
                f.write(f"{level:<25} {metrics['r2']:.4f}    {metrics['rmse']:.4f}    {metrics['mae']:.4f}    "
                       f"{metrics['mse']:.4f}    {metrics['n_samples']:<10}\n")
            
            f.write("\n")
            
            # Time point analysis
            f.write("Performance by Time Points:\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'Time Point':<15} {'R²':<10} {'RMSE':<10} {'MAE':<10} {'MSE':<10} {'Samples':<10}\n")
            f.write("-" * 80 + "\n")
            
            time_results = self.evaluate_by_time_points(self.best_model_name)
            for time_point, metrics in time_results.items():
                f.write(f"{time_point:<15} {metrics['r2']:.4f}    {metrics['rmse']:.4f}    {metrics['mae']:.4f}    "
                       f"{metrics['mse']:.4f}    {metrics['n_samples']:<10}\n")
            
            f.write("\n")
            
            # Concentration and time combined analysis
            f.write("Performance by Concentration Levels and Time Points:\n")
            f.write("-" * 120 + "\n")
            f.write(f"{'Concentration Level':<25} {'Time Point':<15} {'R²':<10} {'RMSE':<10} {'MAE':<10} {'MSE':<10} {'Samples':<10}\n")
            f.write("-" * 120 + "\n")
            
            conc_time_results = self.evaluate_by_concentration_and_time(self.best_model_name)
            for conc_level, time_data in conc_time_results.items():
                for time_point, metrics in time_data.items():
                    f.write(f"{conc_level:<25} {time_point:<15} {metrics['r2']:.4f}    {metrics['rmse']:.4f}    "
                           f"{metrics['mae']:.4f}    {metrics['mse']:.4f}    {metrics['n_samples']:<10}\n")
            
            f.write("\n")
            
            # Performance assessment by concentration
            f.write("Performance Assessment by Concentration:\n")
            f.write("-" * 60 + "\n")
            for level, metrics in conc_results.items():
                r2 = metrics['r2']
                if r2 > 0.8:
                    assessment = "EXCELLENT"
                elif r2 > 0.7:
                    assessment = "GOOD"
                elif r2 > 0.6:
                    assessment = "ACCEPTABLE"
                elif r2 > 0.5:
                    assessment = "MODERATE"
                else:
                    assessment = "POOR"
                
                f.write(f"{level}: {assessment} (R² = {r2:.4f})\n")
            
            f.write("\n")
            
            # Performance assessment by time
            f.write("Performance Assessment by Time:\n")
            f.write("-" * 50 + "\n")
            for time_point, metrics in time_results.items():
                r2 = metrics['r2']
                if r2 > 0.8:
                    assessment = "EXCELLENT"
                elif r2 > 0.7:
                    assessment = "GOOD"
                elif r2 > 0.6:
                    assessment = "ACCEPTABLE"
                elif r2 > 0.5:
                    assessment = "MODERATE"
                else:
                    assessment = "POOR"
                
                f.write(f"{time_point}: {assessment} (R² = {r2:.4f})\n")
            
            f.write("\n")
            
            # Model strengths and weaknesses
            f.write("Model Performance Analysis:\n")
            f.write("-" * 40 + "\n")
            
            # Find best performing concentration level
            best_conc = max(conc_results.items(), key=lambda x: x[1]['r2'])
            worst_conc = min(conc_results.items(), key=lambda x: x[1]['r2'])
            
            # Find best performing time point
            best_time = max(time_results.items(), key=lambda x: x[1]['r2'])
            worst_time = min(time_results.items(), key=lambda x: x[1]['r2'])
            
            f.write(f"Strongest Performance: {best_conc[0]} (R² = {best_conc[1]['r2']:.4f})\n")
            f.write(f"Weakest Performance: {worst_conc[0]} (R² = {worst_conc[1]['r2']:.4f})\n")
            f.write(f"Best Time Point: {best_time[0]} (R² = {best_time[1]['r2']:.4f})\n")
            f.write(f"Worst Time Point: {worst_time[0]} (R² = {worst_time[1]['r2']:.4f})\n")
            
            f.write("\nRecommendations:\n")
            if worst_conc[1]['r2'] < 0.6:
                f.write(f"- Model shows poor performance in {worst_conc[0]} concentration range\n")
                f.write("- Consider collecting more data in this concentration range\n")
                f.write("- Investigate if different features are needed for this range\n")
            
            if worst_time[1]['r2'] < 0.6:
                f.write(f"- Model shows poor performance at {worst_time[0]}\n")
                f.write("- Consider time-specific modeling approaches\n")
                f.write("- Verify data quality at this time point\n")
        
        print(f"Detailed evaluation report saved to: {report_path}")
        
        return self.best_model_name, conc_results, time_results

    def generate_report(self):
        """Generate detailed model evaluation report with test set performance"""
        report_path = f'{self.result_dir}/model_evaluation_report_with_test.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Inhibition Rate Prediction Model Evaluation Report\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("Dataset Information:\n")
            f.write(f"- Total samples: {len(self.data)}\n")
            f.write(f"- Training samples: {len(self.X_train)}\n")
            f.write(f"- Test samples: {len(self.X_test)}\n")
            f.write(f"- Number of mixtures: {self.data['mixture_id'].nunique()}\n")
            f.write(f"- Training mixtures: {self.groups_train.nunique()}\n")
            f.write(f"- Test mixtures: {self.groups_test.nunique()}\n")
            f.write(f"- Number of features: {self.X_train.shape[1]}\n\n")
            
            f.write("Model Performance Comparison:\n")
            f.write("-" * 150 + "\n")
            f.write(f"{'Model':<20} {'CV R²':<12} {'Train R²':<12} {'Test R²':<12} {'Train RMSE':<12} {'Test RMSE':<12} {'Train MAE':<12} {'Test MAE':<12} {'Overfitting':<15}\n")
            f.write("-" * 150 + "\n")
            
            for model_name, result in self.results.items():
                cv_metrics = result['cv_metrics']
                train_metrics = result['train_metrics']
                test_metrics = result['test_metrics']
                f.write(f"{model_name:<20} {cv_metrics['cv_r2_mean']:.4f}±{cv_metrics['cv_r2_std']:.4f}  "
                       f"{train_metrics['train_r2']:.4f}  "
                       f"{test_metrics['test_r2']:.4f}  "
                       f"{train_metrics['train_rmse']:.4f}  "
                       f"{test_metrics['test_rmse']:.4f}  "
                       f"{train_metrics['train_mae']:.4f}  "
                       f"{test_metrics['test_mae']:.4f}  "
                       f"{cv_metrics['overfitting_gap']:.4f}\n")
            
            # Use best model based on cross-validation
            if not self.best_model_name:
                f.write("\nNo best model selected.\n")
                return None, None
            
            best_model = self.results[self.best_model_name]
            
            f.write("\n" + "=" * 60 + "\n")
            f.write("BEST MODEL IDENTIFICATION\n")
            f.write("=" * 60 + "\n")
            f.write(f"Selected Model: {self.best_model_name} (Based on Cross-Validation Performance)\n\n")
            
            f.write("Performance Summary:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Training R²: {best_model['train_metrics']['train_r2']:.4f}\n")
            f.write(f"Training RMSE: {best_model['train_metrics']['train_rmse']:.4f}\n")
            f.write(f"Training MAE: {best_model['train_metrics']['train_mae']:.4f}\n")
            f.write(f"Test R²: {best_model['test_metrics']['test_r2']:.4f}\n")
            f.write(f"Test RMSE: {best_model['test_metrics']['test_rmse']:.4f}\n")
            f.write(f"Test MAE: {best_model['test_metrics']['test_mae']:.4f}\n")
            f.write(f"Cross-validation R²: {best_model['cv_metrics']['cv_r2_mean']:.4f} ± {best_model['cv_metrics']['cv_r2_std']:.4f}\n")
            f.write(f"Overfitting gap: {best_model['cv_metrics']['overfitting_gap']:.4f}\n\n")
            
            f.write("Model Generalization Assessment:\n")
            test_r2 = best_model['test_metrics']['test_r2']
            if test_r2 > 0.8:
                assessment = "EXCELLENT"
            elif test_r2 > 0.7:
                assessment = "GOOD"
            elif test_r2 > 0.6:
                assessment = "ACCEPTABLE"
            elif test_r2 > 0.5:
                assessment = "MODERATE"
            else:
                assessment = "POOR"
            
            f.write(f"Overall Assessment: {assessment}\n")
            f.write(f"Explanation: The model shows {assessment.lower()} generalization ability on unseen data.\n\n")
            
            f.write("External Validation Ready:\n")
            f.write(f"- Best model saved to: {self.external_validation_dir}\n")
            f.write("- Files available for external validation:\n")
            f.write("  * best_model.pkl (trained model)\n")
            f.write("  * scaler.pkl (fitted scaler)\n")
            f.write("  * feature_names.txt (feature names)\n\n")
            
            f.write("Data Split and Validation Strategy:\n")
            f.write("- Data split by mixture_id to prevent data leakage\n")
            f.write("- 80% of mixtures for training, 20% for testing\n")
            f.write("- GroupKFold cross-validation on training set only\n")
            f.write("- Final evaluation on completely unseen test mixtures\n")
            f.write("- All preprocessing performed within cross-validation folds\n")
        
        print(f"Detailed report saved to: {report_path}")
        
        return self.best_model_name, best_model

    def export_all_data_to_csv(self):
        """Export all training and test data with predictions to CSV files"""
        print("\nExporting all data to CSV files...")
        
        # Export model performance metrics
        metrics_data = []
        for model_name, result in self.results.items():
            metrics_data.append({
                'Model': model_name,
                'CV_R2_Mean': result['cv_metrics']['cv_r2_mean'],
                'CV_R2_Std': result['cv_metrics']['cv_r2_std'],
                'CV_RMSE_Mean': result['cv_metrics']['cv_rmse_mean'],
                'CV_RMSE_Std': result['cv_metrics']['cv_rmse_std'],
                'CV_MAE_Mean': result['cv_metrics']['cv_mae_mean'],
                'CV_MAE_Std': result['cv_metrics']['cv_mae_std'],
                'Train_R2': result['train_metrics']['train_r2'],
                'Train_RMSE': result['train_metrics']['train_rmse'],
                'Train_MAE': result['train_metrics']['train_mae'],
                'Test_R2': result['test_metrics']['test_r2'],
                'Test_RMSE': result['test_metrics']['test_rmse'],
                'Test_MAE': result['test_metrics']['test_mae'],
                'Overfitting_Gap': result['cv_metrics']['overfitting_gap']
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        metrics_df.to_csv(f'{self.result_dir}/model_performance_metrics.csv', index=False)
        print(f"Model performance metrics saved to: {self.result_dir}/model_performance_metrics.csv")
        
        # Export predictions for each model
        for model_name, result in self.results.items():
            # Training set predictions
            train_predictions = pd.DataFrame({
                'mixture_id': self.groups_train.values,
                'actual_inhibition_rate': self.y_train.values,
                'predicted_inhibition_rate': result['y_train_pred'],
                'residual': self.y_train.values - result['y_train_pred'],
                'dataset': 'train'
            })
            
            # Test set predictions
            test_predictions = pd.DataFrame({
                'mixture_id': self.groups_test.values,
                'actual_inhibition_rate': self.y_test.values,
                'predicted_inhibition_rate': result['y_test_pred'],
                'residual': self.y_test.values - result['y_test_pred'],
                'dataset': 'test'
            })
            
            # Combine and save
            all_predictions = pd.concat([train_predictions, test_predictions], ignore_index=True)
            
            # Add original features
            feature_data = pd.concat([self.X_train, self.X_test])
            all_predictions = pd.concat([all_predictions, feature_data.reset_index(drop=True)], axis=1)
            
            # Save model-specific predictions
            all_predictions.to_csv(f'{self.result_dir}/{model_name}_predictions.csv', index=False)
            print(f"{model_name} predictions saved to: {self.result_dir}/{model_name}_predictions.csv")
        
        # Export combined predictions for best model
        if self.best_model_name:
            best_result = self.results[self.best_model_name]
            
            best_train_predictions = pd.DataFrame({
                'mixture_id': self.groups_train.values,
                'actual_inhibition_rate': self.y_train.values,
                'predicted_inhibition_rate': best_result['y_train_pred'],
                'residual': self.y_train.values - best_result['y_train_pred'],
                'dataset': 'train',
                'model': self.best_model_name
            })
            
            best_test_predictions = pd.DataFrame({
                'mixture_id': self.groups_test.values,
                'actual_inhibition_rate': self.y_test.values,
                'predicted_inhibition_rate': best_result['y_test_pred'],
                'residual': self.y_test.values - best_result['y_test_pred'],
                'dataset': 'test',
                'model': self.best_model_name
            })
            
            best_all_predictions = pd.concat([best_train_predictions, best_test_predictions], ignore_index=True)
            feature_data = pd.concat([self.X_train, self.X_test])
            best_all_predictions = pd.concat([best_all_predictions, feature_data.reset_index(drop=True)], axis=1)
            
            best_all_predictions.to_csv(f'{self.result_dir}/best_model_predictions.csv', index=False)
            print(f"Best model ({self.best_model_name}) predictions saved to: {self.result_dir}/best_model_predictions.csv")
        
        # Export feature importance for tree-based models
        importance_data = []
        for model_name, result in self.results.items():
            model = result['model']
            actual_model = model.named_steps['model']
            
            if hasattr(actual_model, 'feature_importances_'):
                feature_importance = actual_model.feature_importances_
                for feature, importance in zip(self.X_train.columns, feature_importance):
                    importance_data.append({
                        'Model': model_name,
                        'Feature': feature,
                        'Importance': importance
                    })
        
        if importance_data:
            importance_df = pd.DataFrame(importance_data)
            importance_df.to_csv(f'{self.result_dir}/feature_importance.csv', index=False)
            print(f"Feature importance saved to: {self.result_dir}/feature_importance.csv")
        
        print("All data export completed!")

def main():
    """Main function"""
    # Initialize predictor
    predictor = InhibitionRatePredictor(result_dir)
    
    # Load and split data
    file_path = " "
    X_train, X_test, y_train, y_test, groups_train, groups_test = predictor.load_and_split_data(file_path)
    
    # Create models with pipelines
    predictor.create_models()
    
    # Hyperparameter optimization (on training data only)
    print("\nPerforming hyperparameter optimization...")
    predictor.optimize_all_models()
    
    # Train and evaluate models (train on training data, test on test data)
    results = predictor.train_and_evaluate()
    
    # Plot data exploration
    print("\nGenerating data exploration plots...")
    predictor.plot_time_concentration_analysis()
    
    # Plot model comparison including test set performance
    print("\nGenerating model comparison plots...")
    predictor.plot_model_comparison()
    
    # Generate detailed plots for each model (only best model gets test set plots)
    for model_name in predictor.models.keys():
        print(f"\nGenerating plots for {model_name}...")
        
        # Training set plots for all models
        print("  Training set evaluation...")
        r2_train, rmse_train, mae_train, mse_train = predictor.plot_prediction_vs_actual(model_name, 'train')
        predictor.plot_residuals(model_name, 'train')
        
        # Test set plots only for best model
        if model_name == predictor.best_model_name:
            print("  Test set evaluation (best model only)...")
            r2_test, rmse_test, mae_test, mse_test = predictor.plot_prediction_vs_actual(model_name, 'test')
            predictor.plot_residuals(model_name, 'test')
        else:
            print("  Skipping test set evaluation for non-best model...")
        
        # Feature importance (based on training) for tree-based models
        if model_name in ['Random Forest', 'Gradient Boosting', 'LightGBM', 'Extra Trees']:
            predictor.plot_feature_importance(model_name)
        
        # Generate concentration and time evaluation only for best model
        if model_name == predictor.best_model_name:
            print("  Generating concentration and time evaluation for best model...")
            conc_time_results = predictor.plot_concentration_time_performance(model_name)
            predictor.export_concentration_time_results(model_name)
        else:
            print("  Skipping concentration and time evaluation for non-best model...")
    
    # Generate detailed evaluation by concentration levels and time points for best model only
    if predictor.best_model_name:
        print(f"\nGenerating detailed evaluation for best model ({predictor.best_model_name})...")
        
        # Create detailed evaluation plots
        conc_results, time_results = predictor.plot_detailed_evaluation(predictor.best_model_name)
        
        # Generate detailed evaluation report
        predictor.generate_detailed_evaluation_report()
    
    # Save best model for external validation
    if predictor.best_model_name:
        best_model_name, best_result = predictor.save_best_model_for_external_validation()
        
        # Generate detailed report
        predictor.generate_report()
        
        # Export all data to CSV
        predictor.export_all_data_to_csv()
        
        # Print final summary
        print(f"\n{'='*60}")
        print("MODEL TRAINING AND EVALUATION COMPLETED SUCCESSFULLY")
        print(f"{'='*60}")
        print(f"Results saved to: {result_dir}")
        print(f"External validation files saved to: {external_validation_dir}")
        print(f"Number of models trained: {len(predictor.models)}")
        
        print(f"\nBEST MODEL SUMMARY")
        print(f"{'='*40}")
        print(f"Model: {best_model_name} (Selected based on Cross-Validation)")
        print(f"Cross-Validation R²: {best_result['cv_metrics']['cv_r2_mean']:.4f} ± {best_result['cv_metrics']['cv_r2_std']:.4f}")
        print(f"Training R²: {best_result['train_metrics']['train_r2']:.4f}")
        print(f"Training RMSE: {best_result['train_metrics']['train_rmse']:.4f}")
        print(f"Training MAE: {best_result['train_metrics']['train_mae']:.4f}")
        print(f"Test R²: {best_result['test_metrics']['test_r2']:.4f}")
        print(f"Test RMSE: {best_result['test_metrics']['test_rmse']:.4f}")
        print(f"Test MAE: {best_result['test_metrics']['test_mae']:.4f}")
        print(f"Overfitting gap: {best_result['cv_metrics']['overfitting_gap']:.4f}")
        
        print(f"\nDetailed Performance Analysis:")
        print(f"- Concentration levels: Extremely Low, Low, High, Extremely High")
        print(f"- Time points: 24h, 48h, 72h, 96h")
        print(f"- Detailed reports and plots generated for each category")
        
        print(f"\nExternal Validation Files:")
        print(f"- best_model.pkl: Trained model for prediction")
        print(f"- scaler.pkl: Fitted scaler for feature standardization")
        print(f"- feature_names.txt: List of feature names")
        
        print(f"\nAll plots saved in SVG format")
        print(f"The model is ready for external validation using test.py")

if __name__ == "__main__":
    main()