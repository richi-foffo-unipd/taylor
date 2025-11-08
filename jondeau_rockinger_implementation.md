# Implementazione Framework Jondeau-Rockinger per Portfolio Multi-Asset con Criptovalute

## 📊 Overview del Progetto

Implementazione del framework di ottimizzazione di portafoglio con momenti superiori (Jondeau-Rockinger 2006) per un universo di investimento che include asset tradizionali e criptovalute.

### Asset Universe
- **Equity**: SPX500, EUROSTOXX50
- **Crypto**: BTC, ETH, XRP, CCI30
- **Fixed Income**: US Treasury Bonds, European Government Bonds
Trovi i rendimenti gia calcolati nel file @Data_Market_USD_formated.xlsx
## 🎯 Obiettivi

1. **Catturare la non-normalità** dei rendimenti crypto attraverso skewness e curtosi
2. **Ottimizzare l'allocazione** considerando tutti e 4 i momenti della distribuzione
3. **Confrontare** le performance rispetto al criterio mean-variance tradizionale
4. **Implementare** un sistema robusto e scalabile per portfolio management

## 📐 Framework Matematico

### 1. Funzione di Utilità CARA

```python
U(W) = -exp(-λW)
```

Dove:
- `W`: Wealth finale
- `λ`: Parametro di avversione al rischio assoluta

### 2. Approssimazione Taylor dell'Utilità Attesa

```
E[U(W)] ≈ -exp(-λμₚ)[1 + (λ²/2)σ²ₚ + (λ³/6)σ³ₚ + (λ⁴/24)κ⁴ₚ]
```

### 3. Momenti del Portafoglio

- **Media**: `μₚ = α'μ`
- **Varianza**: `σ²ₚ = α'M₂α`
- **Skewness**: `σ³ₚ = α'M₃(α ⊗ α)`
- **Curtosi**: `κ⁴ₚ = α'M₄(α ⊗ α ⊗ α)`

## 🛠️ Implementazione Step-by-Step

### Step 1: Setup e Importazione Dati

```python
import numpy as np
import pandas as pd
from scipy.optimize import minimize, root
from scipy.stats import skew, kurtosis
import yfinance as yf
from datetime import datetime, timedelta

# Asset configuration
ASSETS = {
    'SPX500': '^GSPC',
    'BTC': 'BTC-USD',
    'ETH': 'ETH-USD', 
    'XRP': 'XRP-USD',
    'CCI30': 'CCI30-USD',  # proxy or custom data
    'EUROSTOXX50': '^STOXX50E',
    'US_BOND': 'TLT',  # iShares 20+ Year Treasury Bond ETF
    'EU_BOND': 'IEML.L'  # iShares Core EUR Govt Bond ETF
}

# Parameters
LOOKBACK_YEARS = 5
REBALANCE_FREQUENCY = 'monthly'
RISK_AVERSION_LEVELS = [0.5, 1, 2, 5, 10]  # λ parameters
```

### Step 2: Calcolo delle Matrici di Co-Momenti

```python
def compute_comoment_matrices(returns):
    """
    Calcola matrici di covarianza, co-skewness e co-curtosi
    
    Args:
        returns: DataFrame con rendimenti degli asset
    
    Returns:
        M2, M3, M4: Matrici di co-momenti
    """
    n_assets = returns.shape[1]
    T = returns.shape[0]
    
    # Demean returns
    returns_centered = returns - returns.mean()
    
    # M2: Covariance matrix (n × n)
    M2 = returns.cov().values
    
    # M3: Co-skewness matrix (n × n²)
    M3 = np.zeros((n_assets, n_assets**2))
    for i in range(n_assets):
        for j in range(n_assets):
            for k in range(n_assets):
                col_idx = j * n_assets + k
                M3[i, col_idx] = np.mean(
                    returns_centered.iloc[:, i] * 
                    returns_centered.iloc[:, j] * 
                    returns_centered.iloc[:, k]
                )
    
    # M4: Co-kurtosis matrix (n × n³)
    M4 = np.zeros((n_assets, n_assets**3))
    for i in range(n_assets):
        for j in range(n_assets):
            for k in range(n_assets):
                for l in range(n_assets):
                    col_idx = j * n_assets**2 + k * n_assets + l
                    M4[i, col_idx] = np.mean(
                        returns_centered.iloc[:, i] * 
                        returns_centered.iloc[:, j] * 
                        returns_centered.iloc[:, k] * 
                        returns_centered.iloc[:, l]
                    )
    
    return M2, M3, M4
```

### Step 3: Ottimizzazione del Portafoglio

```python
class JondeauRockingerOptimizer:
    """
    Implementazione dell'ottimizzatore Jondeau-Rockinger
    """
    
    def __init__(self, returns, lambda_risk=2):
        self.returns = returns
        self.lambda_risk = lambda_risk
        self.n_assets = returns.shape[1]
        self.asset_names = returns.columns
        
        # Compute moments
        self.mu = returns.mean().values
        self.M2, self.M3, self.M4 = compute_comoment_matrices(returns)
        
    def portfolio_moments(self, weights):
        """Calcola i 4 momenti del portafoglio"""
        # Mean
        mu_p = weights @ self.mu
        
        # Variance
        sigma2_p = weights @ self.M2 @ weights
        
        # Skewness
        w_kron_w = np.kron(weights, weights)
        sigma3_p = weights @ self.M3 @ w_kron_w
        
        # Kurtosis
        w_kron_w_kron_w = np.kron(w_kron_w, weights)
        kappa4_p = weights @ self.M4 @ w_kron_w_kron_w
        
        return mu_p, sigma2_p, sigma3_p, kappa4_p
    
    def objective_2moments(self, weights):
        """Criterio Mean-Variance"""
        mu_p, sigma2_p, _, _ = self.portfolio_moments(weights)
        return -mu_p + (self.lambda_risk/2) * sigma2_p
    
    def objective_3moments(self, weights):
        """Criterio Mean-Variance-Skewness"""
        mu_p, sigma2_p, sigma3_p, _ = self.portfolio_moments(weights)
        return -mu_p + (self.lambda_risk/2) * sigma2_p - (self.lambda_risk**2/6) * sigma3_p
    
    def objective_4moments(self, weights):
        """Criterio completo con 4 momenti"""
        mu_p, sigma2_p, sigma3_p, kappa4_p = self.portfolio_moments(weights)
        
        utility = -mu_p + (self.lambda_risk/2) * sigma2_p - \
                 (self.lambda_risk**2/6) * sigma3_p + \
                 (self.lambda_risk**3/24) * kappa4_p
        
        return utility
    
    def optimize(self, method='4moments'):
        """
        Ottimizza il portafoglio
        
        Args:
            method: '2moments', '3moments', o '4moments'
        """
        # Select objective function
        if method == '2moments':
            objective = self.objective_2moments
        elif method == '3moments':
            objective = self.objective_3moments
        else:
            objective = self.objective_4moments
        
        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}  # sum to 1
        ]
        
        # Bounds (no short selling)
        bounds = tuple((0, 1) for _ in range(self.n_assets))
        
        # Initial guess (equal weight)
        x0 = np.ones(self.n_assets) / self.n_assets
        
        # Optimize
        result = minimize(
            objective,
            x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-9, 'maxiter': 1000}
        )
        
        if result.success:
            return pd.Series(result.x, index=self.asset_names)
        else:
            raise ValueError(f"Optimization failed: {result.message}")
```

### Step 4: Analisi Comparativa

```python
def compare_optimization_methods(returns, lambda_values):
    """
    Confronta i diversi metodi di ottimizzazione
    """
    results = {}
    
    for lambda_risk in lambda_values:
        results[lambda_risk] = {}
        
        optimizer = JondeauRockingerOptimizer(returns, lambda_risk)
        
        # Ottimizza con diversi metodi
        for method in ['2moments', '3moments', '4moments']:
            weights = optimizer.optimize(method=method)
            
            # Calcola metriche di performance
            mu_p, sigma2_p, sigma3_p, kappa4_p = optimizer.portfolio_moments(weights.values)
            
            results[lambda_risk][method] = {
                'weights': weights,
                'expected_return': mu_p * 252,  # annualized
                'volatility': np.sqrt(sigma2_p * 252),
                'skewness': sigma3_p / (sigma2_p ** 1.5),  # standardized
                'kurtosis': kappa4_p / (sigma2_p ** 2),  # standardized
                'sharpe_ratio': (mu_p * 252) / np.sqrt(sigma2_p * 252)
            }
    
    return results
```

### Step 5: Backtesting Framework

```python
class PortfolioBacktest:
    """
    Backtest del portafoglio con rebalancing periodico
    """
    
    def __init__(self, returns, optimizer_class):
        self.returns = returns
        self.optimizer_class = optimizer_class
        
    def rolling_window_backtest(self, 
                               window_size=252, 
                               rebalance_freq=21,
                               lambda_risk=2,
                               method='4moments'):
        """
        Backtest con finestra mobile
        """
        portfolio_returns = []
        weights_history = []
        
        for t in range(window_size, len(self.returns), rebalance_freq):
            # Training window
            train_data = self.returns.iloc[t-window_size:t]
            
            # Optimize
            optimizer = self.optimizer_class(train_data, lambda_risk)
            weights = optimizer.optimize(method=method)
            
            # Out-of-sample returns
            if t + rebalance_freq <= len(self.returns):
                oos_returns = self.returns.iloc[t:t+rebalance_freq]
            else:
                oos_returns = self.returns.iloc[t:]
            
            # Portfolio returns
            port_ret = (oos_returns @ weights).values
            portfolio_returns.extend(port_ret)
            
            # Store weights
            weights_history.append({
                'date': self.returns.index[t],
                'weights': weights
            })
        
        return pd.Series(portfolio_returns), pd.DataFrame(weights_history)
```

### Step 6: Risk Analytics

```python
def analyze_tail_risk(returns, weights, confidence_levels=[0.95, 0.99]):
    """
    Analisi del rischio di coda usando i momenti superiori
    """
    portfolio_returns = returns @ weights
    
    # VaR e CVaR standard
    VaR = {}
    CVaR = {}
    for conf in confidence_levels:
        VaR[conf] = np.percentile(portfolio_returns, (1-conf)*100)
        CVaR[conf] = portfolio_returns[portfolio_returns <= VaR[conf]].mean()
    
    # Modified VaR (Cornish-Fisher expansion)
    mu = portfolio_returns.mean()
    sigma = portfolio_returns.std()
    S = skew(portfolio_returns)
    K = kurtosis(portfolio_returns)
    
    from scipy.stats import norm
    
    modified_VaR = {}
    for conf in confidence_levels:
        z = norm.ppf(1-conf)
        z_cf = z + (z**2 - 1)*S/6 + (z**3 - 3*z)*(K-3)/24 - (2*z**3 - 5*z)*(S**2)/36
        modified_VaR[conf] = mu + z_cf * sigma
    
    return {
        'VaR': VaR,
        'CVaR': CVaR,
        'Modified_VaR': modified_VaR
    }
```

### Step 7: Creazione Report

```python
def generate_portfolio_report(results, backtest_results):
    """
    Genera report completo in formato markdown
    """
    report = f"""
# Portfolio Optimization Report - Jondeau-Rockinger Framework

## Executive Summary
- **Data Period**: {start_date} to {end_date}
- **Assets**: {', '.join(ASSETS.keys())}
- **Optimization Methods**: Mean-Variance, MVS, MVSK

## Optimal Allocations

### Conservative Portfolio (λ = 5)
{results[5]['4moments']['weights'].to_markdown()}

### Balanced Portfolio (λ = 2)
{results[2]['4moments']['weights'].to_markdown()}

### Aggressive Portfolio (λ = 0.5)
{results[0.5]['4moments']['weights'].to_markdown()}

## Performance Metrics Comparison

| Method | Return | Volatility | Skewness | Kurtosis | Sharpe |
|--------|--------|------------|----------|----------|--------|
| MV     | {:.2%} | {:.2%}     | {:.3f}   | {:.3f}   | {:.3f} |
| MVS    | {:.2%} | {:.2%}     | {:.3f}   | {:.3f}   | {:.3f} |
| MVSK   | {:.2%} | {:.2%}     | {:.3f}   | {:.3f}   | {:.3f} |

## Risk Analysis

### Tail Risk Metrics
- VaR (95%): {:.2%}
- CVaR (95%): {:.2%}
- Modified VaR (95%): {:.2%}

### Contribution to Portfolio Moments
{moment_contributions.to_markdown()}

## Backtest Results

### Cumulative Performance
- Total Return: {:.2%}
- Annualized Return: {:.2%}
- Maximum Drawdown: {:.2%}
- Calmar Ratio: {:.3f}

## Recommendations

1. **Higher moments matter**: Inclusion of skewness and kurtosis changes allocations by up to {:.1%}
2. **Crypto allocation**: Optimal crypto weight ranges from {:.1%} (conservative) to {:.1%} (aggressive)
3. **Diversification benefit**: Cross-asset correlations provide {:.1%} volatility reduction

"""
    return report
```

## 📈 Pipeline di Esecuzione

### Main Execution Script

```python
def main():
    """
    Pipeline principale di esecuzione
    """
    
    # 1. Load Data
    print("Loading data...")
    returns = load_asset_returns(ASSETS, LOOKBACK_YEARS)
    
    # 2. Optimize Portfolios
    print("Optimizing portfolios...")
    results = compare_optimization_methods(returns, RISK_AVERSION_LEVELS)
    
    # 3. Backtest
    print("Running backtest...")
    backtest = PortfolioBacktest(returns, JondeauRockingerOptimizer)
    backtest_results = {}
    
    for method in ['2moments', '3moments', '4moments']:
        portfolio_returns, weights_history = backtest.rolling_window_backtest(
            method=method,
            lambda_risk=2
        )
        backtest_results[method] = {
            'returns': portfolio_returns,
            'weights': weights_history
        }
    
    # 4. Risk Analysis
    print("Analyzing risk...")
    optimal_weights = results[2]['4moments']['weights']
    risk_metrics = analyze_tail_risk(returns, optimal_weights)
    
    # 5. Generate Report
    print("Generating report...")
    report = generate_portfolio_report(results, backtest_results)
    
    # 6. Save Results
    save_results(results, backtest_results, report)
    
    print("Analysis complete!")

if __name__ == "__main__":
    main()
```
Creami alla fine una tabella su excel con queste informazioni sui portafogli per ogni ottimizzazione rendimenti accumulato finale,mediano,gagr, volatilità,quatili code,downside deviation,cvar,max
  drawdown,kurtosi,skeness, sharpe ratio,sortino ratio,omega ratio,calmar ratio. per tutti le serie fatte all'interno di questa cartella

  producimi i plot i plot con rendimenti storici accumulati in percentuale dei portafogli ottimizzati, con Asse X le date