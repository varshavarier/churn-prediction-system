import pandas as pd
import numpy as np
import logging
from typing import Dict, List

logger = logging.getLogger(__name__)

class BusinessImpactSimulator:
    """Simulate business outcomes of different churn prevention strategies."""
    
    def __init__(self, customer_lifetime_value: float = 2500, acquisition_cost: float = 400, baseline_churn_rate: float = 0.26):
        """
        Initialize simulator with business parameters.
        
        Args:
            customer_lifetime_value: $ per customer over lifetime
            acquisition_cost: $ to acquire new customer
            baseline_churn_rate: Natural churn rate without intervention
        """
        self.clv = customer_lifetime_value
        self.acq_cost = acquisition_cost
        self.baseline_churn = baseline_churn_rate
        
        logger.info("Business Parameters:")
        logger.info(f"  Customer Lifetime Value: ${self.clv}")
        logger.info(f"  Acquisition Cost: ${self.acq_cost}")
        logger.info(f"  Baseline Churn Rate: {self.baseline_churn:.1%}")
    
    def simulate_intervention(self, churn_probabilities: np.ndarray, actual_churn: np.ndarray, offer_cost: float = 50, offer_effectiveness: float = 0.25, target_fraction: float = 0.2, num_customers: int = 1000) -> Dict:
        """
        Simulate the business impact of targeting high-risk customers with offers.
        
        Args:
            churn_probabilities: Model predictions (0-1)
            actual_churn: Ground truth labels (0-1)
            offer_cost: Cost of retention offer ($)
            offer_effectiveness: How much offer improves retention (0.25 = 25%)
            target_fraction: What fraction of customers to target (0.2 = top 20%)
            num_customers: Total number of customers in database
            
        Returns:
            Dictionary with simulation results
        """
        df_sim = pd.DataFrame({
            'churn_prob': churn_probabilities,
            'actual': actual_churn
        })
        
        df_sim = df_sim.sort_values('churn_prob', ascending=False)
        
        num_target = int(num_customers * target_fraction)
        df_target = df_sim.head(num_target).copy()
        df_no_target = df_sim.tail(num_customers - num_target).copy()
        
        df_target['churn_with_offer'] = df_target['actual'].copy()
        
        high_risk_mask = df_target['churn_prob'] > 0.5
        if high_risk_mask.sum() > 0:
            offer_saves = np.random.binomial(n=1, p=offer_effectiveness, size=int(high_risk_mask.sum()))
            df_target.loc[high_risk_mask, 'churn_with_offer'] = (
                df_target.loc[high_risk_mask, 'churn_with_offer'] * (1 - offer_saves)
            )
        
        df_no_target['churn_with_offer'] = df_no_target['actual']
        
        churned_with_intervention = (
            df_target['churn_with_offer'].sum() + df_no_target['churn_with_offer'].sum()
        )
        
        churned_without_intervention = (
            df_target['actual'].sum() + df_no_target['actual'].sum()
        )
        
        customers_saved = churned_without_intervention - churned_with_intervention
        
        revenue_from_saves = customers_saved * self.clv
        retention_cost = num_target * offer_cost
        net_profit = revenue_from_saves - retention_cost
        roi = (net_profit / retention_cost) if retention_cost > 0 else 0
        
        precision = df_target['actual'].sum() / num_target if num_target > 0 else 0
        recall = customers_saved / df_sim['actual'].sum() if df_sim['actual'].sum() > 0 else 0
        
        result = {
            'offer_cost': offer_cost,
            'offer_effectiveness': offer_effectiveness,
            'target_fraction': target_fraction,
            'num_targeted': num_target,
            'num_saved': customers_saved,
            'baseline_churn_count': churned_without_intervention,
            'churn_with_intervention': churned_with_intervention,
            'revenue_from_saves': revenue_from_saves,
            'retention_cost': retention_cost,
            'net_profit': net_profit,
            'roi': roi,
            'precision': precision,
            'recall': recall,
        }
        
        return result
    
    def run_sensitivity_analysis(self, churn_probabilities: np.ndarray, actual_churn: np.ndarray, offer_costs: List[float] = None, target_fractions: List[float] = None, num_customers: int = 1000) -> pd.DataFrame:
        """
        Test many combinations of offer cost and targeting strategy.
        """
        if offer_costs is None:
            offer_costs = [25, 50, 75, 100, 150]
        if target_fractions is None:
            target_fractions = [0.05, 0.1, 0.2, 0.3]
        
        logger.info("Running sensitivity analysis...")
        
        results = []
        
        for offer_cost in offer_costs:
            offer_effectiveness = min(0.2 + (offer_cost / 200), 0.5)
            
            for target_fraction in target_fractions:
                result = self.simulate_intervention(
                    churn_probabilities=churn_probabilities,
                    actual_churn=actual_churn,
                    offer_cost=offer_cost,
                    offer_effectiveness=offer_effectiveness,
                    target_fraction=target_fraction,
                    num_customers=num_customers
                )
                results.append(result)
        
        df_results = pd.DataFrame(results)
        
        logger.info(f"Analyzed {len(df_results)} scenarios")
        
        return df_results
    
    def optimize_threshold(self, churn_probabilities: np.ndarray, actual_churn: np.ndarray, offer_cost: float = 50, num_customers: int = 1000) -> Dict:
        """
        Find optimal probability threshold for intervention.
        """
        logger.info("Optimizing probability threshold for maximum profit...")
        
        thresholds = np.arange(0.1, 0.95, 0.05)
        results = []
        
        for threshold in thresholds:
            num_targeted = (churn_probabilities >= threshold).sum()
            
            if num_targeted == 0:
                continue
            
            targeted_indices = churn_probabilities >= threshold
            targeted_churn_rate = actual_churn[targeted_indices].mean()
            
            offer_effectiveness = 0.25
            customers_saved = int(num_targeted * targeted_churn_rate * offer_effectiveness)
            
            revenue = customers_saved * self.clv
            cost = num_targeted * offer_cost
            profit = revenue - cost
            
            results.append({
                'threshold': threshold,
                'num_targeted': num_targeted,
                'precision': targeted_churn_rate,
                'customers_saved': customers_saved,
                'profit': profit,
            })
        
        df_threshold = pd.DataFrame(results)
        
        if len(df_threshold) > 0:
            optimal_idx = df_threshold['profit'].idxmax()
            optimal_threshold = df_threshold.loc[optimal_idx, 'threshold']
            optimal_profit = df_threshold.loc[optimal_idx, 'profit']
            
            logger.info(f"Optimal threshold: {optimal_threshold:.2f}")
            logger.info(f"Estimated profit: ${optimal_profit:,.0f}")
            
            return {
                'optimal_threshold': optimal_threshold,
                'optimal_profit': optimal_profit,
                'threshold_analysis': df_threshold
            }
        else:
            return {'optimal_threshold': 0.5, 'threshold_analysis': df_threshold}
