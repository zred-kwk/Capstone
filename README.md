# Overview of Tabular Regression in Hospitality
1. Tabular regression in the hospitality industry is predominantly used to predict pricing for hotel rooms, airline tickets, vacation packages, and dynamic rate adjustments based on customer behavior and market factors. These models aim to maximize revenue and occupancy by determining optimal price points.

# Folder directory
![directory](https://github.com/user-attachments/assets/0d84b172-ace5-4f55-8834-8f29334e9d64)

# Best Practices in Tabular Regression for Pricing in Hospitality
2. Data Preprocessing
 
    - Handling Missing Values: Mean/median imputation for numerical data, mode for categorical variables, or more sophisticated methods like KNN imputation or iterative imputation.

    - Outlier Treatment: Removing outliers using z-score < 3
    ```    
    @staticmethod
    def _remove_outliers_by_zscore(df: pd.DataFrame, cols: list, threshold: float = 3.0) -> pd.DataFrame:
        # Calculate z-scores
        for col in cols:
            df[f'{col}_zscore'] = (df[col] - df[col].mean()) / df[col].std()

        # Filter out outliers
        condition = np.ones(len(df), dtype=bool)
        for col in cols:
            condition &= np.abs(df[f'{col}_zscore']) <= threshold

        df_no_outliers = df[condition].copy()

        # Drop z-score columns
        df_no_outliers.drop(columns=[f'{col}_zscore' for col in cols], inplace=True)

        return df_no_outliers

    df = self._remove_outliers_by_zscore(df,['Historical_Sales', 'Competitor_Pricing', 'Customer_Reviews'])        

    ```

    - Normalization/Standardization:
        - Using standard scalar for with normal distribution after removing outliers above:
            * Customer_Reviews
            ![alt text](image-5.png)
            * Historical_Sales
            ![alt text](image-4.png)
            * Competitor_Pricing
            ![alt text](image-3.png)


* Dynamic Pricing Constraints
Business rules (e.g., minimum/maximum price thresholds) are often included as post-processing or constraints during optimization.

3. Model Architectures and Algorithms
* Traditional Machine Learning Models
    - Linear Regression, Ridge, Lasso: Baselines, often outperformed by nonlinear models.

    - Random Forest, Extra Trees: Robust, interpretable, and handle nonlinearity well.

    - Gradient Boosted Trees (GBTs):

        - XGBoost, LightGBM, CatBoost are state-of-the-art for tabular data.

        - These are often used in production due to high accuracy, fast training, and built-in handling of categorical variables (CatBoost).

        - Example: Expedia and Booking.com have used GBT-based models for price prediction and customer behavior modeling.

* Deep Learning for Tabular Data
    - Less common but gaining popularity.

    - TabNet (Google): Employs attention mechanisms.

    - NODE (Neural Oblivious Decision Ensembles): Combines tree-like and neural networks.

    - FT-Transformer: Adapts transformers for tabular data.

    - These models typically require more data and careful tuning, and are less interpretable.

4. Feature Engineering Techniques
* Domain-Specific Features
    - Temporal Features: Booking window (days between booking and stay), check-in day, season.
  
    - Geographical Features: Hotel location, proximity to landmarks/events.

    - Customer Segments: Loyalty status, past behavior, demographics.

    - Competitive Pricing: Rates of nearby hotels or similar listings on platforms like Airbnb.

    - Event and Demand Indicators: Local events, holidays, and travel season impact prices heavily.
    ```
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # Define numerical features to be standardized
    numerical_features = ['Customer_Reviews', 'Historical_Sales','Competitor_Pricing']

    # Create a numerical transformer pipeline
    numerical_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    # Define nomial features to be one-hot encoded
    nominal_features = ['Season','Location','Peak_Hours','Product_Type','Customer_Segment','Event_Occurrences','Weather_Conditions']

    # Create a nominal transformer pipeline
    nominal_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    ```

* Interaction Features
    - Interactions between time and location, customer segment and lead time, etc.

    - Polynomial features and embeddings (for deep models) enhance representational power.

* External Data Integration
    - Weather, flight prices, public events, economic indicators can improve performance.

5. Evaluation Metrics
* Common Metrics for Regression
    - MAE (Mean Absolute Error): Easy to interpret, but ignores direction of error.

    - RMSE (Root Mean Squared Error): Penalizes large errors more, commonly used.

    - MAPE (Mean Absolute Percentage Error): Good for business interpretation, but unstable near zero prices.

    - R² (Coefficient of Determination): Indicates explained variance, though less actionable alone.

* Business-Oriented Metrics
    - Revenue Uplift: Direct impact of pricing prediction on revenue.

    - Booking Rate Accuracy: Effect of pricing on customer booking behavior.

    - Price Elasticity Modeling: To understand demand changes in response to pricing.

6. Notable Applications and Case Studies
* Airbnb’s Dynamic Pricing Models
    - Uses GBTs and experimental ML models to provide nightly price suggestions.

    - Includes competitor prices, demand signals, and booking lead time.

* Hotel Revenue Management Systems
    - Many chains use ML platforms to optimize RevPAR (Revenue per Available Room).

    - Hybrid approaches combining demand forecasting and price optimization.

* Expedia Group
    - Combines demand prediction with competitive price analysis using boosted trees and ensemble learning.

7. Challenges and Research Gaps
* Explainability vs. Performance
    - Need for interpretable models to gain trust from hotel managers.

    - SHAP or LIME are often used to explain tree-based models.

* Data Sparsity and Cold Start
    - Limited historical data for new properties or regions is a common issue.

    - Meta-learning and transfer learning are emerging solutions.

* Multi-Objective Optimization
    - Balancing occupancy, revenue, customer satisfaction.

    - Research into constrained optimization and reinforcement learning is ongoing.

8. Emerging Trends
    - AutoML for Tabular Data: Tools like H2O AutoML, Google AutoML Tables.

    - Causal Inference: Understanding how price changes influence booking behavior, beyond correlation.

    - Reinforcement Learning: Dynamic pricing as a sequential decision problem.

    - Federated Learning: Privacy-preserving collaboration between hotels.

9. Conclusion
    - Predicting optimal pricing in the hospitality industry using tabular regression requires a thoughtful blend of domain-specific feature engineering, robust and interpretable models (often gradient boosting), and carefully chosen evaluation metrics. While traditional models dominate due to tabular data structure, there is growing interest in hybrid and deep learning approaches. Industry-specific constraints and business goals play a crucial role in shaping model design and deployment.

