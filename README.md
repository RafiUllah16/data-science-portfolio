# Data Science & Machine Learning Portfolio

End-to-end projects in data analysis, machine learning and deep learning. Each notebook tells a complete story: question → data → analysis → model → evaluation → conclusions.

| # | Project | Area | Key result |
|---|---|---|---|
| 0 | [PINN for Burgers' Equation — forward & inverse](00_pinn_burgers.ipynb) | Scientific ML · PyTorch | Viscosity recovered from noisy data with 3.6% error |
| 1 | [What Makes an App Successful? — Google Play Store EDA](01_playstore_eda.ipynb) | Data analysis · statistics | Opportunity map of 33 categories; recently updated apps rate higher (4.27 vs 4.05) |
| 2 | [Heart Disease Prediction — explainable ML pipeline](02_heart_disease.ipynb) | Classification | ROC-AUC 0.90, recall 95% at tuned threshold; permutation importance |
| 3 | [Medical Insurance Cost Prediction](03_insurance.ipynb) | Regression · feature engineering | Engineered linear model beats ensembles: R² 0.91, MAE $2,278 |
| 4 | [Airline Passenger Forecasting — SARIMA vs LSTM](04_time_series.ipynb) | Time series · deep learning | SARIMA 8.5% vs LSTM 10.7% MAPE on 24-month hold-out |
| 5 | [Fashion-MNIST — MLP vs regularised CNN](05_fashion_cnn.ipynb) | Computer vision · PyTorch | CNN with BatchNorm, Dropout, augmentation, OneCycle LR |
| 6 | [Overfitting & Regularisation — Visualised](06_overfitting.ipynb) | ML fundamentals · PyTorch | L2 / early stopping cut the train–test gap from 14.6 to <2.5 points |

**Tools:** Python · pandas · NumPy · scikit-learn · statsmodels · PyTorch · matplotlib · seaborn

**Datasets** (public, from Kaggle): [Google Play Store Apps](https://www.kaggle.com/datasets/lava18/google-play-store-apps) · [UCI Heart Disease](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data) · [Medical Cost](https://www.kaggle.com/datasets/mirichoi0218/insurance) · [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) · AirPassengers (embedded) · synthetic data (project 6)

*Author: Rafi Ullah · [Kaggle](https://www.kaggle.com/raffiiullah) · [LinkedIn](https://www.linkedin.com/in/rafi-ullah-3522b226b)*
