# Data Science & Machine Learning Portfolio

End-to-end projects in data analysis, machine learning, deep learning, scientific ML, cheminformatics and biostatistics. Each notebook tells a complete story: question → data → analysis → model → evaluation → conclusions. Every project also runs on Kaggle with full outputs.

| # | Project | Area | Key result |
|---|---|---|---|
| 0 | [PINN for Burgers' Equation — forward & inverse](00_pinn_burgers.ipynb) | Scientific ML · PyTorch | Solution L2 error 0.1%; viscosity recovered with 2.7% error |
| 1 | [What Makes an App Successful? — Google Play Store EDA](01_playstore_eda.ipynb) | Data analysis · statistics | Opportunity map of 33 categories; recently updated apps rate higher (4.27 vs 4.05) |
| 2 | [Heart Disease Prediction — explainable ML pipeline](02_heart_disease.ipynb) | Classification | ROC-AUC 0.90, recall 95% at tuned threshold; permutation importance |
| 3 | [Medical Insurance Cost Prediction](03_insurance.ipynb) | Regression · feature engineering | Engineered linear model beats ensembles: R² 0.91, MAE $2,278 |
| 4 | [Airline Passenger Forecasting — SARIMA vs LSTM](04_time_series.ipynb) | Time series · deep learning | SARIMA 8.5% vs LSTM 10.7% MAPE on 24-month hold-out |
| 5 | [Fashion-MNIST — MLP vs regularised CNN](05_fashion_cnn.ipynb) | Computer vision · PyTorch | CNN 93.9% vs MLP 90.7% test accuracy (34% fewer errors) |
| 6 | [Overfitting & Regularisation — Visualised](06_overfitting.ipynb) | ML fundamentals · PyTorch | L2 / early stopping cut the train–test gap from 14.6 to <2.5 points |
| 7 | [Plant Disease Detection — ResNet-18 + Grad-CAM](07_plant_disease.ipynb) | Transfer learning · explainable AI | 98.8% test accuracy, macro-F1 0.986 on 15 classes (GPU) |
| 8 | [PINN Inverse Problem — conductivity of a graded material](08_pinn_heat_inverse.ipynb) | Scientific ML · inverse problems | k(x) recovered with <1% error from 320 noisy readings; robust to 5% noise |
| 9 | [Survival Analysis — Kaplan–Meier, Cox & Weibull AFT](09_survival_analysis.ipynb) | Biostatistics | Hormone therapy HR 0.68; held-out C-index ≈ 0.70; PH assumption checked |
| 10 | [Customer Churn — EDA to profit-optimised retention](10_telco_churn.ipynb) | Business analytics · classification | ROC-AUC 0.84; model-guided targeting ≈ 3× the profit of a blanket campaign |
| 11 | [Drug Solubility Prediction — RDKit + ML (ESOL)](11_esol_solubility.ipynb) | Cheminformatics · ML | RMSE 0.60 log units (R² 0.92), beats the ESOL equation; honest scaffold-split evaluation |

**Tools:** Python · pandas · NumPy · scikit-learn · statsmodels · lifelines · RDKit · PyTorch · torchvision · matplotlib · seaborn

**Datasets** (public): [Google Play Store Apps](https://www.kaggle.com/datasets/lava18/google-play-store-apps) · [UCI Heart Disease](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data) · [Medical Cost](https://www.kaggle.com/datasets/mirichoi0218/insurance) · [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) · [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) · [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) · [ESOL / Delaney](https://github.com/deepchem/deepchem/blob/master/datasets/delaney-processed.csv) · GBSG2 (bundled with lifelines) · AirPassengers (embedded) · synthetic data (projects 0, 6, 8)

*Author: Rafi Ullah · [Kaggle](https://www.kaggle.com/raffiiullah) · [LinkedIn](https://www.linkedin.com/in/rafi-ullah-3522b226b)*
