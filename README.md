# Data Science & Machine Learning Portfolio

End-to-end projects in data analysis, machine learning, deep learning, scientific ML, cheminformatics, bioinformatics, CFD, biostatistics and live Kaggle competitions. Each notebook tells a complete story: question → data → analysis → model → evaluation → conclusions. Kaggle versions are linked when available; GitHub results and Kaggle publication status are recorded separately.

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
| 12 | [Cylinder Wake from Scratch — Lattice-Boltzmann CFD → POD → DMD → sparse sensing](12_cylinder_wake_rom.ipynb) | CFD · reduced-order modelling | Own LBM solver (St ≈ 0.21); 6 POD modes hold 98.6% of energy; 8 QR-placed probes rebuild the full field (≈ 13% error) vs >100% for random probes |
| 13 | [Neural Operator vs CNN — learning a PDE solver for heterogeneous diffusion](13_neural_operator_diffusion.ipynb) | Scientific ML · neural operators | Fourier Neural Operator transfers zero-shot to a finer grid (5.8% vs 38% CNN error); CNN wins in-distribution; honest OOD stress test |
| 14 | [Can a CNN Learn DNA "Grammar"? — motif spacing, k-mers & interpretability](14_dna_regulatory_grammar.ipynb) | Bioinformatics · deep learning | CNN AUC 0.87 vs 0.67 for k-mers; in-silico mutagenesis puts 80% of key bases on the true motifs (chance 8%) |
| 15 | [Credit Card Fraud (Kaggle Playground S6E11) — LightGBM + XGBoost + CatBoost rank blend](15_ps_s6e11_credit_card_fraud.ipynb) | Kaggle competition · imbalanced classification | Public leaderboard ROC-AUC **0.947** (OOF 0.9467) on 300k test transactions; GPU boosting, drift check, rank blending |
| 16 | [House Prices — linear models + gradient boosting blend](16_house_prices.ipynb) | Kaggle competition · regression | Public leaderboard RMSE **0.1226** (CV 0.1086); six models on log price, outlier handling, blend weights fitted on out-of-fold predictions |
| 17 | [Name That LLM — which of 18 frontier models wrote this text?](17_name_that_llm.ipynb) | Kaggle competition · NLP · authorship attribution | Public leaderboard balanced accuracy **0.352** across 18 models (chance 0.056); char/word TF-IDF + stylometry, prompt-grouped CV, class-bias tuning |
| 18 | [Enveda CASMI 2026 — molecule ID from mass spectra](18_enveda_casmi_spectral_search.ipynb) | Kaggle competition · metabolomics · cheminformatics | Mass-filtered spectral-library search with fragment + neutral-loss cosine; public leaderboard **MRR@25 0.130**; library search is strong on known compounds (0.839 MRR on a held-out library) but cannot reach novel structures |

**Tools:** Python · pandas · NumPy · scikit-learn · LightGBM · XGBoost · CatBoost · statsmodels · lifelines · RDKit · PyTorch · SciPy (sparse solvers, QR) · torchvision · matplotlib · seaborn

**Datasets** (public): [Google Play Store Apps](https://www.kaggle.com/datasets/lava18/google-play-store-apps) · [UCI Heart Disease](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data) · [Medical Cost](https://www.kaggle.com/datasets/mirichoi0218/insurance) · [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) · [PlantVillage](https://www.kaggle.com/datasets/emmarex/plantdisease) · [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) · [ESOL / Delaney](https://github.com/deepchem/deepchem/blob/master/datasets/delaney-processed.csv) · GBSG2 (bundled with lifelines) · AirPassengers (embedded) · Kaggle competition data (projects 15–18) · synthetic / self-simulated data (projects 0, 6, 8, 12, 13, 14)

*Author: Rafi Ullah · [Kaggle](https://www.kaggle.com/raffiiullah) · [LinkedIn](https://www.linkedin.com/in/rafi-ullah-3522b226b)*

### Recent applied studies
- [When digit strokes disappear — corruption and confidence audit](20_digit_corruption_audit/README.md) (5 December 2026): three digit classifiers, four types of controlled damage, fixed confidence-rejection rules and recorded test results. Includes an executable notebook and unit tests.

- [Sparse image observations for transport-parameter recovery](21_transport_sensor_design/README.md) (5 December 2026): information-based sensor selection compared with random measurements under noise and missing data.
- [When prediction intervals stop working](22_online_conformal_shift/README.md) (6 December 2026): a prequential comparison of fixed, rolling, and adaptive conformal intervals under distribution shift; 30 paired simulations, six passing tests, and executable notebook output.

- [Mauna Loa CO₂ forecasting under reporting delays](23_mauna_loa_reporting_delay/README.md) (7 December 2026). Four forecast horizons, three reporting delays and 150 matched forecast origins.

- [Can two wall sensors reveal a hidden heat source?](24_heat_source_localization/README.md) (7 December 2026). Three sensor placements tested on 5,000 simulated heat sources.

- [When a faster wake looks slower on camera](25_wake_sampling/README.md) (8 December 2026). A frame-rate sweep across 400 synthetic wake signals.

- [When the mesh makes dye look diffusive](26_numerical_diffusion/README.md) (9 December 2026). Sixteen transport simulations quantify artificial spreading across grid resolutions and Courant numbers.

- [Can swapping two thermometers separate heat loss from sensor lag?](27_swapped_thermometers/README.md) (Project 27). At a 320-second heating period, a probe swap recovered both parameters within 10% in 1,899 of 2,000 long-rod simulations. Repeating the fixed arrangement succeeded in 41. [Kaggle notebook](https://www.kaggle.com/code/raffiiullah/swapped-thermometers)

- [How far ahead should a Connect X player look?](28_connectx_search/README.md) (Project 28). In 80 paired-opening simulations, five-move search won 35 of 40 games against one-move search and 23 of 40 against three-move search.
