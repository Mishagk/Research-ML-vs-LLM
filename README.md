# Research in use of LLM to ML application

---

The following repository has the main goal of exploring ideas about how small LLMs could be used to solve ML problems. The experiments is NOT a proof that classical ML should be replaced by the use of LLMs, instead provides insight about the pros/cons and trade-offs about using both ways. Problems that has little to no information could be good points to apply this ideas as small LLMs could learn some general patterns or features from samples provided.

Critical situations provided in literacy in analytics industries like retail, mining, bank, computer vision, and many others usually follow common problems like:
- churn prediction 30 days ahead
- credit risk score
- customer segmentation
- personal information classification
- acquisition propensity score
- vision models for count object

---

**To be aware of**: The datasets used in the notebook are open public datasets, no real industry information was applied. Here the dataset applied with each citation reference:

| File | Dataset Name | Primary Source | Citation |
| :--- | :--- | :--- | :--- |
| `advertising.csv` | **Advertising** | [ISLR Official Data](https://statlearning.com) | James, G., Witten, D., Hastie, T., & Tibshirani, R. (2013). *An Introduction to Statistical Learning: with Applications in R*. Springer. |
| `bank_marketing.csv` | **Bank Marketing** | [UCI ML Repository (ID 222)](https://uci.edu) | Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org |
| `german_credit.csv` | **Statlog (German Credit Data)** | [UCI ML Repository (ID 144)](https://uci.edu) | Hofmann, H. (1994). *Statlog (German Credit Data)* [Dataset]. UCI Machine Learning Repository. https://doi.org |
| `hillstrom.csv` | **MineThatData E-Mail Analytics** | [MineThatData Blog](https://minethatdata.com) | Hillstrom, K. (2008). *The MineThatData E-Mail Analytics And Data Mining Challenge* [Dataset]. MineThatData. |
| `online_retail.csv` | **Online Retail** | [UCI ML Repository (ID 352)](https://uci.edu) | Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org |
| `online_shoppers.csv` | **Online Shoppers Purchasing Intention** | [UCI ML Repository (ID 468)](https://uci.edu) | Sakar, C., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org |
| `telco_customer_churn.csv` | **Telco Customer Churn** | [IBM Sample Data (GitHub)](https://github.com) | IBM Corporation. (2018). *Telco Customer Churn* [Dataset]. IBM Sample Data Sets / Watson Analytics Community. |

---

Condition of experiments:
- the reference dataset was downloaded and processed to generate the target feature as well as input target for ML models and LLM context information samples
- dataset was divided into train and test sets
- the ML and LLMs models were trained on train dataset and the test set was used as the unseen (held out) set to measure the generalization of each model
- It was used 2 LLMs: (Big) `Qwen/Qwen3.5-0.8B` with 0.8 billion parameters  ; (Small) `HuggingFaceTB/SmolLM2-360M-Instruct` with 360 million parameters
- For ML models it was conducted a search of best model based on a set of potential models with different configurations. The best performance model was used to be compared with the SFT LLM in the research

Limitations:
- The training samples were limited to apply the SFT (`supervised fine tuning`) due to computational memory limitations
- The number of epochs in the SFT was limited to a small number due to time length (quick experiments)
- The base ML models used limited input features but for further improvement new input features must be developed and integrated to explain better input behavior of time series movement or changes across the time.

---

Here some of the main insights found in the notebooks:

## 1) Churn detection (30 days ahead)

small LLM
<img width="1189" height="340" alt="image" src="https://github.com/user-attachments/assets/90504694-a81f-4605-98b1-a36067141690" />

big LLM
<img width="1189" height="340" alt="image" src="https://github.com/user-attachments/assets/2feb038e-6e86-43bd-a169-ee3b79a3c118" />

---

## 2) Credit risk score

small LLM

<img width="1189" height="340" alt="image" src="https://github.com/user-attachments/assets/988240bc-67b3-42ab-8c75-abd3079932f0" />

big LLM
<img width="1189" height="340" alt="image" src="https://github.com/user-attachments/assets/6c6dc6cd-eb63-4a4e-bf9a-815bb1150128" />


---

## 3) Customer multi segmentation

small LLM
<img width="1189" height="340" alt="image" src="https://github.com/user-attachments/assets/6484a9fd-8542-462f-a1c2-179e286f5a84" />

big LLM
<img width="1189" height="340" alt="image" src="https://github.com/user-attachments/assets/f2f85696-74a5-42a6-8ded-08f8ad904f98" />


---

## 4) Acquisition propensity score

small LLM
<img width="1189" height="340" alt="image" src="https://github.com/user-attachments/assets/8764d0ea-6018-4c50-a543-5148e8a621ee" />

big LLM
<img width="1189" height="340" alt="image" src="https://github.com/user-attachments/assets/9295e47a-8ee3-4215-97a8-e466eecd6f50" />


---


## 5) Count object in computer vision

small LLM
<img width="989" height="289" alt="image" src="https://github.com/user-attachments/assets/2db5782b-151f-4b35-8e4a-6ec6a34f3496" />


---

**Discussion**: A key insight overall is that base LLM models can be seen to perform very bad or low accuracy levels in mostly all cases, but the SFT do show an improved performance and very close compared to the base ML models trained. Should be considered that LLM has some negative points towards the `explainability` due to the lack of statistical or natural methods to translate how the model learned internally, on the other hand these models cannot do quick or near sub-milliseconds responses compared to ML models in which response is closer to 0s response with less computational power required.

**Important**: The output seen in the notebooks are just for base reference that could be expanded and explored further more with new approaches, new models and new techniques as well. For LLM models, new versions and new models could be tested.
