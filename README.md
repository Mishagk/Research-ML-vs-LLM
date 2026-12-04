# Use cases of LLM with fine-tuning using SFT (Supervised Fine Tuning) to enable small LLM for specific generic and general use cases in the industry

----

The following repository has the main goal of exploring ideas about how a small LLM could be used to solve potentially some very interesting cases in the industry, NOT by replacing traditional development of Machine Learning models, but instead provide another additional mechanism to help provide some unstructured reasoning way, specially for cases in which abstract and not complete information is provided and some very smart with little or no prior knowledge should be applied to solve the problem.

Be aware: Not real data was used and no real industry case was applied, just generic open random sample cases were defined, using standard information from internet, that means this is just a generic case application with the main goal to understand and provide some insight about the potential use case of SFT with LLM and how could be applied in the industry as one new additional layer to the classical used approaches, mostly relying on Machine Learning models by literacy.

Critical situations provided in literacy in analytics industries like retail, mining, bank, and many others usually follow common problems like:
- churn prediction
- propensity score
- credit score risk (for a loan)
- customer segmentation
- customer information sensitivity classification
and much more cases.

Here the goal was to use a simple but powerful idea, instead of developing a complex machine learning model, which should be definitely be developed as the primary main solution, this case explores how doing a fine tuning with manually crafted samples to train a model to properly provide an answer about specific cases by the application of supervised fine tuning (SFT).

In this repository multiple use cases with generic, but random data (not real), was applied in order to explore approaches and ideas in which a small LLM like `Qwen3.5-0.8B` was used given its fast speed generation and small weights (`0.8 Billion parameters`).

Main cases explored here:

## 1) churn detection 30 days ahead

This is a classical problem any retail or bank or any other industry has to solve. Basically the LLM takes context input available and generates a score (low, medium, high) to classify potential churn in 30 days ahead.

Conclusion in test: Baseline model show a 50% accuracy and the SFT got an accuracy of 100%. The time increased around x1.6 times.

-----

## 2) credit risk score

This is a classical problem any retail or bank or any other industry has to solve. Basically the LLM takes context input available and generates a score (low, medium, high) to classify if a person or entity has risk to pay when a loan is given.

Conclusion in test: Baseline model show a 66% accuracy and the SFT got an accuracy of 91%. The time increased around x1.2 times.

-----

## 3) customer multi segmentation

This is a classical problem any retail or bank or any other industry has to solve. Basically the LLM takes context input available and generates a classification based on the following classes:
- `champions`
- `loyal_steady`
- `rising_stars`
- `price_sensitive`
- `sleeping_vip`
- `at_risk`
- `low_engagement`

Conclusion in test: Baseline model show a 57% accuracy and the SFT got an accuracy of 100%. The time remain the same.

-----

## 4) information classification

This is a problem to help identify personal or sensitive information provided to the LLM. The LLM takes the input and generates the output with personal information hashed or removed to help provide better privacy.

Conclusion in test: Baseline model show a 0% accuracy and the SFT got an accuracy of 62%. The time was reduced by x6 times compared to baseline.

-----

## 5) propensity score adquistion

This is a classical problem any retail or bank or any other industry has to solve. Basically the LLM takes context input available and generates a score (low, medium, high) to classify if a person or entity has more potential to be a new user to the company.

Conclusion in test: Baseline model show a 60% accuracy and the SFT got an accuracy of 100%. The time increased around x1.8 times.

-----

## 6) extra - vision model count objects

This is an extra case that uses the multi-modal capabilities of LLMs like `Qwen3.5-0.8B` to understand image and text as input. Here a simple but very interesting concept of use a multi-modal to fine tune to count was applied.

This may be intuitive, but reality is that most multi-modal LLMs are not very good at counting multiple objects in an image, the more object in the image, the worst the performance to understand and learn to provide the counting.

One key point about this is that nowadays exist models like YOLO / YOLOE from Ultralytics which excel at this tasks due to the nature of learning from compute vision models that combine `CNN` and `CNN Transformer` architecture layers as main model. This approach is really not for that kind of purpose, given is slow and does not fit well the task to be applied.

But the main interesting observation is that due LLMs are not natural for a task like counting in the way YOLO model handle object detection in images, this does show that given LLMs have usually billions of parameters, those parameters somehow can be fine-tuned and learn to detect objects in the images but will not be the best kind of models for intense computer vision tasks like object detection, segmentation or similar. At least not by now, but maybe in a future could improve and achieve better results.

Conclusion in test: Baseline model show a 41% accuracy and the SFT got an accuracy of 70%. The time increased around x1.2 times.

Example of images generated simulated and outputs:

#### Inputs
<img width="272" height="569" alt="image" src="https://github.com/user-attachments/assets/d3be9639-2f2f-419b-a44b-e19e8e152a77" />
<img width="270" height="566" alt="image" src="https://github.com/user-attachments/assets/fbfb3f5d-76f4-471d-98b8-16e841d39cf9" />

#### Output counting
<img width="472" height="374" alt="image" src="https://github.com/user-attachments/assets/8a2cf901-ffc6-4341-a54f-781cb8e55d7a" />
<img width="468" height="371" alt="image" src="https://github.com/user-attachments/assets/e319c0db-8268-4aec-8a5b-eca51c037fe5" />

-----

## Considerations

1) The achieved output performance is based on some samples that could represent or not a proper case condition and the expected output. That means, in some cases the expected output could be different so business understanding and sample quality will impact a lot to make better fine tuning of a base LLM. For achieving better results in a real use case, more samples should be crafted to express every potential use case ranging from simple to complex cases to be used, as well as better expected output format and details. If some of those fail to be good or high quality level, the model will potentially not learn how to properly generate the output or could learn some conflict cases that are not clear for any model to learn if contradictions are given in the examples cases.

2) The given use cases have simulated random data, nothing is real and nothing is related to some specific real case, is focused on a generic knowledge, meaning is not real and is used for learning experiments only, for generic cases to be used as any case.For real use case, should be evaluated real features, real data ans specific information available, this just uses general open knowledge that could be found on internet.

3) The tasks developed as experiments may not fill a real industrial case, due to the lack of complex real cases or situations in which may be ambiguous to teach a model. For example, in real case situations the real available information could be messy and not really proper to be used, so this approaches will struggle to handle and process properly the context to be feed into the model.

4) One main limitation found is the memory and compute capacity, the given notebooks contains small train-test datasets, but as the dataset grows in cases, the memory usage will peak to potentially the limit of any common laptop, so a cloud provider will be required to process or compute big amount of fine-tune cases to train LLMs with larger datasets or with larger model weight parameters.

5) Generative AI was used to craft the example datasets in order to be able to apply SFT for each case. Will be suggested to develop or conduct a little PoC (Proof of Concept) with real human hand crafted cases to see if a base pre-trained model can handle or not properly each use case. The model could potentially generalize its knowledge to new domains or may not, that is something to be conducted and validate prior to go into a full complete industrial solution that could just be a waste of time and money.

----

Some image about each output notebook:

### Churn case
<img width="708" height="146" alt="image" src="https://github.com/user-attachments/assets/f36abb39-5754-48ca-a316-14be5d6e140b" />
<img width="616" height="146" alt="image" src="https://github.com/user-attachments/assets/2317b22d-a3b6-4a36-ac0d-e80b9741729f" />

### Segmentation case
<img width="852" height="163" alt="image" src="https://github.com/user-attachments/assets/42357076-193b-408f-8b90-9ca4c633392e" />
<img width="629" height="167" alt="image" src="https://github.com/user-attachments/assets/1801efcb-fc84-4800-a741-17cff40a242d" />

### Propensity score
<img width="617" height="179" alt="image" src="https://github.com/user-attachments/assets/c3be1092-82a8-4206-9aac-1ef70f847546" />
<img width="656" height="175" alt="image" src="https://github.com/user-attachments/assets/9d410d82-127e-41d5-b75d-26fdad7da97b" />
