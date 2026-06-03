# Cancer Patient Adverse Event Prediction Engine

This repository contains an end-to-end demo pipeline built to classify and predict patient risk levels during cancer treatments. By analyzing simulated structured laboratory values (like WBC and platelet counts) alongside keyword tracking within simulated unstructured clinical progress notes, the model calculates the likelihood of an upcoming severe adverse event.

Because the data is synthetically generated using clinical heuristic rules and stochastic noise, it serves as an ideal, privacy-compliant sandbox for testing machine learning classification workflows without violating HIPAA or patient confidentiality regulations.

## Key Features
* **Automated Data Preprocessing:** Built-in categorical one-hot encoding for varied cancer types.
* **Deterministic Logic Handling:** Implements clinical heuristic thresholds (e.g., platelets $< 75$) alongside probabilistic stochastic modeling to handle noisy real-world data distributions.
* **Modular Pipeline:** Easily reproducible training, validation, and testing lifecycle script structure.

[Oncology AI Demo Run](dashboard_demo.jpeg)