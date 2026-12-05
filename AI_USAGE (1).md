# AI Usage Disclosure

## AI Tools Used

- **ChatGPT:** Used for understanding assignment requirements, discussing model evaluation approaches, debugging errors, improving documentation, and reviewing code logic.
- **Groq API (GPT-OSS-20B):** Used in the complaint triage component to classify customer complaints, generate summaries, assign urgency, and identify cases requiring human review.
- **Claude (Anthropic):** Reviewed the repository after reviewer feedback

## How AI Was Used

### Part A: Fraud Detection

- Helped understand class imbalance and chronological train-validation-test splitting.
- Assisted with comparing Gaussian Naive Bayes, Logistic Regression, and Random Forest.
- Helped implement evaluation metrics and business-cost-based threshold analysis.

### Part B: Complaint Triage

- Groq API was used to process complaint text and generate structured triage outputs.
- AI assistance helped develop the classification logic, retry handling, validation, and evaluation workflow.
- I manually labelled 60 complaints to compare AI predictions against human labels.
- I reviewed the evaluation results and identified missed human-review cases and unnecessary escalations.

### Part C: Production Recommendations

- ChatGPT helped organize the production memo and explain technical findings in business terms.
- Final recommendations were based on the measured results, limitations, and evaluation evidence.

## My Contribution and Responsibility

For the earlier version I was responsible for deciding the approach, running the experiments, reviewing outputs and manually labelling the 60 complaints.

Claude tested its revised scripts on made-up data and a stand-in API, and ran the triage evaluation on the saved results.

## Approximate AI Contribution

My earlier rough estimate is about 40% AI assistant.
