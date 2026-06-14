import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from cleaner import clean_math_data
# Load the trained model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("./results/checkpoint-2550")  # Replace with actual checkpoint path
model = AutoModelForSequenceClassification.from_pretrained("./results/checkpoint-2550")  # Replace with actual checkpoint path

# Define tokenize function
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

# Load test data
test_data = pd.read_csv("data/test.csv")
test_data['Question'] = clean_math_data(test_data['Question'])
# Rename Question column to text to match training format
test_data.rename(columns={'Question': 'text'}, inplace=True)

# Create dataset from test data
test_dataset = Dataset.from_pandas(test_data)

# Tokenize test data
tokenized_test_dataset = test_dataset.map(tokenize_function, batched=True)

# Create Trainer for prediction only
trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
)

# Get predictions
predictions = trainer.predict(tokenized_test_dataset)
predicted_labels = predictions.predictions.argmax(-1)

# Create submission DataFrame
submission = pd.DataFrame({
    'id': test_data['id'],
    'label': predicted_labels
})

# Save to CSV
submission.to_csv('submission.csv', index=False)
print("Submission file created successfully!")

# kaggle competitions submit -c classification-of-math-problems-by-kasut-academy -f submission.csv -m "Message"