import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from cleaner import clean_math_data


# preparing the data
data = pd.read_csv("data/train.csv")
data['Question'] = clean_math_data(data['Question'])

data.columns = ['text', 'label']

# Splitting the data into train and test sets
train_df, test_df = train_test_split(data, test_size=0.2, random_state=42)


# 1. Prepare your dataset
train_data = Dataset.from_pandas(train_df)
test_data = Dataset.from_pandas(test_df)

# 2. Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased") 

# 3. Tokenize data
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

tokenized_train = train_data.map(tokenize_function, batched=True)
tokenized_test = test_data.map(tokenize_function, batched=True)

# 4. Load model
# 4. Load model with dropout
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", 
    num_labels=len(set(train_df["label"])),
    attention_dropout=0.1,  # Add dropout to attention
    dropout=0.1  # Add dropout to hidden layers
)

# 5. Define improved training arguments
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="epoch",  # Add this line to match eval_strategy
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=5,
    weight_decay=0.03,
    warmup_steps=500,
    load_best_model_at_end=True,
    metric_for_best_model="f1",  # Changed to f1 to match compute_metrics
    save_total_limit=2,
)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(-1)
    return {"f1": f1_score(labels, predictions, average="micro")}
# 6. Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,  # Add compute_metrics function
)

# 7. Train model
trainer.train()

# 8. Evaluate model
results = trainer.evaluate()
print(results)
