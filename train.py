import sqlite3
import pandas as pd
import torch
import json
import os
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def load_data():
    """
    Loads and preprocesses data from the SQLite database.
    It reads the labeled emails and their corresponding categories,
    then converts the text-based category labels into numerical IDs
    that the model can understand.
    """
    if not os.path.exists('database.db'):
        raise FileNotFoundError("Error: database.db not found. Make sure it's in the same directory.")
        
    conn = sqlite3.connect('database.db')
    query = """
    SELECT le.anonymized_text, c.category_name
    FROM labeled_emails le JOIN categories c ON le.category_id = c.id;
    """
    df = pd.read_sql_query(query, conn)
    conn.close()

    if len(df) < 80: # Need enough data for a meaningful split
        print(f"Warning: Only found {len(df)} labeled emails. Model performance may be poor.")

    df.rename(columns={'anonymized_text': 'text', 'category_name': 'label'}, inplace=True)
    
    # Convert labels to numerical format and create a mapping dictionary
    df['label'] = pd.Categorical(df['label'])
    label_mapping = dict(enumerate(df['label'].cat.categories))
    df['label'] = df['label'].cat.codes
    
    print(f"Loaded {len(df)} labeled emails.")
    print(f"Found {len(label_mapping)} unique categories: {list(label_mapping.values())}")
    
    return df, label_mapping

class EmailDataset(torch.utils.data.Dataset):
    """
    Custom PyTorch Dataset class. This is necessary to format the data
    correctly for the Hugging Face Trainer.
    """
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        # Return a dictionary where keys are tensor names and values are the tensors
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def compute_metrics(pred):
    """
    This function is called by the Trainer during evaluation.
    It computes and returns accuracy, F1-score, precision, and recall.
    """
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    """
    Main function to orchestrate the loading, splitting, training,
    and evaluation of the model.
    """
    # 1. Load the data from the database
    df, label_mapping = load_data()
    
    # 2. Split data: 75 emails for the final test set, the rest for training/validation
    train_df, test_df = train_test_split(
        df,
        test_size=75,
        random_state=42,       # Ensures the split is the same every time
        stratify=df['label']   # Distributes categories proportionally in splits
    )
    
    print("-" * 30)
    print(f"Training set size: {len(train_df)}")
    print(f"Test set size: {len(test_df)}")
    print("-" * 30)

    # 3. Prepare texts and labels for tokenization
    train_texts = train_df['text'].tolist()
    train_labels = train_df['label'].tolist()
    test_texts = test_df['text'].tolist()
    test_labels = test_df['label'].tolist()
    
    # 4. Tokenize the text data
    model_name = 'distilbert-base-uncased'
    tokenizer = DistilBertTokenizer.from_pretrained(model_name)
    
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=512)
    test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=512)

    train_dataset = EmailDataset(train_encodings, train_labels)
    test_dataset = EmailDataset(test_encodings, test_labels)

    # 5. Initialize the model
    num_labels = len(label_mapping)
    model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    # 6. Define Training Arguments
    training_args = TrainingArguments(
        output_dir='./results',              # Directory to save checkpoints
        num_train_epochs=3,                  # A good starting point
        per_device_train_batch_size=8,       # Batch size per GPU
        per_device_eval_batch_size=8,        # Batch size for evaluation
        warmup_steps=100,                    # Steps for learning rate warmup
        weight_decay=0.01,                   # Regularization strength
        logging_dir='./logs',                # Directory for TensorBoard logs
        logging_steps=10,
        eval_strategy="epoch",         # Evaluate at the end of each epoch
        save_strategy="epoch",               # Save a checkpoint every epoch
        load_best_model_at_end=True,         # Load the best model after training
        fp16=True                            # Enable mixed-precision for speed
    )

    # 7. Initialize the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,           # Use the test set for validation during training
        compute_metrics=compute_metrics,
    )

    # 8. Train the model!
    print("🚀 Starting model training on the GPU...")
    trainer.train()
    print("✅ Training finished.")

    # 9. Perform a final evaluation on the held-out test set
    print("\n" + "="*50)
    print("📊 Evaluating final model on the 75 held-out test emails...")
    final_metrics = trainer.evaluate(eval_dataset=test_dataset)
    print("="*50)
    print(f"Final Test Accuracy: {final_metrics['eval_accuracy']:.4f}")
    print(f"Final Test F1-Score: {final_metrics['eval_f1']:.4f}")
    
    # 10. Save the best model, tokenizer, and the label mapping
    output_model_dir = './fine_tuned_model'
    trainer.save_model(output_model_dir)
    tokenizer.save_pretrained(output_model_dir)
    with open(os.path.join(output_model_dir, 'label_mapping.json'), 'w') as f:
        # Convert integer keys back to strings for JSON compatibility
        json.dump({str(k): v for k, v in label_mapping.items()}, f)
        
    print(f"\n✅ Best model, tokenizer, and label mapping saved to '{output_model_dir}'")

if __name__ == '__main__':
    main()

