import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import requests
from io import BytesIO
from tqdm import tqdm as console_tqdm
import torchvision.transforms as transforms
from transformers import AutoTokenizer, AutoModel
import torch 
from torchvision.models import resnet18, ResNet18_Weights
import time
import re
import os
import xgboost as xgb 
from sklearn.model_selection import KFold
from sklearn.metrics import make_scorer, mean_absolute_percentage_error
from sklearn.preprocessing import StandardScaler

# ======================================================
#   Phase 1: Data Understanding & Initial Preparation
# ======================================================

# --- Configuration ---
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)
pd.set_option('display.width', 1000)

# the script's location is in ML_PROJECT/src/
# '..' goes up one directory to ML_PROJECT/
# 'dataset' is the folder where the CSVs are.
DATASET_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'dataset')

# creating the images folder 
IMAGES_SAVE_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images')

# Ensure the images folder exists (creates it if it doesn't)
os.makedirs(IMAGES_SAVE_FOLDER, exist_ok=True)

# --- Load Datasets ---
print(f"Attempting to load datasets from: {DATASET_FOLDER}")
try:
    train_df = pd.read_csv(os.path.join(DATASET_FOLDER, 'train.csv'))
    test_df = pd.read_csv(os.path.join(DATASET_FOLDER, 'test.csv'))
    sample_test_out_df = pd.read_csv(os.path.join(DATASET_FOLDER, 'sample_test_out.csv'))
    print("All datasets loaded successfully!")
    print(f"train_df shape: {train_df.shape}")
    print(f"test_df shape: {test_df.shape}")
    print(f"sample_test_out_df shape: {sample_test_out_df.shape}")

except FileNotFoundError:
    print(f"Error: One or more files not found in '{DATASET_FOLDER}'.")
    print("Please ensure the 'dataset' folder exists at the specified path and contains 'train.csv', 'test.csv', and 'sample_test_out.csv'.")
    exit()

# --- Initial Inspection of train_df (Our primary learning dataset) ---
print("\n" + "="*50)
print("--- Initial Inspection of train_df ---")
print("="*50)

print("\n--- 1.1.1. DataFrame Information (Data Types, Non-Null Counts) ---")
train_df.info()

print("\n--- 1.1.2. First 5 Rows of train_df (Sample Data Look) ---")
print(train_df.head())

print("\n--- 1.1.3. Statistical Summary of Numerical Columns in train_df ---")
print(train_df.describe())

# --- Quick Check of test_df and sample_test_out_df for context ---
print("\n" + "="*50)
print("--- Quick Context Check on other DataFrames ---")
print("="*50)

print("\n--- test_df Information (to compare with train_df structure) ---")
test_df.info()

print("\n--- First 5 Rows of sample_test_out_df (Our target output format) ---")
print(sample_test_out_df.head())

print("\n" + "="*50)
print("--- 1.3. Visualizing Price Distribution ---")
print("="*50)

plt.figure(figsize=(15, 6))

# Histogram of original price
plt.subplot(1, 2, 1)
sns.histplot(train_df['price'], bins=50, kde=True)
plt.title('Distribution of Original Price')
plt.xlabel('Price')
plt.ylabel('Count')

# Histogram of log-transformed price
plt.subplot(1, 2, 2)
# Using np.log1p to handle potential price=0 gracefully (though min is 0.13 here)
sns.histplot(np.log1p(train_df['price']), bins=50, kde=True, color='orange')
plt.title('Distribution of Log-Transformed Price (np.log1p)')
plt.xlabel('log(1 + Price)')
plt.ylabel('Count')

plt.tight_layout()
plt.show()

# Box plot for outliers
plt.figure(figsize=(10, 5))
sns.boxplot(x=train_df['price'])
plt.title('Box Plot of Original Price (for Outliers)')
plt.xlabel('Price')
plt.xscale('log') 
plt.show()

print("\n--- Summary of Log-Transformed Price ---")
print(np.log1p(train_df['price']).describe())

print("\n" + "="*50)
print("--- 1.4. Checking for Missing Values ---")
print("="*50)

print("\n--- Missing Values in train_df ---")
print(train_df.isnull().sum())

print("\n--- Missing Values in test_df ---")
print(test_df.isnull().sum())


# ======================================================
#  Phase 2: Data Preprocessing & Feature Engineering
# ======================================================

print("\n" + "="*50)
print("--- 2.1. Extracting Item Pack Quantity (IPQ) ---")
print("="*50)

def extract_ipq(text):
    # Common patterns for Item Pack Quantity:
    # 1. "Pack of X", "Packs of X"
    # 2. "X Count", "X-Count"
    # 3. "X Pcs", "X-Pcs" (pieces)
    # 4. "X-pack", "X pack"
    # 5. "X ct" (count abbreviation)
    # 6. "X Oz", "X FL Oz" etc. (often indicates a single item volume, but can sometimes imply a quantity if combined with other words)
    #    For now, let's focus on explicit 'pack' or 'count'
    
    # Regex for patterns like "Pack of 12", "12 Count", "10 Pcs", "6-pack", "8 ct"
    # It tries to capture the number before or after common quantity indicators.
    # It prioritizes explicit "pack of X" then "X count" or "X-pack"
    patterns = [
        r'pack of (\d+)',      # "pack of 12" -> 12
        r'(\d+)\s*count',      # "12 count" -> 12
        r'(\d+)\s*ct',         # "8 ct" -> 8
        r'(\d+)\s*pcs',        # "10 pcs" -> 10
        r'(\d+)-pack',         # "6-pack" -> 6
        r'(\d+)\s*pack\b',     # "4 pack" -> 4 (word boundary \b)
        r'(\d+)\s*piece\b',    # "1 piece" -> 1
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return int(match.group(1))
            
    # If no explicit IPQ is found, default to 1 (assuming it's a single item)
    return 1

# Apply the function to both train_df and test_df
train_df['item_pack_quantity'] = train_df['catalog_content'].apply(extract_ipq)
test_df['item_pack_quantity'] = test_df['catalog_content'].apply(extract_ipq)

print("\n--- Sample of train_df with extracted IPQ ---")
print(train_df[['catalog_content', 'item_pack_quantity']].head(10))

print("\n--- IPQ Distribution in train_df ---")
print(train_df['item_pack_quantity'].value_counts().head(20))

# Visualize the distribution of IPQ
plt.figure(figsize=(10, 6))
sns.histplot(train_df['item_pack_quantity'], bins=range(1, 20), kde=False) # Limiting bins for better visualization of common IPQs
plt.title('Distribution of Item Pack Quantity (IPQ)')
plt.xlabel('Item Pack Quantity')
plt.ylabel('Count')
plt.xticks(range(1, 20)) 
plt.show()

# Phase 2.2: Text Feature Engineering

print("\n" + "="*50)
print("--- 2.2. Text Feature Engineering (Catalog Content) ---")
print("="*50)

# 2.2.1. Load Pre-trained Tokenizer and Model
model_name = 'distilbert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval() # Set model to evaluation mode

# 2.2.2. Define a function to get text embeddings
def get_text_embeddings(texts, tokenizer, model, device, batch_size=32, max_length=128):
    all_embeddings = []
    num_batches = (len(texts) + batch_size - 1) // batch_size
    # Use console_tqdm for a nice progress bar in the console
    for i in console_tqdm(range(0, len(texts), batch_size), desc="Generating Text Embeddings"):
        batch_texts = texts[i:i + batch_size]
        # Tokenize the batch
        encoded_input = tokenizer(batch_texts, padding=True, truncation=True,
                                  max_length=max_length, return_tensors='pt')
        # Move inputs to the same device as the model
        encoded_input = {k: v.to(device) for k, v in encoded_input.items()}

        with torch.no_grad(): # No need to calculate gradients for embeddings
            model_output = model(**encoded_input)

        # Get the embeddings for the [CLS] token, which is often used as the sentence embedding
        # shape: (batch_size, sequence_length, hidden_size)
        sentence_embeddings = model_output.last_hidden_state[:, 0, :].cpu().numpy()
        all_embeddings.append(sentence_embeddings)

    # Concatenate all batch embeddings
    return np.vstack(all_embeddings)

# 2.2.3. Generate or Load embeddings for train_df and test_df
train_embeddings_path = os.path.join(DATASET_FOLDER, 'train_text_embeddings.npy')
test_embeddings_path = os.path.join(DATASET_FOLDER, 'test_text_embeddings.npy')

if os.path.exists(train_embeddings_path) and os.path.exists(test_embeddings_path):
    print("Loading text embeddings from disk...")
    train_text_embeddings = np.load(train_embeddings_path)
    test_text_embeddings = np.load(test_embeddings_path)
    print(f"Loaded train text embeddings shape: {train_text_embeddings.shape}")
    print(f"Loaded test text embeddings shape: {test_text_embeddings.shape}")
else:
    print(f"Generating text embeddings for train_df using {model_name}...")
    train_text_embeddings = get_text_embeddings(train_df['catalog_content'].tolist(), tokenizer, model, device)
    print(f"Train text embeddings shape: {train_text_embeddings.shape}")

    print(f"Generating text embeddings for test_df using {model_name}...")
    test_text_embeddings = get_text_embeddings(test_df['catalog_content'].tolist(), tokenizer, model, device)
    print(f"Test text embeddings shape: {test_text_embeddings.shape}")

    # Save them for future runs
    np.save(train_embeddings_path, train_text_embeddings)
    np.save(test_embeddings_path, test_text_embeddings)
    print("Text embeddings saved to disk for future use.")

# END OF TEXT EMBEDDING CODE

# --- 2.3. Image Feature Engineering (PARTIAL PROCESSING & IMPUTATION) ---

print("\n" + "="*50)
print("--- 2.3. Image Feature Engineering (Partial Processing & Imputation) ---")
print("--- Downloading a small subset of images and imputing the rest. ---")
print("="*50)

NUM_IMAGES_TO_PROCESS = 200 # Process 200 images from train and 200 from test

# Define paths for saving image embeddings
train_image_embeddings_path = os.path.join(DATASET_FOLDER, 'train_image_embeddings_partial.npy')
test_image_embeddings_path = os.path.join(DATASET_FOLDER, 'test_image_embeddings_partial.npy')
mean_image_embedding_path = os.path.join(DATASET_FOLDER, 'mean_image_embedding.npy')

def download_image(url, save_path, retries=3):
    for i in range(retries):
        try:
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            with Image.open(BytesIO(response.content)) as img:
                img.save(save_path)
            return True
        except requests.exceptions.RequestException as e:
            # print(f"Warning: Could not download image {url} (Attempt {i+1}/{retries}): {e}")
            if i < retries - 1: time.sleep(2**i)
            else: return False
        except Exception as e:
            # print(f"Warning: Could not process image {url}: {e}")
            return False
    return False

# Load Pre-trained CNN Model and Define Preprocessing (outside the main logic to avoid re-loading)
weights = ResNet18_Weights.DEFAULT
cnn_model = resnet18(weights=weights)
cnn_model = torch.nn.Sequential(*(list(cnn_model.children())[:-1]))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cnn_model.to(device)
cnn_model.eval()

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def get_image_embedding_for_path(image_path, model, preprocess, device):
    try:
        img = Image.open(image_path).convert('RGB')
        img_tensor = preprocess(img).unsqueeze(0).to(device) # Add batch dimension
        with torch.no_grad():
            embedding = model(img_tensor)
        return embedding.squeeze().cpu().numpy() # Remove batch dim and move to CPU
    except Exception as e:
        # print(f"Warning: Could not generate embedding for {image_path}: {e}")
        return None # Indicate failure

# --- Main Logic for Partial Image Embeddings ---

with torch.no_grad():
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    dummy_output = cnn_model(dummy_input)
    IMAGE_EMBEDDING_DIM = dummy_output.squeeze().shape[0]
print(f"Determined Image Embedding Dimension: {IMAGE_EMBEDDING_DIM}")

# Initialize full embedding arrays with placeholders (eg. zeros)
train_image_embeddings = np.zeros((len(train_df), IMAGE_EMBEDDING_DIM))
test_image_embeddings = np.zeros((len(test_df), IMAGE_EMBEDDING_DIM))

# Check if PARTIAL image embeddings already exist and load them
if os.path.exists(train_image_embeddings_path) and \
   os.path.exists(test_image_embeddings_path) and \
   os.path.exists(mean_image_embedding_path):
    
    print("Loading partial image embeddings and mean embedding from disk...")
    train_image_embeddings = np.load(train_image_embeddings_path)
    test_image_embeddings = np.load(test_image_embeddings_path)
    mean_img_embedding = np.load(mean_image_embedding_path)
    print(f"Loaded train image embeddings shape: {train_image_embeddings.shape}")
    print(f"Loaded test image embeddings shape: {test_image_embeddings.shape}")
    print(f"Loaded mean image embedding shape: {mean_img_embedding.shape}")

    # For the entries that are still zeros (not processed), impute with the loaded mean
    for i in console_tqdm(range(len(train_df)), desc="Imputing remaining train images"):
        if np.all(train_image_embeddings[i] == 0): # Check if it's still the initial zero placeholder
            train_image_embeddings[i] = mean_img_embedding

    for i in console_tqdm(range(len(test_df)), desc="Imputing remaining test images"):
        if np.all(test_image_embeddings[i] == 0):
            test_image_embeddings[i] = mean_img_embedding

else:
    print(f"Partial image embeddings not found. Starting partial image processing ({NUM_IMAGES_TO_PROCESS} per set)...")

    # Select a random subset of indices to process
    train_indices_to_process = np.random.choice(len(train_df), min(NUM_IMAGES_TO_PROCESS, len(train_df)), replace=False)
    test_indices_to_process = np.random.choice(len(test_df), min(NUM_IMAGES_TO_PROCESS, len(test_df)), replace=False)

    downloaded_embeddings = [] # To calculate the mean later

    # Process subset of train_df
    print(f"Processing {len(train_indices_to_process)} train images...")
    for i in console_tqdm(train_indices_to_process, desc="Downloading & Embedding Train Subset"):
        row = train_df.iloc[i]
        img_filename = f"{row['sample_id']}.jpg"
        local_path = os.path.join(IMAGES_SAVE_FOLDER, img_filename)

        if not os.path.exists(local_path):
            download_image(row['image_link'], local_path)

        if os.path.exists(local_path): # Only embed if image was successfully downloaded or already existed
            embedding = get_image_embedding_for_path(local_path, cnn_model, preprocess, device)
            if embedding is not None:
                train_image_embeddings[i] = embedding
                downloaded_embeddings.append(embedding)

    # Process subset of test_df
    print(f"Processing {len(test_indices_to_process)} test images...")
    for i in console_tqdm(test_indices_to_process, desc="Downloading & Embedding Test Subset"):
        row = test_df.iloc[i]
        img_filename = f"{row['sample_id']}.jpg"
        local_path = os.path.join(IMAGES_SAVE_FOLDER, img_filename)

        if not os.path.exists(local_path):
            download_image(row['image_link'], local_path)
            
        if os.path.exists(local_path): # Only embed if image was successfully downloaded or already existed
            embedding = get_image_embedding_for_path(local_path, cnn_model, preprocess, device)
            if embedding is not None:
                test_image_embeddings[i] = embedding
                downloaded_embeddings.append(embedding) # Also add to mean calculation

    # Calculate the mean embedding from all successfully processed images
    if len(downloaded_embeddings) > 0:
        mean_img_embedding = np.mean(downloaded_embeddings, axis=0)
        print(f"Calculated mean embedding from {len(downloaded_embeddings)} images.")
    else:
        # Fallback if no images could be processed (highly unlikely with NUM_IMAGES_TO_PROCESS > 0)
        mean_img_embedding = np.zeros(IMAGE_EMBEDDING_DIM)
        print("Warning: No images could be processed for mean calculation. Using zero vector as mean.")

    # Impute the remaining embeddings with the calculated mean
    print("Imputing remaining image embeddings with the calculated mean...")
    for i in console_tqdm(range(len(train_df)), desc="Imputing remaining train images"):
        if np.all(train_image_embeddings[i] == 0): # Check if it's still the initial zero placeholder
            train_image_embeddings[i] = mean_img_embedding

    for i in console_tqdm(range(len(test_df)), desc="Imputing remaining test images"):
        if np.all(test_image_embeddings[i] == 0):
            test_image_embeddings[i] = mean_img_embedding

    # Save the partial embeddings and the mean for future runs
    np.save(train_image_embeddings_path, train_image_embeddings)
    np.save(test_image_embeddings_path, test_image_embeddings)
    np.save(mean_image_embedding_path, mean_img_embedding)
    print("Partial image embeddings and mean embedding saved to disk.")


# ======================================================
# Phase 3: Model Building & Training
# ======================================================

print("\n" + "="*50)
print("--- Phase 3: Model Building & Training ---")
print("="*50)

# 3.1. Feature Combination
print("\n--- 3.1. Combining Features ---")

train_ipq_features = train_df['item_pack_quantity'].values.reshape(-1, 1)
test_ipq_features = test_df['item_pack_quantity'].values.reshape(-1, 1)

X_train = np.hstack((train_text_embeddings, train_image_embeddings, train_ipq_features))
X_test = np.hstack((test_text_embeddings, test_image_embeddings, test_ipq_features))

print(f"Combined X_train shape: {X_train.shape}")
print(f"Combined X_test shape: {X_test.shape}")

# Define our target variable (price), which we decided to log-transform
y_train = np.log1p(train_df['price'])

# 3.2.1. Model Selection: Using XGBoost for its robustness and performance
print("\n--- 3.2. Model Selection & Training (XGBoost) ---")

# Define SMAPE as per the challenge requirement 
def smape_scorer(y_true, y_pred):
    y_true_original = np.expm1(y_true)
    y_pred_original = np.expm1(y_pred)
    diff = np.abs(y_pred_original - y_true_original)
    avg = (np.abs(y_true_original) + np.abs(y_pred_original)) / 2
    smape_val = np.where(avg == 0, 0, diff / avg)
    return np.mean(smape_val) * 100

# Cross-validation setup
kf = KFold(n_splits=5, shuffle=True, random_state=42)
smape_scores = []
oof_predictions = np.zeros(len(X_train))

print("\n--- Starting K-Fold Cross-Validation ---")

best_n_estimators_cv = []

# Define standard XGBoost parameters
params = {
    'objective': 'reg:squarederror', 
    'eval_metric': 'rmse',
    'eta': 0.03, 
    'max_depth': 7,
    'subsample': 0.7,
    'colsample_bytree': 0.7,
    'seed': 42, 
    'nthread': -1, 
    'tree_method': 'hist'
}

for fold, (train_index, val_index) in enumerate(kf.split(X_train, y_train)):
    print(f"\n--- Fold {fold+1}/{kf.n_splits} ---")
    X_train_fold, X_val_fold = X_train[train_index], X_train[val_index]
    y_train_fold, y_val_fold = y_train[train_index], y_train[val_index]

    # Convert data to DMatrix format
    dtrain = xgb.DMatrix(X_train_fold, label=y_train_fold)
    dval = xgb.DMatrix(X_val_fold, label=y_val_fold)

    # Use xgb.train() with early_stopping_rounds directly
    # 'evals' is used to specify datasets for evaluation
    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=1000, # Max boosting rounds
        evals=[(dtrain, 'train'), (dval, 'validation')], # Pass evals as a list of (DMatrix, name) tuples
        early_stopping_rounds=50, 
        verbose_eval=True 
    )

   
    best_iteration = bst.best_iteration
    best_ntree_limit = best_iteration + 1

    best_n_estimators_cv.append(best_ntree_limit) # Store the actual number of trees

    # Make predictions on the validation set using the best iteration found
    y_pred_val_log = bst.predict(dval, iteration_range=(0, best_ntree_limit))
    oof_predictions[val_index] = y_pred_val_log

    # Calculate SMAPE for this fold
    fold_smape = smape_scorer(y_val_fold, y_pred_val_log)
    smape_scores.append(fold_smape)
    print(f"Fold {fold+1} SMAPE: {fold_smape:.4f}%")

print(f"\nAverage SMAPE across all folds: {np.mean(smape_scores):.4f}%")
print(f"Standard Deviation of SMAPE across all folds: {np.std(smape_scores):.4f}%")

# Determine the average best number of estimators from CV
average_best_n_estimators = int(np.mean(best_n_estimators_cv))
print(f"\nAverage best number of estimators from CV: {average_best_n_estimators}")

# Train final model on entire training data using xgb.train
print("\n--- Training final model on full training data (using xgb.train) ---")
d_full_train = xgb.DMatrix(X_train, label=y_train)

final_bst = xgb.train(
    params,
    d_full_train,
    num_boost_round=average_best_n_estimators, 
    verbose_eval=False
)

# END OF MODEL BUILDING CODE


# ======================================================
# Phase 4: Prediction & Submission File
# ======================================================

print("\n" + "="*50)
print("--- Phase 4: Prediction & Submission ---")
print("="*50)

# 4.1. Predict on Test Data
print("\n--- 4.1. Predicting prices on the test set ---")
# Convert test data to DMatrix for prediction
dtest = xgb.DMatrix(X_test)
# Predict using the final booster. Use best_ntree_limit if it was determined by early stopping
# For the final model, we trained it for average_best_n_estimators, so that's the limit.
y_test_pred_log = final_bst.predict(dtest, iteration_range=(0, average_best_n_estimators))

# Inverse transform the predictions from log scale back to original price scale
predicted_prices = np.expm1(y_test_pred_log)

# Ensure all predicted prices are positive, as per constraint
predicted_prices = np.maximum(predicted_prices, 0.01) # Ensure min price is 0.01

print(f"Generated {len(predicted_prices)} predictions for the test set.")

# 4.2. Generate Submission File
print("\n--- 4.2. Generating submission file (test_out.csv) ---")

submission_df = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'price': predicted_prices
})

submission_path = os.path.join(DATASET_FOLDER, 'test_out.csv')
submission_df.to_csv(submission_path, index=False)

print(f"Submission file created successfully at: {submission_path}")
print("\n--- First 5 rows of the submission file: ---")
print(submission_df.head())

print("\n" + "="*50)
print("--- Script Finished ---")
print("="*50)

# END OF CODE ALL PHASES 
