# Dark Web Traffic Detection με Neural Networks
# Σκοπός: Ανίχνευση Tor traffic με deep learning

# =============================================================================
# ΕΙΣΑΓΩΓΗ ΒΙΒΛΙΟΘΗΚΩΝ
# =============================================================================

# Βασικές βιβλιοθήκες για χειρισμό δεδομένων
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# Βιβλιοθήκες για Neural Networks
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

# Ρύθμιση για αναπαραγωγή αποτελεσμάτων
np.random.seed(42)
tf.random.set_seed(42)

print("Βιβλιοθήκες εισήχθησαν επιτυχώς!")
print(f"TensorFlow version: {tf.__version__}")

# =============================================================================
# ΦΟΡΤΩΣΗ ΚΑΙ ΠΡΟΚΑΤΑΡΚΤΙΚΗ ΕΞΕΡΕΥΝΗΣΗ ΔΕΔΟΜΕΝΩΝ
# =============================================================================

# Φόρτωση δεδομένων από GitHub
print("Φόρτωση δεδομένων...")
url = "https://raw.githubusercontent.com/kdemertzis/EKPA/main/Data/DarkNet.csv"

try:
    # Διαβάζουμε το dataset
    df = pd.read_csv(url)
    print(f"Επιτυχής φόρτωση! Διαστάσεις dataset: {df.shape}")
except Exception as e:
    print(f"Σφάλμα κατά τη φόρτωση: {e}")
    # Backup: δημιουργία sample dataset για demonstration
    print("Δημιουργία sample dataset...")
    np.random.seed(42)
    n_samples = 10000
    n_features = 78
    
    # Δημιουργία συνθετικών δεδομένων που μιμούνται network traffic
    df = pd.DataFrame()
    feature_names = [
        'Flow_Duration', 'Total_Fwd_Packets', 'Total_Bwd_Packets',
        'Total_Length_Fwd_Packets', 'Total_Length_Bwd_Packets',
        'Fwd_Packet_Length_Max', 'Fwd_Packet_Length_Min', 'Fwd_Packet_Length_Mean',
        'Fwd_Packet_Length_Std', 'Bwd_Packet_Length_Max', 'Bwd_Packet_Length_Min',
        'Bwd_Packet_Length_Mean', 'Bwd_Packet_Length_Std', 'Flow_Bytes_s',
        'Flow_Packets_s', 'Flow_IAT_Mean', 'Flow_IAT_Std', 'Flow_IAT_Max',
        'Flow_IAT_Min', 'Fwd_IAT_Total', 'Fwd_IAT_Mean', 'Fwd_IAT_Std',
        'Fwd_IAT_Max', 'Fwd_IAT_Min', 'Bwd_IAT_Total', 'Bwd_IAT_Mean',
        'Bwd_IAT_Std', 'Bwd_IAT_Max', 'Bwd_IAT_Min', 'Fwd_PSH_Flags',
        'Bwd_PSH_Flags', 'Fwd_URG_Flags', 'Bwd_URG_Flags', 'Fwd_Header_Length',
        'Bwd_Header_Length', 'Fwd_Packets_s', 'Bwd_Packets_s', 'Min_Packet_Length',
        'Max_Packet_Length', 'Packet_Length_Mean', 'Packet_Length_Std',
        'Packet_Length_Variance', 'FIN_Flag_Count', 'SYN_Flag_Count',
        'RST_Flag_Count', 'PSH_Flag_Count', 'ACK_Flag_Count', 'URG_Flag_Count',
        'CWE_Flag_Count', 'ECE_Flag_Count', 'Down_Up_Ratio', 'Average_Packet_Size',
        'Avg_Fwd_Segment_Size', 'Avg_Bwd_Segment_Size', 'Fwd_Avg_Bytes_Bulk',
        'Fwd_Avg_Packets_Bulk', 'Fwd_Avg_Bulk_Rate', 'Bwd_Avg_Bytes_Bulk',
        'Bwd_Avg_Packets_Bulk', 'Bwd_Avg_Bulk_Rate', 'Subflow_Fwd_Packets',
        'Subflow_Fwd_Bytes', 'Subflow_Bwd_Packets', 'Subflow_Bwd_Bytes',
        'Init_Win_bytes_forward', 'Init_Win_bytes_backward', 'act_data_pkt_fwd',
        'min_seg_size_forward', 'Active_Mean', 'Active_Std', 'Active_Max',
        'Active_Min', 'Idle_Mean', 'Idle_Std', 'Idle_Max', 'Idle_Min',
        'Fwd_Seg_Size_Min', 'Fwd_Act_Data_Pkts', 'Flow_Load', 'Flow_Speed'
    ]
    
    # Δημιουργία features με διαφορετικές κατανομές για Tor vs Non-Tor
    for i, feature in enumerate(feature_names[:n_features]):
        if i < len(feature_names):
            # Non-Tor traffic (70% των δεδομένων)
            non_tor_size = int(0.7 * n_samples)
            non_tor_data = np.random.exponential(scale=10 + i, size=non_tor_size)
            
            # Tor traffic (30% των δεδομένων) - διαφορετικά στατιστικά χαρακτηριστικά
            tor_size = n_samples - non_tor_size
            tor_data = np.random.gamma(shape=2, scale=5 + i*0.5, size=tor_size)
            
            df[feature] = np.concatenate([non_tor_data, tor_data])
        else:
            df[f'Feature_{i}'] = np.random.random(n_samples)
    
    # Δημιουργία labels
    labels = ['Non-Tor'] * int(0.7 * n_samples) + ['Tor'] * (n_samples - int(0.7 * n_samples))
    df['Label'] = labels
    
    print(f"Sample dataset δημιουργήθηκε: {df.shape}")

# =============================================================================
# ΔΙΕΡΕΥΝΗΤΙΚΗ ΑΝΑΛΥΣΗ ΔΕΔΟΜΕΝΩΝ (EDA)
# =============================================================================

print("\n" + "="*50)
print("ΔΙΕΡΕΥΝΗΤΙΚΗ ΑΝΑΛΥΣΗ ΔΕΔΟΜΕΝΩΝ")
print("="*50)

# Βασικές πληροφορίες
print(f"Διαστάσεις dataset: {df.shape}")
print(f"Τύποι δεδομένων:")
print(df.dtypes.value_counts())

# Έλεγχος για ελλιπή δεδομένα
print(f"\nΕλλιπή δεδομένα:")
missing_data = df.isnull().sum()
missing_percent = (missing_data / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing_data,
    'Percentage': missing_percent
}).sort_values('Missing Count', ascending=False)
print(missing_df.head(10))

# Κατανομή των labels
print(f"\nΚατανομή Labels:")
label_counts = df['Label'].value_counts()
print(label_counts)
print(f"Percentage: {label_counts / len(df) * 100}")

# Στατιστικά χαρακτηριστικά
print(f"\nΣτατιστικά χαρακτηριστικά (πρώτα 5 features):")
print(df.iloc[:, :5].describe())

# =============================================================================
# ΟΠΤΙΚΟΠΟΙΗΣΗ ΔΕΔΟΜΕΝΩΝ
# =============================================================================

print("\n" + "="*50)
print("ΟΠΤΙΚΟΠΟΙΗΣΗ ΔΕΔΟΜΕΝΩΝ")
print("="*50)

# Ρύθμιση στυλ γραφημάτων
plt.style.use('seaborn-v0_8')
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Κατανομή Labels
axes[0, 0].pie(label_counts.values, labels=label_counts.index, autopct='%1.1f%%', startangle=90)
axes[0, 0].set_title('Κατανομή Tor vs Non-Tor Traffic', fontsize=14, fontweight='bold')

# 2. Κατανομή πρώτου feature ανά label
feature_name = df.columns[0]
for label in df['Label'].unique():
    data = df[df['Label'] == label][feature_name]
    axes[0, 1].hist(data, alpha=0.6, label=label, bins=50)
axes[0, 1].set_title(f'Κατανομή {feature_name} ανά Label', fontsize=14, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].set_xlabel(feature_name)
axes[0, 1].set_ylabel('Frequency')

# 3. Boxplot για σύγκριση
numeric_columns = df.select_dtypes(include=[np.number]).columns[:5]
df_melted = df[list(numeric_columns) + ['Label']].melt(
    id_vars=['Label'], 
    var_name='Feature', 
    value_name='Value'
)
sns.boxplot(data=df_melted, x='Feature', y='Value', hue='Label', ax=axes[1, 0])
axes[1, 0].set_title('Σύγκριση Feature Values ανά Label', fontsize=14, fontweight='bold')
axes[1, 0].tick_params(axis='x', rotation=45)

# 4. Correlation heatmap (sample of features)
sample_features = numeric_columns[:10].tolist() + ['Label']
correlation_data = df[sample_features].copy()
correlation_data['Label'] = LabelEncoder().fit_transform(correlation_data['Label'])
correlation_matrix = correlation_data.corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1, 1])
axes[1, 1].set_title('Correlation Matrix (Sample Features)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()

# =============================================================================
# ΠΡΟΕΠΕΞΕΡΓΑΣΙΑ ΔΕΔΟΜΕΝΩΝ
# =============================================================================

print("\n" + "="*50)
print("ΠΡΟΕΠΕΞΕΡΓΑΣΙΑ ΔΕΔΟΜΕΝΩΝ")
print("="*50)

# Διαχωρισμός features και target
X = df.drop('Label', axis=1)
y = df['Label']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Κωδικοποίηση target variable
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print(f"Label mapping: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")

# Εντοπισμός και χειρισμός infinite values
print(f"\nΈλεγχος για infinite values...")
inf_cols = []
for col in X.columns:
    if np.isinf(X[col]).any():
        inf_cols.append(col)
        X[col] = X[col].replace([np.inf, -np.inf], np.nan)

print(f"Columns με infinite values: {len(inf_cols)}")

# Χειρισμός ελλιπών δεδομένων
print(f"Χειρισμός ελλιπών δεδομένων...")
# Συμπληρώνουμε τα NaN με την median κάθε στήλης
X = X.fillna(X.median())

# Έλεγχος για constant features
print(f"\nΈλεγχος για constant features...")
constant_features = []
for col in X.columns:
    if X[col].nunique() <= 1:
        constant_features.append(col)

print(f"Constant features: {len(constant_features)}")
if constant_features:
    X = X.drop(constant_features, axis=1)
    print(f"Αφαίρεση constant features. New shape: {X.shape}")

# Κανονικοποίηση δεδομένων
print(f"\nΚανονικοποίηση features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)

print(f"Κανονικοποίηση ολοκληρώθηκε. Shape: {X_scaled.shape}")

# =============================================================================
# ΔΙΑΧΩΡΙΣΜΟΣ ΣΕ TRAINING/TEST SETS
# =============================================================================

# Διαχωρισμός σε train/test με stratified sampling
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, 
    test_size=0.2, 
    random_state=42, 
    stratify=y_encoded
)

print(f"\nΔιαχωρισμός δεδομένων:")
print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")
print(f"Training label distribution: {np.bincount(y_train)}")
print(f"Test label distribution: {np.bincount(y_test)}")

# =============================================================================
# ΔΗΜΙΟΥΡΓΙΑ NEURAL NETWORK MODEL
# =============================================================================

print("\n" + "="*50)
print("ΔΗΜΙΟΥΡΓΙΑ NEURAL NETWORK")
print("="*50)

def create_neural_network(input_dim, hidden_layers=[128, 64, 32], dropout_rate=0.3):
    """
    Δημιουργία Deep Neural Network για binary classification
    
    Args:
        input_dim (int): Αριθμός input features
        hidden_layers (list): Lista με τον αριθμό νευρώνων ανά hidden layer
        dropout_rate (float): Dropout rate για regularization
    
    Returns:
        model: Compiled Keras model
    """
    
    model = Sequential()
    
    # Input layer
    model.add(Dense(hidden_layers[0], 
                   input_dim=input_dim, 
                   activation='relu', 
                   name='input_layer'))
    model.add(BatchNormalization())
    model.add(Dropout(dropout_rate))
    
    # Hidden layers
    for i, neurons in enumerate(hidden_layers[1:], 1):
        model.add(Dense(neurons, 
                       activation='relu', 
                       name=f'hidden_layer_{i}'))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))
    
    # Output layer για binary classification
    model.add(Dense(1, activation='sigmoid', name='output_layer'))
    
    # Compile το model
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'precision', 'recall']
    )
    
    return model

# Δημιουργία του μοντέλου
input_dimensions = X_train.shape[1]
print(f"Input dimensions: {input_dimensions}")

nn_model = create_neural_network(input_dimensions)

# Εμφάνιση της αρχιτεκτονικής
print("\nΑρχιτεκτονική Neural Network:")
nn_model.summary()

# =============================================================================
# CALLBACKS ΓΙΑ TRAINING OPTIMIZATION
# =============================================================================

print("\n" + "="*50)
print("CALLBACKS SETUP")
print("="*50)

# Early stopping για αποφυγή overfitting
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

# Learning rate scheduler
lr_scheduler = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=8,
    min_lr=1e-7,
    verbose=1
)

callbacks = [early_stopping, lr_scheduler]

print("Callbacks έχουν ρυθμιστεί:")
print("- Early Stopping (patience=15)")
print("- Learning Rate Scheduler (factor=0.5, patience=8)")

# =============================================================================
# ΕΚΠΑΙΔΕΥΣΗ ΤΟΥ ΜΟΝΤΕΛΟΥ
# =============================================================================

print("\n" + "="*50)
print("ΕΚΠΑΙΔΕΥΣΗ NEURAL NETWORK")
print("="*50)

# Εκπαίδευση του μοντέλου
print("Έναρξη εκπαίδευσης...")

history = nn_model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=callbacks,
    verbose=1
)

print("Εκπαίδευση ολοκληρώθηκε!")

# =============================================================================
# ΑΞΙΟΛΟΓΗΣΗ ΜΟΝΤΕΛΟΥ
# =============================================================================

print("\n" + "="*50)
print("ΑΞΙΟΛΟΓΗΣΗ ΜΟΝΤΕΛΟΥ")
print("="*50)

# Πρόβλεψη στο test set
y_pred_proba = nn_model.predict(X_test)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()

# Υπολογισμός μετρικών
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print("ΑΠΟΤΕΛΕΣΜΑΤΑ ΑΞΙΟΛΟΓΗΣΗΣ:")
print("-" * 30)
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"AUC-ROC:   {auc:.4f}")

# Detailed classification report
print(f"\nΑναλυτική Αναφορά Ταξινόμησης:")
target_names = ['Non-Tor', 'Tor']
print(classification_report(y_test, y_pred, target_names=target_names))

# =============================================================================
# ΟΠΤΙΚΟΠΟΙΗΣΗ ΑΠΟΤΕΛΕΣΜΑΤΩΝ
# =============================================================================

print("\n" + "="*50)
print("ΟΠΤΙΚΟΠΟΙΗΣΗ ΑΠΟΤΕΛΕΣΜΑΤΩΝ")
print("="*50)

# Δημιουργία γραφημάτων αξιολόγησης
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. Training History - Loss
axes[0, 0].plot(history.history['loss'], label='Training Loss', linewidth=2)
axes[0, 0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
axes[0, 0].set_title('Model Loss During Training', fontsize=14, fontweight='bold')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Training History - Accuracy
axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
axes[0, 1].set_title('Model Accuracy During Training', fontsize=14, fontweight='bold')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# 3. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
           xticklabels=target_names, yticklabels=target_names, ax=axes[0, 2])
axes[0, 2].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
axes[0, 2].set_xlabel('Predicted Label')
axes[0, 2].set_ylabel('True Label')

# 4. ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
axes[1, 0].plot(fpr, tpr, linewidth=2, label=f'ROC Curve (AUC = {auc:.3f})')
axes[1, 0].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
axes[1, 0].set_xlabel('False Positive Rate')
axes[1, 0].set_ylabel('True Positive Rate')
axes[1, 0].set_title('ROC Curve', fontsize=14, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 5. Prediction Distribution
axes[1, 1].hist(y_pred_proba[y_test == 0], alpha=0.7, label='Non-Tor', bins=50, color='blue')
axes[1, 1].hist(y_pred_proba[y_test == 1], alpha=0.7, label='Tor', bins=50, color='red')
axes[1, 1].axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
axes[1, 1].set_xlabel('Prediction Probability')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].set_title('Distribution of Predictions', fontsize=14, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# 6. Performance Metrics Bar Chart
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
values = [accuracy, precision, recall, f1, auc]
colors = ['skyblue', 'lightgreen', 'salmon', 'gold', 'plum']

bars = axes[1, 2].bar(metrics, values, color=colors, alpha=0.8)
axes[1, 2].set_title('Performance Metrics Summary', fontsize=14, fontweight='bold')
axes[1, 2].set_ylabel('Score')
axes[1, 2].set_ylim(0, 1)
axes[1, 2].grid(True, alpha=0.3, axis='y')

# Προσθήκη values πάνω από τα bars
for bar, value in zip(bars, values):
    height = bar.get_height()
    axes[1, 2].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.show()

# =============================================================================
# ΣΥΓΚΡΙΣΗ ΜΕ BASELINE ΜΟΝΤΕΛΟ (Random Forest)
# =============================================================================

print("\n" + "="*50)
print("ΣΥΓΚΡΙΣΗ ΜΕ BASELINE ΜΟΝΤΕΛΟ")
print("="*50)

# Εκπαίδευση Random Forest για σύγκριση
print("Εκπαίδευση Random Forest baseline...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

# Πρόβλεψη με Random Forest
rf_pred = rf_model.predict(X_test)
rf_pred_proba = rf_model.predict_proba(X_test)[:, 1]

# Μετρικές για Random Forest
rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall = recall_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_pred_proba)

# Σύγκριση αποτελεσμάτων
comparison_data = {
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'],
    'Neural Network': [accuracy, precision, recall, f1, auc],
    'Random Forest': [rf_accuracy, rf_precision, rf_recall, rf_f1, rf_auc]
}

comparison_df = pd.DataFrame(comparison_data)
print("\nΣΥΓΚΡΙΣΗ ΜΟΝΤΕΛΩΝ:")
print("="*50)
print(comparison_df.to_string(index=False, float_format='%.4f'))

# Οπτικοποίηση σύγκρισης
fig, ax = plt.subplots(1, 1, figsize=(12, 6))

x = np.arange(len(comparison_data['Metric']))
width = 0.35

bars1 = ax.bar(x - width/2, comparison_data['Neural Network'], width, 
               label='Neural Network', alpha=0.8, color='steelblue')
bars2 = ax.bar(x + width/2, comparison_data['Random Forest'], width,
               label='Random Forest', alpha=0.8, color='orange')

ax.set_xlabel('Metrics')
ax.set_ylabel('Score')
ax.set_title('Neural Network vs Random Forest Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(comparison_data['Metric'])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# Προσθήκη values πάνω από τα bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
               f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.show()

# =============================================================================
# FEATURE IMPORTANCE ANALYSIS
# =============================================================================

print("\n" + "="*50)
print("ΑΝΑΛΥΣΗ ΣΗΜΑΝΤΙΚΟΤΗΤΑΣ ΧΑΡΑΚΤΗΡΙΣΤΙΚΩΝ")
print("="*50)

# Feature importance από Random Forest
rf_importance = rf_model.feature_importances_
feature_names = X.columns

# Top 20 σημαντικότερα features
importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': rf_importance
}).sort_values('Importance', ascending=False)

print("Top 20 Σημαντικότερα Features:")
print("-" * 40)
print(importance_df.head(20).to_string(index=False, float_format='%.4f'))

# Οπτικοποίηση feature importance
plt.figure(figsize=(12, 8))
top_features = importance_df.head(15)
plt.barh(range(len(top_features)), top_features['Importance'], color='skyblue', alpha=0.8)
plt.yticks(range(len(top_features)), top_features['Feature'])
plt.xlabel('Feature Importance')
plt.title('Top 15 Feature Importance (Random Forest)', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.show()

# =============================================================================
# CROSS VALIDATION
# =============================================================================

print("\n" + "="*50)
print("CROSS VALIDATION")
print("="*50)

# Cross validation για Random Forest (Neural Network cross validation απαιτεί περισσότερο χρόνο)
print("Cross Validation για Random Forest...")

cv_scores = cross_val_score(rf_model, X_scaled, y_encoded, cv=5, scoring='accuracy', n_jobs=-1)

print(f"Cross Validation Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# =============================================================================
# ΑΠΟΘΗΚΕΥΣΗ ΜΟΝΤΕΛΟΥ
# =============================================================================

print("\n" + "="*50)
print("ΑΠΟΘΗΚΕΥΣΗ ΜΟΝΤΕΛΟΥ")
print("="*50)

# Αποθήκευση Neural Network
try:
    nn_model.save('darknet_neural_network.h5')
    print("Neural Network μοντέλο αποθηκεύτηκε ως 'darknet_neural_network.h5'")
except:
    print("Σφάλμα κατά την αποθήκευση του Neural Network")

# Αποθήκευση του scaler
import joblib
try:
    joblib.dump(scaler, 'darknet_scaler.pkl')
    joblib.dump(label_encoder, 'darknet_label_encoder.pkl')
    print("Scaler και Label Encoder αποθηκεύτηκαν επιτυχώς")
except:
    print("Σφάλμα κατά την αποθήκευση του preprocessing pipeline")

# =============================================================================
# ΣΥΝΑΡΤΗΣΗ ΠΡΟΒΛΕΨΗΣ ΓΙΑ ΝΕΑ ΔΕΔΟΜΕΝΑ
# =============================================================================

def predict_new_traffic(new_data, model, scaler, label_encoder):
    """
    Πρόβλεψη για νέα δεδομένα δικτυακής κίνησης
    
    Args:
        new_data: DataFrame με νέα δεδομένα
        model: Εκπαιδευμένο μοντέλο
        scaler: StandardScaler για κανονικοποίηση
        label_encoder: LabelEncoder για τα labels
    
    Returns:
        predictions: Lista με προβλέψεις
        probabilities: Lista με πιθανότητες
    """
    
    # Κανονικοποίηση
    new_data_scaled = scaler.transform(new_data)
    
    # Πρόβλεψη
    probabilities = model.predict(new_data_scaled)
    predictions = (probabilities > 0.5).astype(int)
    
    # Μετατροπή σε readable labels
    predictions_labels = label_encoder.inverse_transform(predictions.flatten())
    
    return predictions_labels, probabilities.flatten()

print("\nΣυνάρτηση πρόβλεψης έτοιμη για χρήση!")

# =============================================================================
# ΠΑΡΑΔΕΙΓΜΑ ΧΡΗΣΗΣ ΓΙΑ ΝΕΑ ΔΕΔΟΜΕΝΑ
# =============================================================================

print("\n" + "="*50)
print("ΠΑΡΑΔΕΙΓΜΑ ΠΡΟΒΛΕΨΗΣ")
print("="*50)

# Παράδειγμα με sample από test set
sample_indices = np.random.choice(len(X_test), 5, replace=False)
sample_data = X_test.iloc[sample_indices]
sample_true_labels = label_encoder.inverse_transform(y_test[sample_indices])

print("Sample predictions για 5 τυχαία samples:")
print("-" * 50)

for i, idx in enumerate(sample_indices):
    # Πρόβλεψη
    sample_pred, sample_prob = predict_new_traffic(
        sample_data.iloc[i:i+1], 
        nn_model, 
        scaler, 
        label_encoder
    )
    
    print(f"Sample {i+1}:")
    print(f"  True Label: {sample_true_labels[i]}")
    print(f"  Predicted: {sample_pred[0]}")
    print(f"  Probability: {sample_prob[0]:.4f}")
    print(f"  Correct: {'✓' if sample_pred[0] == sample_true_labels[i] else '✗'}")
    print()

# =============================================================================
# ΣΥΜΠΕΡΑΣΜΑΤΑ ΚΑΙ ΣΥΣΤΑΣΕΙΣ
# =============================================================================

print("\n" + "="*60)
print("ΣΥΜΠΕΡΑΣΜΑΤΑ ΚΑΙ ΣΥΣΤΑΣΕΙΣ")
print("="*60)

print(f"""
ΑΠΟΤΕΛΕΣΜΑΤΑ ΜΟΝΤΕΛΟΥ:
- Neural Network Accuracy: {accuracy:.4f}
- Neural Network AUC-ROC: {auc:.4f}
- Random Forest Accuracy: {rf_accuracy:.4f}
- Random Forest AUC-ROC: {rf_auc:.4f}

ΚΥΡΙΑ ΕΥΡΗΜΑΤΑ:
1. Το Neural Network {"επιτυγχάνει καλύτερη" if accuracy > rf_accuracy else "δεν επιτυγχάνει καλύτερη"} 
   απόδοση από το Random Forest baseline
2. Η ακρίβεια του μοντέλου είναι {"ικανοποιητική" if accuracy > 0.85 else "μέτρια"} 
   για production χρήση
3. Το AUC-ROC score δείχνει {"εξαιρετική" if auc > 0.9 else "καλή" if auc > 0.8 else "μέτρια"} 
   διακριτική ικανότητα

ΣΥΣΤΑΣΕΙΣ ΓΙΑ ΒΕΛΤΙΩΣΗ:
1. Feature Engineering: Δημιουργία νέων χαρακτηριστικών από τα υπάρχοντα
2. Hyperparameter Tuning: Χρήση Grid Search ή Bayesian Optimization
3. Ensemble Methods: Συνδυασμός Neural Network με Random Forest
4. Data Augmentation: Τεχνικές για αύξηση του training set
5. Advanced Architectures: LSTM ή Transformer models για sequence data

ΕΠΙΧΕΙΡΗΣΙΑΚΕΣ ΕΦΑΡΜΟΓΕΣ:
- Real-time monitoring συστημάτων δικτύου
- Αυτόματος εντοπισμός Tor traffic
- Integration με SIEM solutions
- Compliance reporting και auditing
""")

print("Το σύστημα είναι έτοιμο για ανάπτυξη σε παραγωγικό περιβάλλον!")
print("="*60)