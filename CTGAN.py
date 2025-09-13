import pandas as pd
import numpy as np
from ctgan import CTGAN

# -----------------------------
# Step 1: Load the realistic base dataset
# -----------------------------
df_real = pd.read_csv("synthetic_lms_real.csv")

# -----------------------------
# Step 2: Identify columns for CTGAN
# Exclude learning style labels so GAN learns feature distributions
# -----------------------------
ctgan_cols = df_real.drop(columns=[
    "ActiveReflective", "SensingIntuitive", "VisualVerbal", "SequentialGlobal", "CombinedLabel"
]).columns

# -----------------------------
# Step 3: Train CTGAN
# -----------------------------
ctgan = CTGAN(epochs=300)
ctgan.fit(df_real[ctgan_cols])

# -----------------------------
# Step 4: Generate synthetic data
# -----------------------------
n_synthetic = 1000
synthetic_samples = ctgan.sample(n_synthetic)

# -----------------------------
# Step 5: Recompute rule-based labels for synthetic data
# -----------------------------
def assign_labels(row):
    # Active vs Reflective
    if (row['logins_per_week'] >= 12) or (row['comments_posted_per_week'] >= 5):
        ar = "Active"
    elif (row['avg_session_duration'] >= 90) or (row['avg_note_length'] >= 180):
        ar = "Reflective"
    else:
        ar = np.random.choice(["Active", "Reflective"])

    # Sensing vs Intuitive
    if (row['ppt_time_ratio'] >= 0.4) or (row['submission_rate'] >= 0.75):
        si = "Sensing"
    elif (row['text_time_ratio'] >= 0.45) or (row['avg_assignment_score'] >= 85 and row['submission_rate'] < 0.6):
        si = "Intuitive"
    else:
        si = np.random.choice(["Sensing", "Intuitive"])

    # Visual vs Verbal
    if (row['video_time_ratio'] + row['ppt_time_ratio'] >= 0.55) or (row['avg_click_video'] >= 30):
        vv = "Visual"
    elif (row['text_time_ratio'] >= 0.5) or (row['comments_read_per_week'] >= 25):
        vv = "Verbal"
    else:
        vv = np.random.choice(["Visual", "Verbal"])

    # Sequential vs Global
    if (row['sequential_skip_ratio'] >= 0.65) or (8 <= row['logins_per_week'] <= 15):
        sg = "Sequential"
    elif (row['random_skip_ratio'] >= 0.55) or (row['revisit_after_skip_ratio'] >= 0.6):
        sg = "Global"
    else:
        sg = np.random.choice(["Sequential", "Global"])

    combined_label = f"{ar}-{si}-{vv}-{sg}"
    return pd.Series([ar, si, vv, sg, combined_label])

synthetic_samples[["ActiveReflective","SensingIntuitive","VisualVerbal","SequentialGlobal","CombinedLabel"]] = synthetic_samples.apply(assign_labels, axis=1)

# -----------------------------
# Step 6: Inject noise and missing values (after GAN generation)
# -----------------------------
# Only numeric columns get noise and missing values
numeric_cols = synthetic_samples.select_dtypes(include=[np.number]).columns

# Add Gaussian noise
for col in numeric_cols:
    synthetic_samples[col] += np.random.normal(0, synthetic_samples[col].std() * 0.05, size=len(synthetic_samples))

# Introduce missing values only in numeric columns (~5%)
for col in numeric_cols:
    synthetic_samples.loc[synthetic_samples.sample(frac=0.05).index, col] = np.nan

# -----------------------------
# Step 7: Save final synthetic LMS dataset
# -----------------------------
synthetic_samples.to_csv("synthetic_lms_ctgan_noisy.csv", index=False)
print("✅ Synthetic LMS dataset with CTGAN + noise + missing values saved as synthetic_lms_ctgan_noisy.csv")
print(synthetic_samples["CombinedLabel"].value_counts())
