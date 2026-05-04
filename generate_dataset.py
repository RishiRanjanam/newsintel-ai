"""
generate_dataset.py
===================
Standalone script to generate the 5,000-instance synthetic dataset 
for the NewsIntel AI Virality Prediction Ensemble.
"""

import numpy as np
import pandas as pd

def generate_synthetic_news_data(n_samples: int = 5000, random_seed: int = 42) -> pd.DataFrame:
    """
    Generates a synthetic dataset for news virality prediction.
    Splits the data into 50% 'High Impact' and 50% 'Low Impact' to ensure balanced training.
    """
    # Set seed for reproducibility (so you get the exact same data every time)
    np.random.seed(random_seed)
    
    n_high = n_samples // 2
    n_low = n_samples - n_high
    
    # ==========================================
    # 1. Generate "High Impact" (Viral) Data
    # ==========================================
    # Viral news typically has massive social volume and extreme sentiment (very positive or very negative)
    
    # Create extreme polarities (half positive 0.4 to 1.0, half negative -1.0 to -0.4)
    high_polarity_pos = np.random.uniform(0.4, 1.0, n_high // 2)
    high_polarity_neg = np.random.uniform(-1.0, -0.4, n_high - (n_high // 2))
    high_polarity = np.concatenate([high_polarity_pos, high_polarity_neg])
    np.random.shuffle(high_polarity)
    
    high_impact_data = {
        "Article_Length_Words": np.random.randint(600, 2500, n_high),
        "Extracted_Keyword_Count": np.random.randint(6, 15, n_high),
        "Polarity_Score": np.round(high_polarity, 4),
        "Subjectivity_Score": np.round(np.random.uniform(0.5, 1.0, n_high), 4),
        "Mean_Comment_Polarity": np.round(high_polarity * np.random.uniform(0.7, 1.1, n_high), 4), # Comments mirror the article
        "Positive_Comment_Ratio": np.where(high_polarity > 0, np.random.uniform(0.6, 0.95, n_high), np.random.uniform(0.05, 0.3, n_high)),
        "Total_Social_Volume": np.random.randint(5000, 85000, n_high), # Massive engagement
        "Impact_Class": ["High Impact"] * n_high
    }
    
    # ==========================================
    # 2. Generate "Low Impact" (Non-Viral) Data
    # ==========================================
    # Non-viral news typically has low social volume and neutral, objective sentiment
    
    low_impact_data = {
        "Article_Length_Words": np.random.randint(200, 800, n_low),
        "Extracted_Keyword_Count": np.random.randint(2, 6, n_low),
        "Polarity_Score": np.round(np.random.uniform(-0.25, 0.25, n_low), 4), # Very neutral
        "Subjectivity_Score": np.round(np.random.uniform(0.0, 0.4, n_low), 4),
        "Mean_Comment_Polarity": np.round(np.random.uniform(-0.15, 0.15, n_low), 4),
        "Positive_Comment_Ratio": np.round(np.random.uniform(0.4, 0.6, n_low), 4),
        "Total_Social_Volume": np.random.randint(10, 2500, n_low), # Very low engagement
        "Impact_Class": ["Low Impact"] * n_low
    }
    
    # ==========================================
    # 3. Combine, Format, and Shuffle
    # ==========================================
    df_high = pd.DataFrame(high_impact_data)
    df_low = pd.DataFrame(low_impact_data)
    
    # Combine both halves
    df_combined = pd.concat([df_high, df_low], ignore_index=True)
    
    # Cap the comment ratio between 0 and 1 just in case
    df_combined["Positive_Comment_Ratio"] = np.clip(df_combined["Positive_Comment_Ratio"], 0.0, 1.0)
    df_combined["Mean_Comment_Polarity"] = np.clip(df_combined["Mean_Comment_Polarity"], -1.0, 1.0)
    
    # Generate the Categorical Sentiment label based on the Polarity Score
    conditions = [
        (df_combined["Polarity_Score"] > 0.10),
        (df_combined["Polarity_Score"] < -0.10)
    ]
    choices = ["Positive", "Negative"]
    df_combined["Dominant_Sentiment"] = np.select(conditions, choices, default="Neutral")
    
    # Shuffle the dataset completely so High and Low impact are randomly mixed
    df_final = df_combined.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    
    return df_final

if __name__ == "__main__":
    print("⏳ Initializing dataset generation...")
    
    # Generate the 5000 rows
    dataset = generate_synthetic_news_data(n_samples=5000)
    
    # Save it to a physical CSV file
    file_name = "NewsIntel_Synthetic_Dataset.csv"
    dataset.to_csv(file_name, index=False)
    
    print("==================================================")
    print(f"✅ SUCCESS! Generated {len(dataset)} rows of data.")
    print(f"📁 File saved locally as: {file_name}")
    print("==================================================")
    print("Data Preview:")
    print(dataset.head())