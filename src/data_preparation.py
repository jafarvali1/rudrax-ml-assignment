"""
Data Preparation Module for News Category Classification
Loads, preprocesses, and splits the HuffPost News Category Dataset
"""

import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
from pathlib import Path
from typing import Tuple, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NewsDataPreparation:
    """Handles data loading and preprocessing for news classification"""
    
    def __init__(self, data_path: str = "data/News_Category_Dataset_v3.json"):
        self.data_path = data_path
        self.label_encoder = LabelEncoder()
        self.df = None
        self.label_mapping = None
        
    def load_dataset(self) -> pd.DataFrame:
        """Load the JSON dataset into a pandas DataFrame"""
        logger.info(f"Loading dataset from {self.data_path}")
        
        data = []
        with open(self.data_path, 'r') as f:
            for line in f:
                data.append(json.loads(line))
        
        self.df = pd.DataFrame(data)
        logger.info(f"Loaded {len(self.df)} records")
        logger.info(f"Columns: {self.df.columns.tolist()}")
        
        return self.df
    
    def combine_text(self) -> pd.DataFrame:
        """Combine headline and short_description into a single text field"""
        logger.info("Combining headline and description")
        
        # Handle missing values
        self.df['headline'] = self.df['headline'].fillna('')
        self.df['short_description'] = self.df['short_description'].fillna('')
        
        # Combine with a separator
        self.df['text'] = self.df['headline'] + ' [SEP] ' + self.df['short_description']
        
        # Remove any rows with empty text
        self.df = self.df[self.df['text'].str.strip() != '[SEP]']
        
        logger.info(f"Combined text created. Sample: {self.df['text'].iloc[0][:100]}...")
        
        return self.df
    
    def encode_labels(self) -> pd.DataFrame:
        """Encode category labels to numerical values"""
        logger.info("Encoding category labels")
        
        self.df['label'] = self.label_encoder.fit_transform(self.df['category'])
        
        # Create label mapping for later use
        self.label_mapping = {
            idx: label for idx, label in enumerate(self.label_encoder.classes_)
        }
        
        logger.info(f"Number of unique categories: {len(self.label_mapping)}")
        logger.info(f"Categories: {list(self.label_mapping.values())[:10]}...")
        
        return self.df
    
    def analyze_distribution(self):
        """Analyze and log the distribution of categories"""
        logger.info("\n=== Category Distribution ===")
        
        category_counts = self.df['category'].value_counts()
        logger.info(f"\nTop 10 categories:")
        for cat, count in category_counts.head(10).items():
            logger.info(f"  {cat}: {count} ({count/len(self.df)*100:.2f}%)")
        
        logger.info(f"\nTotal categories: {len(category_counts)}")
        logger.info(f"Most common: {category_counts.iloc[0]} samples")
        logger.info(f"Least common: {category_counts.iloc[-1]} samples")
        
        return category_counts
    
    def create_splits(self, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into training and validation sets"""
        logger.info(f"Splitting data with test_size={test_size}")
        
        # Stratified split to maintain category distribution
        train_df, val_df = train_test_split(
            self.df,
            test_size=test_size,
            random_state=random_state,
            stratify=self.df['label']
        )
        
        logger.info(f"Train set size: {len(train_df)}")
        logger.info(f"Validation set size: {len(val_df)}")
        
        return train_df, val_df
    
    def save_label_mapping(self, output_path: str = "models/label_mapping.pkl"):
        """Save label mapping for inference"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            pickle.dump(self.label_mapping, f)
        
        logger.info(f"Label mapping saved to {output_path}")
    
    def prepare_all(self, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
        """Run the complete data preparation pipeline"""
        logger.info("Starting complete data preparation pipeline")
        
        self.load_dataset()
        self.combine_text()
        self.encode_labels()
        self.analyze_distribution()
        train_df, val_df = self.create_splits(test_size=test_size)
        self.save_label_mapping()
        
        logger.info("Data preparation complete!")
        
        return train_df, val_df, self.label_mapping


def main():
    """Main function to run data preparation"""
    prep = NewsDataPreparation()
    train_df, val_df, label_mapping = prep.prepare_all()
    
    # Save processed data
    train_df.to_csv('data/train.csv', index=False)
    val_df.to_csv('data/val.csv', index=False)
    logger.info("Saved train.csv and val.csv")


if __name__ == "__main__":
    main()
