"""
SQLite database operations for storing inference logs
"""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Database:
    """Handles SQLite database operations"""
    
    def __init__(self, db_path: str = "inference.db"):
        self.db_path = db_path
        self.init_db()
    
    def get_connection(self):
        """Get database connection"""
        return sqlite3.connect(self.db_path)
    
    def init_db(self):
        """Initialize database and create tables if they don't exist"""
        logger.info(f"Initializing database at {self.db_path}")
        
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Create inference_logs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS inference_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input_text TEXT NOT NULL,
                predicted_category TEXT NOT NULL,
                confidence REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        conn.commit()
        conn.close()
        
        logger.info("Database initialized successfully")
    
    def insert_prediction(
        self,
        input_text: str,
        predicted_category: str,
        confidence: float
    ) -> int:
        """Insert a new prediction record"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO inference_logs (input_text, predicted_category, confidence)
            VALUES (?, ?, ?)
        """, (input_text, predicted_category, confidence))
        
        prediction_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        logger.info(f"Inserted prediction with ID: {prediction_id}")
        return prediction_id
    
    def get_recent_predictions(self, limit: int = 10) -> List[Dict]:
        """Retrieve recent predictions"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, input_text, predicted_category, confidence, created_at
            FROM inference_logs
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        predictions = []
        for row in rows:
            predictions.append({
                'id': row[0],
                'input_text': row[1],
                'predicted_category': row[2],
                'confidence': row[3],
                'created_at': row[4]
            })
        
        return predictions
    
    def get_stats(self) -> Dict:
        """Get database statistics"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Total predictions
        cursor.execute("SELECT COUNT(*) FROM inference_logs")
        total = cursor.fetchone()[0]
        
        # Category distribution
        cursor.execute("""
            SELECT predicted_category, COUNT(*) as count
            FROM inference_logs
            GROUP BY predicted_category
            ORDER BY count DESC
            LIMIT 10
        """)
        category_dist = cursor.fetchall()
        
        conn.close()
        
        return {
            'total_predictions': total,
            'top_categories': [{'category': cat, 'count': count} for cat, count in category_dist]
        }


# Singleton instance
db = Database()
